# -*- coding: utf-8 -*-
"""
环节③ 数据资产化：标注导出 → 数据集版本快照（YOLO / PaddleOCR 可训练格式）
--------------------------------------------------
对每一轮标注成果生成：
  versions/DS-human-vN/manifest.json   带清单与统计的版本快照
  versions/DS-human-vN/annotations.json  Label Studio 导出的标注结果归档
  versions/DS-human-vN/paddleocr/     PaddleOCR 检测/识别训练格式
  data/yolo/DS-human-vN/              YOLO 训练格式（images/labels/data.yaml）
  data/ledger/dataset_versions.jsonl  版本台账（可审计「数据长了多少、长在哪类错误上」）
"""
import os
import sys
import json

import env_setup  # noqa: F401
import config as C
import pipeline as P
from utils import dump_json, load_json, now, append_ledger, sha256_file
from importlib import import_module

ML = import_module("03_ml_backend")


def annotate_new_samples(sample_ids, use_yolo=True):
    """处理待标注队列：新样本经预测后端预标注 → 标注员改错 → 写回 LS 导出契约。
    返回本次新增的改错统计（用于审计）。"""
    samples = P.sample_map()
    label_studio = import_module("02_label_studio_api")
    cli = label_studio.LabelStudioClient()
    exported = cli.export_annotations()
    have = {t["data"]["sample_id"] for t in exported}
    todo = [s for s in sample_ids if s not in have]
    if todo:
        cli.import_tasks([{"data": {"sample_id": sid,
                                    "image": samples[sid]["image"],
                                    "source": samples[sid]["source"]}} for sid in todo])
    stats = {"new_tasks": len(todo), "verified": 0, "deleted_fp": 0, "added_fn": 0}
    # 冷启动无 YOLO 模型时用 PaddleOCR 预标注；有线上模型后直接用「当前部署版本」
    # 的 YOLO 检测框做预标注（模型进化反哺预标注），避免重复的 OCR 长推理。
    yolo_model = None
    if use_yolo and ML.current_model_path():
        import tiling as T
        from ultralytics import YOLO
        yolo_model = YOLO(ML.current_model_path())
    for sid in todo:
        s = samples[sid]
        ip = os.path.join(C.ROOT, s["image"])
        if yolo_model is not None:
            import tiling as T
            recs = T.predict_tiled(yolo_model, ip, conf=0.25)
        else:
            recs = ML.predict_image(ip, use_yolo=False, sample_id=sid, cache=True)
        gt = P.gt_boxes(s)
        pairs, fp, fn = P.match_boxes(recs, gt, 0.5)
        corr = {"verified": len(pairs), "deleted_fp": len(fp), "added_fn": len(fn),
                "note": "回流样本只做改错，不重画"}
        stats["verified"] += len(pairs); stats["deleted_fp"] += len(fp); stats["added_fn"] += len(fn)
        exported.append(P.gt_to_ls_annotation(s, corr))
    if todo:
        cli.write_annotations(exported)
    return stats


def build_version(version, sample_ids, strategy, parent=None, extras=None,
                  annotations=None):
    """生成一个完整数据集版本快照。sample_ids 为本版本包含的全部样本（累积）。"""
    samples = P.sample_map()
    sp = P.load_splits()
    ids = list(sample_ids)

    # 1) 归档 Label Studio 导出（只取本版本样本，保证版本可独立复现）
    if annotations is None:
        label_studio = import_module("02_label_studio_api")
        cli = label_studio.LabelStudioClient()
        annotations = cli.export_annotations()
    expected_ids = set(ids)
    exported_by_id = {}
    for task in annotations:
        sid = task.get("data", {}).get("sample_id")
        if sid not in expected_ids:
            continue
        if sid in exported_by_id:
            raise ValueError(f"{version} 存在重复人工标注任务: {sid}")
        exported_by_id[sid] = task
    missing_ids = expected_ids - set(exported_by_id)
    if missing_ids:
        raise ValueError(
            f"{version} 缺少 {len(missing_ids)} 张已提交标注，"
            f"例如 {sorted(missing_ids)[:5]}；拒绝回退到原始标签。"
        )
    exported = [exported_by_id[sid] for sid in ids]
    vdir = os.path.join(C.VERSIONS, version)
    os.makedirs(vdir, exist_ok=True)
    ann_path = os.path.join(vdir, "annotations.json")
    dump_json(exported, ann_path)

    # 2) 从导出标注还原 boxes，检查坐标契约一致性
    for t in exported:
        sid = t["data"]["sample_id"]
        boxes = P.ls_annotation_to_boxes(t, samples[sid])
        if not boxes:
            raise ValueError(f"{sid} 的标注没有可用文本框。")
        if any(not box.get("text", "").strip() for box in boxes):
            raise ValueError(f"{sid} 的标注存在未填写文字的文本框。")
        samples[sid] = dict(samples[sid]); samples[sid]["boxes"] = boxes

    # 3) 导出两种训练格式
    yolo_root, val_ids = P.export_yolo(version, ids, samples)
    paddle_root = P.export_paddleocr(version, ids, samples)

    # 4) 清单 + 统计
    m = P.build_manifest(version, ids, samples, parent, strategy, extras)
    m["yolo_data"] = os.path.relpath(yolo_root, C.ROOT).replace("\\", "/")
    m["paddleocr_data"] = os.path.relpath(paddle_root, C.ROOT).replace("\\", "/")
    m["val_ids"] = val_ids
    m["annotations_sha256"] = sha256_file(ann_path)
    dump_json(m, os.path.join(vdir, C.MANIFEST_NAME))

    append_ledger("dataset_versions.jsonl", {
        "time": now(), "dataset_version": version, "parent": parent,
        "strategy": strategy, "n_images": m["n_images"], "n_boxes": m["n_boxes"],
        "sources": m["source_composition"], "difficulty": m["difficulty_distribution"],
        "manifest_sha256": m["sha256_manifest"], "locked_test_excluded": True,
    })
    print(f"[数据版本] {version}: {m['n_images']} 图 / {m['n_boxes']} 框，"
          f"策略={strategy}，父版本={parent}，锁定测试集已排除")
    return m


if __name__ == "__main__":
    v = sys.argv[1] if len(sys.argv) > 1 else "DS-human-v1"
    sp = P.load_splits()
    annotate_new_samples(sp["cold_start"], use_yolo=False)
    build_version(v, sp["cold_start"], "冷启动分层抽样(成像条件覆盖)")
