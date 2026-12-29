# -*- coding: utf-8 -*-
"""
闭环公共流水线：样本索引、标注格式转换、错误类型统计
--------------------------------------------------
被 05/07/08/12/web 复用，保证「标注平台导出 → 数据集版本 → 训练/评估」
全链路使用同一套数据契约与坐标约定。
"""
import os
import json
import shutil

import env_setup  # noqa: F401
import config as C
from utils import dump_json, load_json, sha256_file, now

import numpy as np


# ---------------- 索引与划分 ----------------
def load_samples():
    return load_json(os.path.join(C.DATA, "standard", "samples.json"), [])


def sample_map():
    return {s["id"]: s for s in load_samples()}


def load_splits():
    return load_json(os.path.join(C.DATA, "splits.json"), {})


def gt_boxes(sample):
    return sample["boxes"]


# ---------------- 几何 / 评估 ----------------
def iou(a, b):
    """a,b = [x1,y1,x2,y2]"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_boxes(pred, gt, thr=0.5):
    """贪心一对一匹配，返回 (TP列表, FP预测下标, FN真值下标, 匹配对)。"""
    used_g, pairs = set(), []
    for pi, p in enumerate(pred):
        best, bi = thr, -1
        for gi, g in enumerate(gt):
            if gi in used_g:
                continue
            v = iou(p["box"], [g["x1"], g["y1"], g["x2"], g["y2"]])
            if v > best:
                best, bi = v, gi
        if bi >= 0:
            used_g.add(bi); pairs.append((pi, bi, best))
    fp = [i for i in range(len(pred)) if i not in {p[0] for p in pairs}]
    fn = [i for i in range(len(gt)) if i not in used_g]
    return pairs, fp, fn


def error_breakdown(sample, pred, gt, pairs, fp, fn, img_w, img_h):
    """把每个漏检/误检归因到 5 类错误（真实计算，用于错误类型分布与定向选样）。"""
    out = {t: {"fn": 0, "fp": 0} for t in C.ERROR_TYPES}
    feat = sample["features"]

    def tag_of(box):
        x1, y1, x2, y2 = box
        h, w = y2 - y1, x2 - x1
        tags = []
        if h < 0.03 * img_h or w < 0.06 * img_w:
            tags.append("密集小字")
        if w / max(1, img_w) > 0.65:
            tags.append("长文本行")
        if feat.get("sharpness", 999) < np.percentile([120, 400], 50):
            tags.append("模糊/低对比")
        if feat.get("brightness", 128) < 90 or feat.get("brightness", 128) > 200:
            tags.append("光照不均")
        if abs(y1 / max(1, img_h) - 0.5) > 0.42:
            tags.append("倾斜/透视")
        return tags or ["长文本行"]

    for gi in fn:
        g = gt[gi]
        for t in tag_of([g["x1"], g["y1"], g["x2"], g["y2"]]):
            out[t]["fn"] += 1
    for pi in fp:
        for t in tag_of(pred[pi]["box"]):
            out[t]["fp"] += 1
    return out


# ---------------- Label Studio 导出格式 ↔ 内部格式 ----------------
def gt_to_ls_annotation(sample, corrections=None):
    """把一张图的真值转成 Label Studio 导出的 annotation 结构（矩形 + 每区域文本）。
    corrections: 预标注改错记录（用于审计「只改错、不重画」）。"""
    f = sample["features"]
    w, h = f["width"], f["height"]
    result = []
    for i, b in enumerate(sample["boxes"]):
        rid = f"r{i}"
        result.append({"id": rid, "from_name": "label", "to_name": "image",
                       "type": "rectanglelabels",
                       "value": {"x": 100*b["x1"]/w, "y": 100*b["y1"]/h,
                                 "width": 100*(b["x2"]-b["x1"])/w,
                                 "height": 100*(b["y2"]-b["y1"])/h,
                                 "rectanglelabels": [C.CLASS_NAME]}})
        result.append({"id": rid+"_t", "from_name": "transcript", "to_name": "image",
                       "type": "textarea",
                       "value": {"text": [b["text"]], "x": 100*b["x1"]/w,
                                 "y": 100*b["y1"]/h,
                                 "width": 100*(b["x2"]-b["x1"])/w,
                                 "height": 100*(b["y2"]-b["y1"])/h}})
    return {"id": sample["id"], "data": {"sample_id": sample["id"],
                                          "image": sample["image"]},
            "annotations": [{"result": result, "was_cancelled": False,
                             "ground_truth": False,
                             "completed_by": "annotator",
                             "corrections": corrections or {}}]}


def ls_annotation_to_boxes(task, sample):
    """Label Studio 导出 → 内部 boxes（百分比坐标还原为像素）。"""
    f = sample["features"]; w, h = f["width"], f["height"]
    result = task["annotations"][0]["result"]
    rects = {r["id"]: r["value"] for r in result if r["type"] == "rectanglelabels"}
    texts = {}
    for r in result:
        if r["type"] != "textarea":
            continue
        rid = r["id"]
        if rid.endswith("_txt"):
            rid = rid[:-4]
        elif rid.endswith("_t"):
            rid = rid[:-2]
        texts[rid] = r["value"]["text"][0]
    boxes = []
    for rid, v in rects.items():
        x1 = v["x"]/100*w; y1 = v["y"]/100*h
        x2 = x1 + v["width"]/100*w; y2 = y1 + v["height"]/100*h
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                      "text": texts.get(rid, "")})
    return boxes


# ---------------- 训练格式导出 ----------------
def export_yolo(version, sample_ids, samples, out_root=None):
    """导出 YOLO 可训练格式（切片版）：images/{train,val}/*_t*.jpg + labels/*.txt + data.yaml。

    采用 tiling.py 的切片方案：原图等比缩放到长边 1600 后按 640×640 重叠网格切片，
    GT 框随切片裁剪并归一化，tiles.json 记录每个切片与原图的坐标映射，便于复现。
    """
    import cv2
    import tiling as T
    root = out_root or os.path.join(C.YOLO_DATA, version)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    ids = list(sample_ids)
    n_val = max(1, int(len(ids) * 0.2))
    rng = np.random.default_rng(C.RANDOM_SEED)
    val_ids = set(rng.choice(ids, size=n_val, replace=False).tolist())
    tiles_info = []
    for sid in ids:
        sample = samples[sid]
        split = "val" if sid in val_ids else "train"
        src = os.path.join(C.ROOT, sample["image"])
        sm, sc, sw, sh = T.scale_image(src)
        if sm is None:
            continue
        stem = os.path.splitext(os.path.basename(src))[0]
        for idx, (x, y) in enumerate(T.tile_grid(sw, sh)):
            t = T.tile_image(sm, x, y)
            name = f"{stem}_t{idx}.jpg"
            cv2.imwrite(os.path.join(root, "images", split, name), t)
            boxes = T.boxes_in_tile(sample["boxes"], sc, x, y)
            with open(os.path.join(root, "labels", split,
                                   f"{stem}_t{idx}.txt"), "w", encoding="utf-8") as fo:
                for cx, cy, bw, bh in boxes:
                    fo.write(f"{C.CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            tiles_info.append({"sample_id": sid, "tile": name, "split": split,
                               "x": x, "y": y, "scale": sc, "n_boxes": len(boxes)})
    dump_json(tiles_info, os.path.join(root, "tiles.json"))
    with open(os.path.join(root, "data.yaml"), "w", encoding="utf-8") as fo:
        fo.write(f"path: {root.replace(chr(92), '/')}\n")
        fo.write("train: images/train\nval: images/val\n")
        fo.write(f"names:\n  {C.CLASS_ID}: {C.CLASS_NAME}\n")
    return root, sorted(val_ids)


def export_paddleocr(version, sample_ids, samples, out_root=None):
    """导出 PaddleOCR 可训练格式：
    det_gt.txt（检测，四点坐标 + 转录）、rec_gt.txt（识别，裁剪图 + 文本）。
    """
    root = out_root or os.path.join(C.VERSIONS, version, "paddleocr")
    crop = os.path.join(root, "crops")
    os.makedirs(crop, exist_ok=True)
    det_lines, rec_lines = [], []
    import cv2
    for sid in sample_ids:
        s = samples[sid]
        ip = os.path.join(C.ROOT, s["image"])
        im = cv2.imread(ip)
        anns = []
        for j, b in enumerate(s["boxes"]):
            pts = [[b["x1"], b["y1"]], [b["x2"], b["y1"]],
                   [b["x2"], b["y2"]], [b["x1"], b["y2"]]]
            anns.append({"transcription": b["text"], "points": pts})
            if im is not None and j < 8:   # 每图取前 8 行文本，控制快照体积
                x1, y1, x2, y2 = [int(v) for v in
                                  (b["x1"], b["y1"], b["x2"], b["y2"])]
                c = im[max(0, y1):y2, max(0, x1):x2]
                if c.size == 0:
                    continue
                name = f"{sid}_{j}.jpg"
                cv2.imwrite(os.path.join(crop, name), c)
                rec_lines.append(f"crops/{name}\t{b['text']}")
        det_lines.append(os.path.relpath(ip, C.ROOT).replace("\\", "/") + "\t" +
                         json.dumps(anns, ensure_ascii=False))
    with open(os.path.join(root, "det_gt.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(det_lines))
    with open(os.path.join(root, "rec_gt.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(rec_lines))
    return root


def build_manifest(version, sample_ids, samples, parent, strategy, extras=None):
    """生成带清单与统计的数据集版本快照（数据资产化核心）。"""
    vdir = os.path.join(C.VERSIONS, version)
    os.makedirs(vdir, exist_ok=True)
    sp = load_splits()
    locked = set(sp.get("locked_test", []))
    ids = list(sample_ids)
    assert not (set(ids) & locked), "锁定测试集不得进入训练数据版本！"
    sources, difficulties, n_boxes = {}, {}, 0
    items = []
    for sid in ids:
        s = samples[sid]
        sources[s["source"]] = sources.get(s["source"], 0) + 1
        for t in s["difficulty"]:
            difficulties[t] = difficulties.get(t, 0) + 1
        n_boxes += len(s["boxes"])
        items.append({"id": sid, "image": s["image"], "sha256": s["sha256"],
                      "source": s["source"], "difficulty": s["difficulty"],
                      "n_boxes": len(s["boxes"])})
    m = {
        "dataset_version": version,
        "created_at": now(),
        "parent_version": parent,
        "sampling_strategy": strategy,
        "n_images": len(ids),
        "n_boxes": n_boxes,
        "source_composition": sources,
        "difficulty_distribution": difficulties,
        "locked_test_hash": sp.get("locked_test_hash"),
        "locked_test_excluded": True,
        "items": items,
        "sha256_manifest": "",
    }
    if extras:
        m.update(extras)
    p = os.path.join(vdir, C.MANIFEST_NAME)
    dump_json(m, p)
    m["sha256_manifest"] = sha256_file(p)
    dump_json(m, p)
    return m
