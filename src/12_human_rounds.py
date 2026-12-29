# -*- coding: utf-8 -*-
"""Human-in-the-loop, three-round experiment runner.

Typical sequence:
    python src/12_human_rounds.py prepare --round 1
    # Correct tasks in Label Studio and export the project as JSON.
    python src/12_human_rounds.py complete --round 1 --export <JSON_PATH>

The script deliberately does not train until it validates the corresponding
human-edited Label Studio export and annotation-time log.
"""
import argparse
import csv
import json
import os
import sys
from importlib import import_module
from urllib.parse import quote

import env_setup  # noqa: F401
import config as C
import pipeline as P
from utils import dump_json, load_json, now
from deployment import human_deploy as _human_deploy


SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

LS = import_module("02_label_studio_api")
BUILD = import_module("05_build_version")
TRAIN = import_module("06_train")
REC = import_module("06b_rec_adapter")
EVAL = import_module("07_evaluate")
SELECT = import_module("08_select_samples")
ONNX = import_module("09_export_onnx")

HUMAN_ROOT = os.path.join(C.DATA, "human_rerun")
STATE_PATH = os.path.join(HUMAN_ROOT, "state.json")
MAIN_LEDGER_PATH = os.path.join(C.LEDGER, "evolution_human_ledger.json")
CONTROL_LEDGER_PATH = os.path.join(C.LEDGER, "evolution_human_control_ledger.json")
HUMAN_DEPLOYMENT_PATH = os.path.join(C.LEDGER, "deployment_human.json")
TIMING_FIELDS = [
    "task_key", "sample_id", "round", "group", "annotation_mode",
    "elapsed_seconds", "verified_boxes", "deleted_false_positives",
    "added_missed_boxes", "corrected_texts", "notes",
]


def _default_state():
    return {
        "schema_version": 1,
        "project_id": None,
        "common_ids": [],
        "batches": {},
        "main_rounds": {},
        "random_rounds": {},
    }


def _state():
    os.makedirs(HUMAN_ROOT, exist_ok=True)
    state = load_json(STATE_PATH, None)
    if state is None:
        state = _default_state()
    if state.get("schema_version") != 1:
        raise RuntimeError("人工实验状态文件版本不兼容；请勿手动修改 state.json。")
    return state


def _save_state(state):
    dump_json(state, STATE_PATH)


def _batch_key(group, round_no):
    return f"{group}:R{round_no}"


def _version(group, round_no):
    if group == "main":
        return (
            f"{C.HUMAN_DATASET_PREFIX}{round_no}",
            f"{C.HUMAN_MODEL_PREFIX}{round_no}",
        )
    return (
        f"{C.HUMAN_CONTROL_DATASET_PREFIX}{round_no}",
        f"{C.HUMAN_CONTROL_MODEL_PREFIX}{round_no}",
    )


def _label_studio_client(state):
    client = LS.LabelStudioClient()
    if not client.online:
        raise RuntimeError(
            "未连接到 Label Studio。请先启动服务并确认 http://localhost:8080 可打开；"
            "人工实验不会使用离线契约镜像。"
        )
    project_id = state.get("project_id")
    if project_id is None:
        project_id = client.create_project("数据闭环-人工标注三轮实验")
        state["project_id"] = project_id
        _save_state(state)
    client.project_id = int(project_id)
    return client


def _image_url(sample):
    image_path = os.path.join(C.ROOT, sample["image"])
    relative = os.path.relpath(image_path, C.RAW_PUBLIC).replace("\\", "/")
    return "/data/local-files/?d=" + quote(relative, safe="/")


def _balanced_r1_modes(sample_ids, samples):
    ordered = sorted(
        sample_ids,
        key=lambda sid: (
            tuple(sorted(samples[sid].get("difficulty", []))),
            sid,
        ),
    )
    modes = {}
    counts = {"manual": 0, "prelabel": 0}
    tag_counts = {"manual": {}, "prelabel": {}}
    for sid in ordered:
        tags = samples[sid].get("difficulty", [])

        def cost(mode):
            return (
                counts[mode],
                sum(tag_counts[mode].get(tag, 0) for tag in tags),
                mode,
            )

        mode = min(counts, key=cost)
        modes[sid] = mode
        counts[mode] += 1
        for tag in tags:
            tag_counts[mode][tag] = tag_counts[mode].get(tag, 0) + 1
    if counts != {"manual": len(sample_ids) // 2, "prelabel": len(sample_ids) // 2}:
        raise RuntimeError(f"R1 benchmark split is not balanced: {counts}")
    return modes


def _r1_batch(samples):
    cold_start_ids = list(P.load_splits()["cold_start"])
    if C.HUMAN_COLD_START_N > len(cold_start_ids):
        raise RuntimeError(
            f"人工冷启动需要 {C.HUMAN_COLD_START_N} 张，"
            f"但 cold_start 只有 {len(cold_start_ids)} 张。"
        )
    all_modes = _balanced_r1_modes(cold_start_ids, samples)
    ids = cold_start_ids[:C.HUMAN_COLD_START_N]
    return ids, {sid: all_modes[sid] for sid in ids}


def _model_weight(model_version):
    record = load_json(os.path.join(C.RUNS, model_version, "reproduce.json"), {})
    weight_path = os.path.join(C.ROOT, record.get("weight_path", ""))
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"缺少模型权重 {model_version}: {weight_path}")
    return weight_path


def _predict_records(sample, yolo_model=None):
    image_path = os.path.join(C.ROOT, sample["image"])
    ml = import_module("03_ml_backend")
    if yolo_model is None:
        return ml.predict_image(
            image_path, use_yolo=False, sample_id=sample["id"], cache=True
        )

    tiling = import_module("tiling")
    detections = tiling.predict_tiled(yolo_model, image_path, conf=0.25)
    ocr_records = ml._paddle_predict(
        image_path, use_cache=True, sample_id=sample["id"]
    )
    for detection in detections:
        best_iou, best_text = 0.0, ""
        for ocr in ocr_records:
            overlap = P.iou(detection["box"], ocr["box"])
            if overlap > best_iou:
                best_iou, best_text = overlap, ocr.get("text", "")
        if best_iou >= 0.3:
            detection["text"] = best_text
        else:
            detection["text"] = ""
    return detections


def _predictions_for_batch(samples, ids, modes, model_version, group, round_no):
    ml = import_module("03_ml_backend")
    yolo_model = None
    if model_version and any(mode == "prelabel" for mode in modes.values()):
        from ultralytics import YOLO
        yolo_model = YOLO(_model_weight(model_version))

    tasks = []
    raw_predictions = {}
    for sid in ids:
        sample = samples[sid]
        mode = modes[sid]
        task_key = f"{group}:R{round_no}:{sid}"
        experiment_key = task_key
        task = {
            "data": {
                "sample_id": sid,
                "experiment_key": experiment_key,
                "annotation_mode": mode,
                "image": _image_url(sample),
            }
        }
        if mode == "prelabel":
            records = _predict_records(sample, yolo_model)
            import cv2
            image = cv2.imread(os.path.join(C.ROOT, sample["image"]))
            if image is None:
                raise RuntimeError(f"无法读取图片 {sid}")
            height, width = image.shape[:2]
            prediction = ml.to_ls_result(
                records, width, height, model_version or "PP-OCRv6-pretrained"
            )
            task["predictions"] = [prediction]
            raw_predictions[experiment_key] = prediction
        task["data"]["task_key"] = task_key
        tasks.append(task)
    return tasks, raw_predictions


def _next_ids(group, round_no, state):
    splits = P.load_splits()
    samples = P.sample_map()
    if round_no == 1:
        if group != "main":
            raise ValueError("R1 为主线和随机对照共用的冷启动基线，只需标注一次。")
        ids, modes = _r1_batch(samples)
        return ids, modes, None

    if not 2 <= round_no <= C.HUMAN_ROUNDS:
        raise ValueError(f"轮次必须在 1 到 {C.HUMAN_ROUNDS} 之间。")
    if group == "main":
        if not state["main_rounds"].get(str(round_no - 1)):
            raise RuntimeError(f"请先完成主线 R{round_no - 1}。")
        previous_round = round_no - 1
        deployment = load_json(HUMAN_DEPLOYMENT_PATH, {})
        active = deployment.get("active") or {}
        previous_model = active.get("model_version") or (
            f"{C.HUMAN_MODEL_PREFIX}{previous_round}"
        )
        previous_ids = list(state["common_ids"])
        for number in range(2, round_no):
            previous_ids.extend(state["main_rounds"][str(number)]["new_ids"])
        new_ids, _ = SELECT.feedback_select(
            previous_model, previous_ids,
            budget=C.HUMAN_ROUND_BUDGET, round_no=round_no - 1
        )
    else:
        if not state["main_rounds"].get("1"):
            raise RuntimeError("请先完成共享冷启动 R1。")
        if round_no > 2 and not state["random_rounds"].get(str(round_no - 1)):
            raise RuntimeError(f"请先完成随机对照 R{round_no - 1}。")
        previous_round = round_no - 1
        previous_model = (
            f"{C.HUMAN_MODEL_PREFIX}1" if round_no == 2
            else f"{C.HUMAN_CONTROL_MODEL_PREFIX}{previous_round}"
        )
        previous_ids = list(state["common_ids"])
        for number in range(2, round_no):
            previous_ids.extend(state["random_rounds"][str(number)]["new_ids"])
        new_ids = SELECT.random_select(
            previous_model,
            previous_ids,
            budget=C.HUMAN_ROUND_BUDGET,
            round_no=round_no - 1,
            seed=C.RANDOM_SEED + 7100,
        )
    if len(new_ids) != C.HUMAN_ROUND_BUDGET:
        raise RuntimeError(
            f"{group} R{round_no} 应新增 {C.HUMAN_ROUND_BUDGET} 张，"
            f"实际为 {len(new_ids)}。"
        )
    if set(new_ids) & set(splits["locked_test"]):
        raise RuntimeError("选样错误：锁定测试集样本进入训练候选。")
    return list(new_ids), {sid: "prelabel" for sid in new_ids}, previous_model


def _timing_path(group, round_no):
    return os.path.join(HUMAN_ROOT, "timing", group, f"R{round_no}.csv")


def _write_timing_template(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=TIMING_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in TIMING_FIELDS})


def _shrink_prepared_r1(state, batch, ids, modes):
    old_ids = set(batch["ids"])
    if not set(ids).issubset(old_ids):
        raise RuntimeError(
            "现有 Label Studio R1 任务不包含新的 10 张样本；"
            "为避免丢失标注，未自动调整。"
        )
    for sid in ids:
        if batch.get("modes", {}).get(sid) != modes[sid]:
            raise RuntimeError(
                f"现有任务 {sid} 的标注模式与新配置不同；未自动调整。"
            )

    timing_path = batch["timing_path"]
    if not os.path.isfile(timing_path):
        raise FileNotFoundError(f"找不到现有计时表：{timing_path}")
    with open(timing_path, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    selected_keys = {f"main:R1:{sid}" for sid in ids}
    row_by_key = {row.get("task_key", ""): row for row in rows}
    missing = selected_keys - set(row_by_key)
    if missing:
        raise RuntimeError(
            f"现有计时表缺少所选任务，未自动调整：{sorted(missing)}"
        )
    discarded = [row for row in rows if row.get("task_key") not in selected_keys]
    used_fields = (
        "elapsed_seconds", "verified_boxes", "deleted_false_positives",
        "added_missed_boxes", "corrected_texts", "notes",
    )
    if any(row.get(field, "").strip() for row in discarded for field in used_fields):
        raise RuntimeError(
            "未选中的任务已有计时或备注；未自动缩短计时表，以免丢失已录入内容。"
        )

    _write_timing_template(
        timing_path, [row_by_key[f"main:R1:{sid}"] for sid in ids]
    )
    batch["ids"] = ids
    batch["modes"] = modes
    state["common_ids"] = ids


def _prepare(group, round_no):
    if group not in ("main", "random"):
        raise ValueError("group 必须是 main 或 random。")
    if group == "random" and round_no < 2:
        raise ValueError("随机对照从 R2 开始，R1 与主线共用。")
    state = _state()
    if group == "main" and round_no > 1:
        previous = state["batches"].get(_batch_key("main", round_no - 1), {})
        if previous.get("status") != "completed":
            raise RuntimeError(f"请先完成主线 R{round_no - 1} 的标注、训练和评估。")
    if group == "random" and round_no > 2:
        previous = state["batches"].get(_batch_key("random", round_no - 1), {})
        if previous.get("status") != "completed":
            raise RuntimeError(f"请先完成随机对照 R{round_no - 1}。")
    key = _batch_key(group, round_no)
    old = state["batches"].get(key)
    if old:
        if old.get("status") == "completed":
            raise RuntimeError(f"{key} 已完成，不能重复准备或覆盖。")
        if group == "main" and round_no == 1:
            ids, modes = _r1_batch(P.sample_map())
            if old.get("ids") != ids:
                _shrink_prepared_r1(state, old, ids, modes)
                _save_state(state)
                print(
                    f"已保留现有 Label Studio 项目，仅将 R1 实验范围缩为 "
                    f"{len(ids)} 张；项目中其余任务不会删除或导入新任务。"
                )
        print(f"{key} 已准备。请继续在 Label Studio 标注并导出 JSON。")
        print("导出后运行：python src/12_human_rounds.py complete "
              f"--round {round_no} --group {group} --export <JSON文件路径>")
        return

    ids, modes, model_version = _next_ids(group, round_no, state)
    if round_no == 1:
        state["common_ids"] = ids
    samples = P.sample_map()
    tasks, raw_predictions = _predictions_for_batch(
        samples, ids, modes, model_version, group, round_no
    )

    client = _label_studio_client(state)
    response = client.import_tasks(tasks)
    batch_dir = os.path.join(HUMAN_ROOT, "prepared")
    os.makedirs(batch_dir, exist_ok=True)
    task_path = os.path.join(batch_dir, f"{group}_R{round_no}_tasks.json")
    dump_json(tasks, task_path)
    export_dir = os.path.join(HUMAN_ROOT, "exports", group)
    os.makedirs(export_dir, exist_ok=True)
    export_path = os.path.join(export_dir, f"R{round_no}.json")
    timing_path = _timing_path(group, round_no)
    timing_rows = []
    for task in tasks:
        data = task["data"]
        timing_rows.append({
            "task_key": data["task_key"],
            "sample_id": data["sample_id"],
            "round": round_no,
            "group": group,
            "annotation_mode": data["annotation_mode"],
        })
    if not os.path.exists(timing_path):
        _write_timing_template(timing_path, timing_rows)

    batch = {
        "group": group,
        "round": round_no,
        "status": "prepared",
        "ids": ids,
        "modes": modes,
        "model_version": model_version,
        "task_path": task_path,
        "export_path": export_path,
        "timing_path": timing_path,
        "prepared_at": now(),
        "import_response": response,
    }
    state["batches"][key] = batch
    _save_state(state)
    if group == "main" and round_no > 1:
        state["main_rounds"].setdefault(str(round_no), {})["new_ids"] = ids
    if group == "random" and round_no > 1:
        state["random_rounds"].setdefault(str(round_no), {})["new_ids"] = ids
    _save_state(state)
    if round_no == 1:
        state_file = os.path.join(HUMAN_ROOT, f"{group}_R{round_no}_predictions.json")
    else:
        state_file = os.path.join(HUMAN_ROOT, f"{group}_R{round_no}_predictions.json")
    dump_json(raw_predictions, state_file)

    print(f"已向 Label Studio 导入 {len(tasks)} 张任务：{key}")
    print(f"项目页面：{C.LABEL_STUDIO_URL}/projects/{client.project_id}/data")
    print(f"人工计时表：{timing_path}")
    print(f"导出 JSON 后放在：{export_path}")
    print("完成后运行：python src/12_human_rounds.py complete "
          f"--round {round_no} --group {group} --export \"{export_path}\"")


def _load_export(path):
    data = load_json(path, None)
    if isinstance(data, dict):
        data = data.get("tasks", data.get("results"))
    if not isinstance(data, list):
        raise ValueError("Label Studio 导出必须是 JSON 任务列表。请选择 JSON 导出格式。")
    return data


def _completed_task(task, expected_key, samples):
    data = task.get("data") or {}
    if data.get("experiment_key") != expected_key:
        raise ValueError(f"任务 experiment_key 不匹配：期望 {expected_key}")
    sid = data.get("sample_id")
    if sid not in samples:
        raise ValueError(f"导出任务缺少有效 sample_id：{sid}")
    annotations = [
        annotation for annotation in task.get("annotations", [])
        if not annotation.get("was_cancelled") and annotation.get("result")
    ]
    if not annotations:
        raise ValueError(f"{sid} 尚无已提交的人工标注。")
    normalized = dict(task)
    normalized["data"] = dict(data)
    normalized["annotations"] = [annotations[-1]]
    boxes = P.ls_annotation_to_boxes(normalized, samples[sid])
    if not boxes:
        raise ValueError(f"{sid} 的人工结果没有文本行框。")
    for box in boxes:
        if not box["text"].strip():
            raise ValueError(f"{sid} 存在未填写文本的框，请完成后再提交。")
    return normalized


def _read_timing(path, expected_keys):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"缺少人工计时表：{path}")
    rows = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            key = row.get("task_key", "")
            if key:
                rows[key] = row
    missing = set(expected_keys) - set(rows)
    if missing:
        raise ValueError(f"计时表缺少任务行：{sorted(missing)[:5]}")
    for key in expected_keys:
        try:
            seconds = float(rows[key].get("elapsed_seconds", ""))
        except (TypeError, ValueError):
            raise ValueError(f"请填写 {key} 的 elapsed_seconds 实测秒数。")
        if seconds <= 0:
            raise ValueError(f"{key} 的 elapsed_seconds 必须大于 0。")
    return rows


def _batch_correction_stats(task, sample):
    predictions = task.get("predictions", [])
    if not predictions:
        return {"verified_boxes": 0, "deleted_false_positives": 0,
                "added_missed_boxes": 0, "corrected_texts": 0}
    prediction_task = {
        "annotations": [{"result": predictions[-1].get("result", [])}]
    }
    predicted = P.ls_annotation_to_boxes(prediction_task, sample)
    final = P.ls_annotation_to_boxes(task, sample)
    pairs, fp, fn = P.match_boxes(
        [{"box": [b["x1"], b["y1"], b["x2"], b["y2"]]} for b in predicted],
        [{"x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"]}
         for b in final],
        0.5,
    )
    corrected_texts = sum(
        1 for pi, gi, _ in pairs
        if predicted[pi]["text"].strip() != final[gi]["text"].strip()
    )
    return {
        "verified_boxes": len(pairs),
        "deleted_false_positives": len(fp),
        "added_missed_boxes": len(fn),
        "corrected_texts": corrected_texts,
    }


def _restore_prediction_snapshot(task, prediction_snapshot):
    task_data = task["data"]
    task_key = task_data["task_key"]
    if task_data.get("annotation_mode") != "prelabel":
        task["predictions"] = []
        return

    prediction = prediction_snapshot.get(task_key)
    if not isinstance(prediction, dict) or not isinstance(
        prediction.get("result"), list
    ):
        raise RuntimeError(
            f"缺少 {task_key} 的原始预标注快照，无法计算人工纠错统计。"
        )
    task["predictions"] = [prediction]


def _load_batch_annotations(group, through_round):
    shared = load_json(
        os.path.join(HUMAN_ROOT, "exports", "main", "R1.json"), []
    )
    annotations = list(shared)
    if group == "main":
        rounds = range(2, through_round + 1)
        source_group = "main"
    else:
        rounds = range(2, through_round + 1)
        source_group = "random"
    for number in rounds:
        path = os.path.join(HUMAN_ROOT, "exports", source_group, f"R{number}.json")
        annotations.extend(load_json(path, []))
    ids_seen = {}
    for task in annotations:
        sid = task.get("data", {}).get("sample_id")
        if sid in ids_seen:
            raise ValueError(
                f"同组数据集出现重复标注 sample_id={sid}；请检查批次导出。"
            )
        ids_seen[sid] = task
    return annotations


def _main_ledger(group):
    path = MAIN_LEDGER_PATH if group == "main" else CONTROL_LEDGER_PATH
    return path, load_json(path, [])


def _benchmark_r1(annotations, timings, prediction_path):
    samples = P.sample_map()
    predictions = load_json(prediction_path, {})
    timing_by_key = timings
    mode_results = {"manual": [], "prelabel": []}
    for task in annotations:
        data = task["data"]
        sid = data["sample_id"]
        mode = data["annotation_mode"]
        key = data["task_key"]
        elapsed = float(timing_by_key[key]["elapsed_seconds"])
        boxes = P.ls_annotation_to_boxes(task, samples[sid])
        gt = P.gt_boxes(samples[sid])
        _, _, residual = P.match_boxes(
            [{"box": [b["x1"], b["y1"], b["x2"], b["y2"]]} for b in boxes],
            gt, 0.5,
        )
        row = {
            "sample_id": sid,
            "elapsed_seconds": elapsed,
            "n_final_boxes": len(boxes),
            "residual_missed_boxes": len(residual),
        }
        if mode == "prelabel":
            raw = predictions.get(key, {})
            raw_task = {"annotations": [{"result": raw.get("result", [])}]}
            raw_boxes = P.ls_annotation_to_boxes(raw_task, samples[sid])
            _, _, raw_fn = P.match_boxes(
                [{"box": [b["x1"], b["y1"], b["x2"], b["y2"]]} for b in raw_boxes],
                gt, 0.5,
            )
            row["raw_prelabel_missed_boxes"] = len(raw_fn)
        mode_results[mode].append(row)
    result = {}
    for mode, rows in mode_results.items():
        if not rows:
            raise RuntimeError(f"R1 缺少 {mode} 基准样本")
        result[mode] = {
            "n_images": len(rows),
            "mean_seconds_per_image": round(
                sum(row["elapsed_seconds"] for row in rows) / len(rows), 2
            ),
            "total_residual_missed_boxes": sum(
                row["residual_missed_boxes"] for row in rows
            ),
            "rows": rows,
        }
    result["prelabel"]["total_raw_missed_boxes"] = sum(
        row["raw_prelabel_missed_boxes"]
        for row in result["prelabel"]["rows"]
    )
    return result


def _complete(group, round_no, export_path):
    state = _state()
    key = _batch_key(group, round_no)
    batch = state["batches"].get(key)
    if not batch:
        raise RuntimeError(f"{key} 未准备；请先运行 prepare。")
    if batch.get("status") == "completed":
        raise RuntimeError(f"{key} 已完成，不会覆盖既有结果。")
    export_path = os.path.abspath(export_path)
    if not os.path.isfile(export_path):
        raise FileNotFoundError(f"找不到 Label Studio JSON 导出：{export_path}")

    tasks = _load_export(export_path)
    expected_keys = {
        f"{group}:R{round_no}:{sid}" for sid in batch["ids"]
    }
    matched = {}
    samples = P.sample_map()
    for task in tasks:
        task_data = task.get("data") or {}
        experiment_key = task_data.get("experiment_key")
        if experiment_key not in expected_keys:
            continue
        if experiment_key in matched:
            raise ValueError(f"导出中出现重复任务 {experiment_key}")
        matched[experiment_key] = _completed_task(
            task, experiment_key, samples
        )
    missing = expected_keys - set(matched)
    if missing:
        raise ValueError(
            f"Label Studio 导出缺少 {len(missing)} 个已提交任务，"
            f"例如 {sorted(missing)[:5]}。请导出项目 JSON 并确认全部任务已提交。"
        )

    prediction_path = os.path.join(
        HUMAN_ROOT, f"{group}_R{round_no}_predictions.json"
    )
    prediction_snapshot = load_json(prediction_path, None)
    if not isinstance(prediction_snapshot, dict):
        raise FileNotFoundError(
            f"缺少或无法读取原始预标注快照：{prediction_path}"
        )
    for task in matched.values():
        _restore_prediction_snapshot(task, prediction_snapshot)

    timing = _read_timing(batch["timing_path"], expected_keys)
    correction_stats = {}
    for task in matched.values():
        sid = task["data"]["sample_id"]
        stats = _batch_correction_stats(task, samples[sid])
        correction_stats[task["data"]["task_key"]] = stats
        for field in (
            "verified_boxes", "deleted_false_positives",
            "added_missed_boxes", "corrected_texts",
        ):
            timing[task["data"]["task_key"]][field] = stats[field]
    with open(batch["timing_path"], "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=TIMING_FIELDS)
        writer.writeheader()
        writer.writerows(timing[key] for key in sorted(expected_keys))

    ordered_tasks = [matched[task_key] for task_key in sorted(expected_keys)]
    export_dir = os.path.join(HUMAN_ROOT, "exports", group)
    os.makedirs(export_dir, exist_ok=True)
    canonical_path = os.path.join(export_dir, f"R{round_no}.json")
    dump_json(ordered_tasks, canonical_path)

    if round_no == 1:
        state["common_ids"] = list(batch["ids"])
        state["main_rounds"]["1"] = {
            "new_ids": list(batch["ids"]),
            "dataset_version": f"{C.HUMAN_DATASET_PREFIX}1",
            "model_version": f"{C.HUMAN_MODEL_PREFIX}1",
        }
        annotations = ordered_tasks
        parent = None
        dataset_version, model_version = _version("main", 1)
        strategy = "人工冷启动分层标注"
    else:
        if not state["main_rounds"].get("1"):
            raise RuntimeError("请先完成主线 R1，生成共享冷启动基线。")
        if group == "main":
            prev_round = state["main_rounds"].get(str(round_no - 1))
            if not prev_round:
                raise RuntimeError(f"请先完成主线 R{round_no - 1}。")
            state["main_rounds"][str(round_no)] = {
                "new_ids": list(batch["ids"]),
                "dataset_version": _version(group, round_no)[0],
                "model_version": _version(group, round_no)[1],
            }
            parent = prev_round["dataset_version"]
            strategy = "人工反馈队列优先+模型低置信度选样"
        else:
            if round_no == 2:
                prev_round = state["main_rounds"]["1"]
                parent = prev_round["dataset_version"]
            else:
                prev_round = state["random_rounds"].get(str(round_no - 1))
            if not prev_round:
                raise RuntimeError(f"请先完成随机对照 R{round_no - 1}。")
            state["random_rounds"][str(round_no)] = {
                "new_ids": list(batch["ids"]),
                "dataset_version": _version(group, round_no)[0],
                "model_version": _version(group, round_no)[1],
            }
            if round_no > 2:
                parent = prev_round["dataset_version"]
            strategy = "随机补样同预算对照"
        _save_state(state)
        annotations = _load_batch_annotations(group, round_no)
        dataset_version, model_version = _version(group, round_no)

    cumulative_ids = list(state["common_ids"])
    if round_no > 1:
        group_rounds = state["main_rounds"] if group == "main" else state["random_rounds"]
        for number in range(2, round_no + 1):
            record = group_rounds.get(str(number))
            if not record:
                raise RuntimeError(f"缺少 {group} R{number} 的样本清单。")
            cumulative_ids.extend(record["new_ids"])

    manifest = BUILD.build_version(
        dataset_version,
        cumulative_ids,
        strategy,
        parent=parent,
        extras={
            "human_annotation": True,
            "annotation_batch": key,
            "annotation_seconds": round(sum(
                float(timing[task_key]["elapsed_seconds"])
                for task_key in expected_keys
            ), 2),
        },
        annotations=annotations,
    )
    train_record = TRAIN.train(dataset_version, model_version, C.TRAIN_CFG)
    REC.train_adapter(dataset_version, model_version)
    metrics = EVAL.evaluate(model_version)

    ledger_path, ledger = _main_ledger(group)
    previous_record = ledger[-1] if ledger else None
    if group == "random" and round_no == 2:
        main_baseline = load_json(MAIN_LEDGER_PATH, [])
        previous_record = main_baseline[0] if main_baseline else None
    increments = {}
    previous_metrics = (previous_record or {}).get("metrics", {})
    for metric in ("map50", "text_acc_line", "text_acc_char"):
        increments[f"d_{metric}"] = round(
            metrics[metric] - previous_metrics.get(metric, 0.0), 4
        )
    record = {
        "round": round_no,
        "time": now(),
        "strategy": strategy,
        "dataset_version": dataset_version,
        "model_version": model_version,
        "n_images": manifest["n_images"],
        "n_boxes": manifest["n_boxes"],
        "source_composition": manifest["source_composition"],
        "difficulty_distribution": manifest["difficulty_distribution"],
        "metrics": {
            key: metrics[key] for key in (
                "map50", "precision", "recall", "text_acc_line",
                "text_acc_char", "latency_ms", "model_size_mb",
            )
        },
        "increment": increments,
        "error_types": metrics["total_errors"],
        "reproduce_triplet": train_record.get("reproduce_triplet"),
        "human_annotation": {
            "images_this_round": len(batch["ids"]),
            "elapsed_seconds": round(sum(
                float(timing[task_key]["elapsed_seconds"])
                for task_key in expected_keys
            ), 2),
            "correction_stats": correction_stats,
        },
    }
    if group == "main":
        deployment_record = _human_deploy(
            model_version, dataset_version, metrics
        )
        record["deployment"] = deployment_record
    else:
        record["control_group"] = True
    ledger.append(record)
    dump_json(ledger, ledger_path)

    if round_no == 1:
        benchmark = _benchmark_r1(
            ordered_tasks, timing,
            os.path.join(HUMAN_ROOT, "main_R1_predictions.json"),
        )
        dump_json(benchmark, os.path.join(HUMAN_ROOT, "prelabel_benchmark.json"))
        state["prelabel_benchmark"] = benchmark
    batch["status"] = "completed"
    batch["completed_at"] = now()
    batch["canonical_export"] = canonical_path
    batch["model_version"] = model_version
    batch["dataset_version"] = dataset_version
    state["batches"][key] = batch
    _save_state(state)
    print(f"{key} 已完成：{dataset_version} -> {model_version}")
    print(
        f"mAP@0.5={metrics['map50']:.4f}，"
        f"文本行准确率={metrics['text_acc_line']:.4f}，"
        f"时延={metrics['latency_ms']:.2f} ms"
    )
    print(f"本轮账本：{ledger_path}")
    if group == "main" and round_no < C.HUMAN_ROUNDS:
        print(f"下一步：python src/12_human_rounds.py prepare --round {round_no + 1}")
    elif group == "random" and round_no < C.HUMAN_ROUNDS:
        print(
            "下一步：python src/12_human_rounds.py prepare "
            f"--round {round_no + 1} --group random"
        )
    elif round_no == C.HUMAN_ROUNDS:
        print("三轮完成后，主线和随机对照都完成时运行：")
        print("python src/12_human_rounds.py finalize")


def _finalize():
    main = load_json(MAIN_LEDGER_PATH, [])
    control = load_json(CONTROL_LEDGER_PATH, [])
    if len(main) != C.HUMAN_ROUNDS:
        raise RuntimeError(f"主线账本需要 {C.HUMAN_ROUNDS} 轮，当前 {len(main)} 轮。")
    if len(control) != C.HUMAN_ROUNDS - 1:
        raise RuntimeError(
            f"随机对照需要 R2-R{C.HUMAN_ROUNDS} 共 {C.HUMAN_ROUNDS - 1} 轮，"
            f"当前 {len(control)} 轮。"
        )
    final_main, final_control = main[-1], control[-1]
    attribution = {
        "main_final_map50": final_main["metrics"]["map50"],
        "control_final_map50": final_control["metrics"]["map50"],
        "same_total_images": final_main["n_images"] == final_control["n_images"],
        "main_total_images": final_main["n_images"],
        "control_total_images": final_control["n_images"],
        "strategy_gain": round(
            final_main["metrics"]["map50"] - final_control["metrics"]["map50"], 4
        ),
        "main_marginal_gain": [
            row["increment"]["d_map50"] for row in main[1:]
        ],
        "control_marginal_gain": [
            row["increment"]["d_map50"] for row in control
        ],
        "conclusion": (
            "在相同初始数据、相同候选池与每轮相同补样预算下，"
            "比较反馈/低置信度选样和随机补样的锁定测试集指标。"
            "结论以本次真实人工标注实验结果为准。"
        ),
    }
    output_dir = os.path.join(C.RESULTS, "human_rerun")
    figure_dir = os.path.join(output_dir, "figures")
    os.makedirs(figure_dir, exist_ok=True)
    dump_json(attribution, os.path.join(output_dir, "attribution.json"))
    dump_json(control, os.path.join(output_dir, "control_ledger.json"))

    import matplotlib.pyplot as plt
    rounds = list(range(1, C.HUMAN_ROUNDS + 1))
    main_maps = [row["metrics"]["map50"] for row in main]
    control_maps = [main_maps[0]] + [
        row["metrics"]["map50"] for row in control
    ]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(rounds, main_maps, marker="o", label="Feedback/uncertainty")
    axis.plot(rounds, control_maps, marker="s", linestyle="--", label="Random")
    axis.set_xticks(rounds, [f"R{round_no}" for round_no in rounds])
    axis.set_ylabel("mAP@0.5")
    axis.set_title("Human-labeled three-round model evolution")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(figure_dir, "map50_three_rounds.png"), dpi=160)
    plt.close(figure)

    try:
        ONNX.run(final_main["model_version"])
    except Exception as exc:
        print(f"[ONNX] 最终模型轻量化未完成：{exc}")
    print(json.dumps(attribution, ensure_ascii=False, indent=2))
    print(f"三轮图表：{figure_dir}")


def _status():
    state = _state()
    print(f"Label Studio project id: {state.get('project_id')}")
    for key, batch in sorted(state["batches"].items()):
        print(f"{key}: {batch.get('status')} ({len(batch.get('ids', []))} images)")
    for label, path in (
        ("main ledger", MAIN_LEDGER_PATH),
        ("random ledger", CONTROL_LEDGER_PATH),
    ):
        print(f"{label}: {len(load_json(path, []))} rounds")


def main():
    parser = argparse.ArgumentParser(
        description="Three-round experiment with real Label Studio human corrections."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Import the next batch into Label Studio.")
    prepare.add_argument("--round", type=int, required=True)
    prepare.add_argument("--group", choices=("main", "random"), default="main")
    complete = commands.add_parser("complete", help="Validate export, then train and evaluate.")
    complete.add_argument("--round", type=int, required=True)
    complete.add_argument("--group", choices=("main", "random"), default="main")
    complete.add_argument("--export", required=True, help="Path to Label Studio JSON export.")
    commands.add_parser("finalize", help="Write three-round attribution and final ONNX comparison.")
    commands.add_parser("status", help="Show human rerun progress.")
    args = parser.parse_args()

    if args.command == "prepare":
        _prepare(args.group, args.round)
    elif args.command == "complete":
        _complete(args.group, args.round, args.export)
    elif args.command == "finalize":
        _finalize()
    else:
        _status()


if __name__ == "__main__":
    main()
