# -*- coding: utf-8 -*-
"""
环节⑤ 在线服务与反馈回流（Flask）
--------------------------------------------------
接口：
  GET  /                    前端界面（识别结果 + 检测框 + 反馈控件）
  GET  /api/status          当前部署版本 / 模型 / 数据集 / 待处理统计
  GET/POST /api/uploads     列出/保存用户上传的图片
  GET  /api/statistics      错误类型图片数 / 当前回流图片数
  POST /api/recognize       识别接口（当前部署模型；留存原图与预测快照）
  POST /api/feedback        人类反馈：正确/有误、错误类型、改正文本
  POST /api/reflow          异常图像一键回流入标注队列（去重 + 优先级）
  GET  /api/queue           回流任务统计及全部任务图片
  GET  /api/queue/<id>      回流任务及预测框
  POST /api/queue/remove    从当前回流队列移除选中的图片
  POST /api/queue/<id>/annotation 保存人工修正标注
  GET  /api/annotations/export 下载训练流程可读的标注 JSON
  GET  /api/training/status   网页修注训练任务状态
  POST /api/training/start   启动数据版本构建、训练、评估及准入部署
  GET  /api/versions        部署历史（版本切换/回滚用）
  POST /api/deploy          版本切换 / 一键回滚

启动：python web/app.py  →  http://127.0.0.1:5000
"""
import os
import sys
import json
import math
import time
import uuid
import shutil
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import env_setup  # noqa: F401
import config as C
import pipeline as P
from utils import dump_json, load_json, now, append_ledger, read_ledger
from web_feedback import collect_annotated_tasks, select_candidate_samples
from importlib import import_module

from flask import (
    Flask, Response, request, jsonify, render_template, send_from_directory,
    url_for,
)
import cv2
from ultralytics import YOLO

ML = import_module("03_ml_backend")
EVAL = import_module("07_evaluate")

app = Flask(__name__)
SNAP = os.path.join(C.FEEDBACK, "snapshots")
QUEUE = os.path.join(C.FEEDBACK, "queue")
UPLOAD_DIR = os.path.join(C.FEEDBACK, "uploads")
os.makedirs(SNAP, exist_ok=True); os.makedirs(QUEUE, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
TRAINING_JOB_DIR = os.path.join(C.FEEDBACK, "training_jobs")
TRAINING_LATEST_PATH = os.path.join(C.FEEDBACK, "training_latest_job.json")
TRAINING_STATE_PATH = os.path.join(C.FEEDBACK, "training_state.json")
TRAINING_LOCK_PATH = os.path.join(C.FEEDBACK, "training.lock")
TRAINING_SCRIPT_PATH = os.path.join(C.ROOT, "src", "13_web_feedback_round.py")
os.makedirs(TRAINING_JOB_DIR, exist_ok=True)

_MODEL = None; _MODEL_PATH = None
DEPLOY_STATE_PATH = os.path.join(C.LEDGER, "deployment_human.json")
PROJECT_SAMPLE_LIMIT = 10
UPLOAD_MAX_BYTES = 20 * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
app.config["MAX_CONTENT_LENGTH"] = UPLOAD_MAX_BYTES + 1024 * 1024


def deploy_state():
    return load_json(DEPLOY_STATE_PATH,
                     {"active": None, "history": [], "rollback_to": None})


def active_weight():
    st = deploy_state()
    a = st["active"]
    if not a:
        return None
    p = os.path.join(C.ROOT, a.get("model_path", ""))
    return p if os.path.exists(p) else None


def get_model():
    global _MODEL, _MODEL_PATH
    p = active_weight()
    if p is None:
        return None
    if _MODEL is None or _MODEL_PATH != p:
        _MODEL = YOLO(p); _MODEL_PATH = p
    return _MODEL


# ---------------- 页面 ----------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/img/<path:rel>")
def serve_image(rel):
    return send_from_directory(C.ROOT, rel)


# ---------------- 状态 / 样本 ----------------
@app.route("/api/status")
def status():
    st = deploy_state(); a = st["active"]
    ev = load_json(os.path.join(C.RESULTS, f"eval_{a['model_version']}.json"), {}) if a else {}
    return jsonify({
        "deploy": a, "rollback_to": st["rollback_to"],
        "model_path": a.get("model_path") if a else None,
        "metrics": {k: ev.get(k) for k in ["map50", "text_acc_line", "latency_ms", "model_size_mb"]},
        "queue_pending": queue_stats()["pending"],
        "has_model": active_weight() is not None,
        "error_types": C.ERROR_TYPES,
    })


@app.route("/api/samples")
def samples():
    sp = P.load_splits(); sm = P.sample_map()
    active = deploy_state().get("active")
    if not active or not active.get("model_version"):
        return jsonify({"error": "尚无部署模型，无法按置信度选择候选图片"}), 503

    locked_ids = set(sp.get("locked_test", []))
    training_state = load_json(TRAINING_STATE_PATH, {})
    parent_version = (
        training_state.get("dataset_version")
        or active.get("dataset_version")
    )
    used_ids = set()
    if parent_version:
        manifest_path = os.path.join(
            C.VERSIONS, parent_version, C.MANIFEST_NAME
        )
        manifest = load_json(manifest_path, None)
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("items"), list
        ):
            return jsonify({
                "error": f"无法读取父数据集 {parent_version} 的样本清单"
            }), 500
        used_ids = {
            item.get("id") for item in manifest["items"]
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }

    candidate_ids = [
        sample_id for sample_id in sp.get("candidate_pool", [])
        if sample_id in sm and sample_id not in locked_ids
    ]
    pool_ids = set(candidate_ids)
    queued_ids = []
    for name in sorted(os.listdir(QUEUE)):
        if not name.endswith(".json"):
            continue
        item = load_json(os.path.join(QUEUE, name), {})
        sample_id = item.get("sample_id")
        if item.get("status") == "pending" and sample_id in pool_ids:
            queued_ids.append(sample_id)

    model_version = active["model_version"]
    cache_path = os.path.join(
        C.RESULTS, f"candidate_uncertainty_{model_version}.json"
    )
    uncertainty = load_json(cache_path, {})
    if not isinstance(uncertainty, dict):
        uncertainty = {}

    eligible_ids = [
        sample_id for sample_id in candidate_ids if sample_id not in used_ids
    ]
    missing = []
    for sample_id in eligible_ids:
        record = uncertainty.get(sample_id)
        score = record.get("uncertainty") if isinstance(record, dict) else None
        mean_confidence = (
            record.get("mean_confidence") if isinstance(record, dict) else None
        )
        if (
            not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not isinstance(mean_confidence, (int, float))
            or not math.isfinite(mean_confidence)
        ):
            missing.append(sample_id)

    if missing:
        model = get_model()
        if model is None:
            return jsonify({"error": "尚无可用部署模型，无法计算候选图片置信度"}), 503
        import tiling as T
        for index, sample_id in enumerate(missing, 1):
            image_path = os.path.join(C.ROOT, sm[sample_id]["image"])
            predictions = T.predict_tiled(model, image_path, conf=0.01)
            confidences = [float(item["score"]) for item in predictions]
            mean_confidence = (
                float(np.mean(confidences)) if confidences else 0.0
            )
            uncertainty[sample_id] = {
                "mean_confidence": mean_confidence,
                "n_predictions": len(confidences),
                "uncertainty": 1.0 - mean_confidence,
            }
            if index % 100 == 0:
                dump_json(uncertainty, cache_path)
        dump_json(uncertainty, cache_path)

    selected_ids, queued_selected = select_candidate_samples(
        candidate_ids, queued_ids, used_ids, uncertainty, PROJECT_SAMPLE_LIMIT
    )
    return jsonify([
        {
            "id": sample_id,
            "image": url_for("serve_image", rel=sm[sample_id]["image"]),
            "source": sm[sample_id]["source"],
            "mean_confidence": uncertainty[sample_id]["mean_confidence"],
            "selection_reason": (
                "pending_feedback" if sample_id in queued_selected
                else "low_confidence"
            ),
        }
        for sample_id in selected_ids
    ])


def upload_view(metadata):
    return {
        **metadata,
        "image_url": url_for("serve_image", rel=metadata["image"]),
    }


@app.route("/api/uploads", methods=["GET", "POST"])
def uploads():
    if request.method == "GET":
        result = []
        for name in os.listdir(UPLOAD_DIR):
            if not name.endswith(".json"):
                continue
            metadata = load_json(os.path.join(UPLOAD_DIR, name), None)
            if metadata and os.path.isfile(os.path.join(C.ROOT, metadata["image"])):
                result.append(upload_view(metadata))
        return jsonify(sorted(result, key=lambda item: item.get("created_at", "")))

    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "请选择图片文件"}), 400
    extension = os.path.splitext(uploaded.filename)[1].lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        return jsonify({"error": "不支持的图片格式"}), 400
    contents = uploaded.stream.read(UPLOAD_MAX_BYTES + 1)
    if not contents or len(contents) > UPLOAD_MAX_BYTES:
        return jsonify({"error": "图片为空或超过 20 MB 限制"}), 400
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "文件内容无法识别为有效图片"}), 400
    upload_id = uuid.uuid4().hex
    image_name = upload_id + extension
    image_path = os.path.join(UPLOAD_DIR, image_name)
    relative_image = os.path.relpath(image_path, C.ROOT).replace(os.sep, "/")
    metadata = {
        "id": upload_id,
        "sample_id": "upload_" + upload_id,
        "name": os.path.basename(uploaded.filename.replace("\\", "/")),
        "image": relative_image,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "created_at": now(),
    }
    with open(image_path, "wb") as stream:
        stream.write(contents)
    dump_json(metadata, os.path.join(UPLOAD_DIR, upload_id + ".json"))
    return jsonify(upload_view(metadata)), 201


# ---------------- 识别 ----------------
@app.route("/api/recognize", methods=["POST"])
def recognize():
    body = request.get_json(force=True)
    sid = body.get("sample_id")
    sm = P.sample_map()
    upload = None
    if body.get("upload_id"):
        upload_id = body["upload_id"]
        if not isinstance(upload_id, str) or len(upload_id) != 32 or any(
            char not in "0123456789abcdef" for char in upload_id
        ):
            return jsonify({"error": "无效的上传图片 ID"}), 400
        upload = load_json(os.path.join(UPLOAD_DIR, upload_id + ".json"), None)
        if not upload:
            return jsonify({"error": "上传图片不存在"}), 404
        sid = upload["sample_id"]
        image_rel = upload["image"]
        ip = os.path.join(C.ROOT, image_rel)
    elif sid in sm:
        image_rel = sm[sid]["image"]
        ip = os.path.join(C.ROOT, image_rel)
    else:
        return jsonify({"error": "未知样本"}), 400
    model = get_model()
    if model is None:
        return jsonify({"error": "尚无部署模型，请先完成一轮人工模型训练并部署"}), 503
    active = deploy_state()["active"]
    import tiling as T
    t0 = time.perf_counter()
    recs = T.predict_tiled(model, ip, conf=0.25)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    boxes = [{"box": r["box"], "conf": round(r["score"], 3)} for r in recs]
    # 文本识别（PaddleOCR 缓存优先，避免每次都跑整图 OCR）
    cache = load_json(os.path.join(C.RESULTS, "ocr_cache.json"), {})
    ocr = cache.get(sid)
    if ocr is None:
        ocr = [{"box": r["box"], "text": r["text"], "score": r["score"]}
               for r in ML._paddle_predict(ip, sample_id=sid)]
    adapter = EVAL.load_rec_adapter(active["model_version"]) if active else None
    for b in boxes:
        best, txt = 0.3, ""
        for o in ocr:
            v = P.iou(b["box"], o["box"])
            if v > best:
                best, txt = v, o["text"]
        b["text"] = EVAL.apply_adapter(txt, adapter)
    im = cv2.imread(ip)
    if im is None:
        return jsonify({"error": "图像文件无法读取"}), 400
    snap_id = uuid.uuid4().hex[:12]
    snap = {"snapshot_id": snap_id, "time": now(), "sample_id": sid,
            "image": image_rel, "name": upload["name"] if upload else os.path.basename(image_rel),
            "upload_id": upload["id"] if upload else None,
            "width": int(im.shape[1]), "height": int(im.shape[0]),
            "model_version": active["model_version"] if active else None,
            "deploy_version": active["deploy_version"] if active else None,
            "latency_ms": latency, "boxes": boxes}
    dump_json(snap, os.path.join(SNAP, snap_id + ".json"))
    append_ledger("predictions.jsonl", {"time": now(), "snapshot_id": snap_id,
                                        "sample_id": sid, "n_boxes": len(boxes),
                                        "model_version": snap["model_version"]})
    if upload:
        upload["recognized"] = True
        upload["last_recognized_at"] = now()
        dump_json(upload, os.path.join(UPLOAD_DIR, upload["id"] + ".json"))
    return jsonify({"snapshot_id": snap_id,
                    "image": url_for("serve_image", rel=image_rel),
                    "width": im.shape[1], "height": im.shape[0],
                    "boxes": boxes, "latency_ms": latency,
                    "model_version": snap["model_version"],
                    "deploy_version": snap["deploy_version"]})


# ---------------- 人类反馈 ----------------
@app.route("/api/feedback", methods=["POST"])
def feedback():
    b = request.get_json(force=True)
    if not isinstance(b, dict):
        return jsonify({"error": "反馈格式无效"}), 400
    snap_id = b.get("snapshot_id")
    if not isinstance(snap_id, str) or len(snap_id) != 12 or any(
        char not in "0123456789abcdef" for char in snap_id
    ):
        return jsonify({"error": "无效的预测快照 ID"}), 400
    snap = load_json(os.path.join(SNAP, snap_id + ".json"), None)
    if not snap:
        return jsonify({"error": "预测快照不存在（原图与当时预测结果未留存）"}), 404
    error_type = b.get("error_type")
    if error_type not in C.ERROR_TYPES:
        return jsonify({"error": "请选择有效的错误类型"}), 400
    rec = {"feedback_id": uuid.uuid4().hex[:10], "time": now(),
           "snapshot_id": snap_id, "sample_id": snap["sample_id"],
           "correct": False, "error_type": error_type,
           "model_version": snap["model_version"]}
    append_ledger("feedback.jsonl", rec)
    return jsonify({"ok": True, "feedback": rec})


def feedback_statistics():
    images_by_type = {error_type: set() for error_type in C.ERROR_TYPES}
    for record in read_ledger("feedback.jsonl"):
        if record.get("correct", False):
            continue
        error_type = record.get("error_type")
        sample_id = record.get("sample_id")
        if error_type in images_by_type and sample_id:
            images_by_type[error_type].add(sample_id)
    queued_images = {
        item.get("sample_id")
        for name in os.listdir(QUEUE)
        if name.endswith(".json")
        for item in [load_json(os.path.join(QUEUE, name), {})]
        if item.get("sample_id")
        and item.get("status") not in {"removed", "consumed"}
    }
    return {
        "error_images_by_type": {
            error_type: len(sample_ids)
            for error_type, sample_ids in images_by_type.items()
        },
        "total_error_images": len(set().union(*images_by_type.values())),
        "reflow_images": len(queued_images),
    }


@app.route("/api/statistics")
def statistics():
    return jsonify(feedback_statistics())


# ---------------- 网页修注 → 训练闭环 ----------------
def _training_candidates():
    splits = P.load_splits()
    return collect_annotated_tasks(
        QUEUE, P.sample_map(), set(splits.get("locked_test", []))
    )


def _process_is_running(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _latest_training_job():
    job = load_json(TRAINING_LATEST_PATH, None)
    if not isinstance(job, dict):
        return None
    if job.get("status") in {"queued", "running"} and job.get("pid"):
        if not _process_is_running(job["pid"]):
            job["status"] = "failed"
            job["stage"] = "训练进程意外退出"
            log_path = os.path.join(
                TRAINING_JOB_DIR, job["job_id"] + ".log"
            )
            try:
                with open(log_path, encoding="utf-8", errors="replace") as log_file:
                    log_tail = log_file.read()[-12000:]
            except OSError:
                log_tail = ""
            if "KeyboardInterrupt" in log_tail:
                job["error"] = (
                    "训练子进程在加载 PyTorch 运行环境时被中断 "
                    "(KeyboardInterrupt)。查看训练日志确认中断位置。"
                )
            else:
                job["error"] = "训练进程已退出；查看对应训练日志定位原因。"
            job["completed_at"] = now()
            dump_json(job, os.path.join(TRAINING_JOB_DIR, job["job_id"] + ".json"))
            dump_json(job, TRAINING_LATEST_PATH)
            try:
                with open(TRAINING_LOCK_PATH, encoding="utf-8") as lock_file:
                    lock_job_id = lock_file.read().strip()
                if lock_job_id == job["job_id"]:
                    os.remove(TRAINING_LOCK_PATH)
            except FileNotFoundError:
                pass
    return job


@app.route("/api/training/status")
def training_status():
    collected = _training_candidates()
    return jsonify({
        "eligible_count": len(collected["latest_by_sample"]),
        "excluded_upload_count": collected["excluded_uploads"],
        "excluded_locked_count": collected["excluded_locked"],
        "excluded_unknown_count": collected["excluded_unknown"],
        "job": _latest_training_job(),
        "state": load_json(TRAINING_STATE_PATH, None),
    })


@app.route("/api/training/start", methods=["POST"])
def start_feedback_training():
    collected = _training_candidates()
    if not collected["latest_by_sample"]:
        return jsonify({
            "error": "没有可训练的已修注项目样本。用户上传图片暂不纳入训练。",
            "excluded_upload_count": collected["excluded_uploads"],
        }), 400
    current_job = _latest_training_job()
    if current_job and current_job.get("status") in {"queued", "running"}:
        return jsonify({"error": "已有训练任务正在运行", "job": current_job}), 409

    try:
        lock_fd = os.open(
            TRAINING_LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY
        )
    except FileExistsError:
        try:
            with open(TRAINING_LOCK_PATH, encoding="utf-8") as lock_file:
                lock_job_id = lock_file.read().strip()
        except FileNotFoundError:
            lock_job_id = None
        stale_lock = (
            current_job
            and current_job.get("job_id") == lock_job_id
            and current_job.get("status") not in {"queued", "running"}
        ) or (
            current_job
            and current_job.get("job_id") == lock_job_id
            and current_job.get("pid")
            and not _process_is_running(current_job["pid"])
        )
        if stale_lock:
            os.remove(TRAINING_LOCK_PATH)
            lock_fd = os.open(
                TRAINING_LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY
            )
        else:
            return jsonify({"error": "训练任务锁定中，请稍后查看训练状态"}), 409

    job_id = uuid.uuid4().hex
    with os.fdopen(lock_fd, "w", encoding="utf-8") as lock_file:
        lock_file.write(job_id)
    job = {
        "job_id": job_id,
        "status": "queued",
        "stage": "等待后台训练进程",
        "created_at": now(),
        "eligible_sample_count": len(collected["latest_by_sample"]),
        "excluded_upload_count": collected["excluded_uploads"],
        "error": None,
    }
    job_file = os.path.join(TRAINING_JOB_DIR, job_id + ".json")
    dump_json(job, job_file)
    dump_json(job, TRAINING_LATEST_PATH)
    log_path = os.path.join(TRAINING_JOB_DIR, job_id + ".log")
    try:
        with open(log_path, "a", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                [
                    sys.executable,
                    TRAINING_SCRIPT_PATH,
                    "--job-id",
                    job_id,
                ],
                cwd=C.ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=(
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    if os.name == "nt" else 0
                ),
            )
        job = load_json(job_file, job)
        job["pid"] = process.pid
        dump_json(job, job_file)
        dump_json(job, TRAINING_LATEST_PATH)
    except OSError as error:
        try:
            os.remove(TRAINING_LOCK_PATH)
        except FileNotFoundError:
            pass
        job.update({
            "status": "failed",
            "stage": "无法启动后台训练进程",
            "error": str(error),
            "completed_at": now(),
        })
        dump_json(job, job_file)
        dump_json(job, TRAINING_LATEST_PATH)
        return jsonify({"error": "无法启动训练流程：" + str(error)}), 500
    return jsonify({"ok": True, "job": job}), 202


# ---------------- 回流：去重 + 优先级 ----------------
def queue_item_view(item, samples=None):
    samples = P.sample_map() if samples is None else samples
    sample = samples.get(item.get("sample_id"))
    if item.get("status") == "annotated":
        boxes = [
            {"box": [b["x1"], b["y1"], b["x2"], b["y2"]],
             "text": b["text"], "conf": None}
            for b in item.get("annotated_boxes", [])
        ]
    else:
        snapshot = load_json(
            os.path.join(SNAP, item.get("snapshot_id", "") + ".json"), {}
        )
        boxes = snapshot.get("boxes", [])
    features = sample.get("features", {}) if sample else {}
    width = features.get("width", item.get("width"))
    height = features.get("height", item.get("height"))
    if sample is None and (not width or not height):
        image = cv2.imread(os.path.join(C.ROOT, item.get("image", "")))
        if image is not None:
            height, width = image.shape[:2]
    return {
        **item,
        "name": item.get("name") or os.path.basename(item.get("image", "")),
        "image_url": url_for("serve_image", rel=item["image"]),
        "width": width,
        "height": height,
        "boxes": boxes,
    }


def queue_stats(include_items=False):
    items = [
        item for name in os.listdir(QUEUE)
        if name.endswith(".json")
        for item in [load_json(os.path.join(QUEUE, name), {})]
        if item.get("status") not in {"removed", "consumed"}
    ]
    pending = [i for i in items if i.get("status", "pending") == "pending"]
    annotated = [i for i in items if i.get("status") == "annotated"]
    result = {
        "pending": len(pending),
        "annotated": len(annotated),
        "total": len(items),
    }
    if include_items:
        samples = P.sample_map()
        result["items"] = [
            queue_item_view(i, samples)
            for i in sorted(pending, key=lambda i: -i.get("priority", 0))
        ]
        result["all_items"] = [
            queue_item_view(i, samples)
            for i in sorted(items, key=lambda i: i.get("created_at", ""), reverse=True)
        ]
    return result


@app.route("/api/reflow", methods=["POST"])
def reflow():
    """直接回流当前识别图像；不依赖单独的人类反馈提交。"""
    b = request.get_json(force=True)
    snap_id = b.get("snapshot_id")
    snap = load_json(os.path.join(SNAP, snap_id + ".json"), None)
    if not snap:
        return jsonify({"error": "预测快照不存在"}), 404
    key = snap["sample_id"] + "|" + str(snap["model_version"])
    khash = __import__("hashlib").sha256(key.encode()).hexdigest()[:16]
    path = os.path.join(QUEUE, khash + ".json")
    old = load_json(path)
    if old and old.get("status") != "removed":
        if old.get("status") == "consumed":
            return jsonify({
                "ok": True, "deduplicated": True,
                "already_consumed": True, "task": old,
                "queue": queue_stats(),
            })
        old["report_count"] = old.get("report_count", 1) + 1
        old["last_report"] = now()
        already_annotated = old.get("status") == "annotated"
        if not already_annotated:
            old["priority"] = old.get("priority", 1) + 1
        dump_json(old, path)
        append_ledger("reflow.jsonl", {"time": now(), "action": "dedup_merged",
                                       "key": khash, "report_count": old["report_count"],
                                       "already_annotated": already_annotated})
        return jsonify({
            "ok": True, "deduplicated": True,
            "already_annotated": already_annotated, "task": old,
            "queue": queue_stats(),
        })
    task = {"task_id": khash, "status": "pending", "created_at": now(),
            "sample_id": snap["sample_id"], "image": snap["image"],
            "name": snap.get("name") or os.path.basename(snap["image"]),
            "upload_id": snap.get("upload_id"),
            "width": snap.get("width"), "height": snap.get("height"),
            "snapshot_id": snap_id, "prediction_snapshot": "feedback/snapshots/" + snap_id + ".json",
            "model_version": snap["model_version"], "deploy_version": snap["deploy_version"],
            "error_type": "",
            "report_count": 1,
            "priority": 1,
            "priority_note": "重复回流累计提升优先级"}
    dump_json(task, path)
    append_ledger("reflow.jsonl", {"time": now(), "action": "task_created",
                                   "key": khash, "task": task})
    return jsonify({"ok": True, "deduplicated": False, "task": task,
                    "queue": queue_stats()})


@app.route("/api/queue")
def queue():
    return jsonify(queue_stats(include_items=True))


@app.route("/api/queue/remove", methods=["POST"])
def remove_queue_items():
    body = request.get_json(silent=True)
    sample_ids = body.get("sample_ids") if isinstance(body, dict) else None
    if (not isinstance(sample_ids, list) or not sample_ids
            or any(not isinstance(sample_id, str) for sample_id in sample_ids)):
        return jsonify({"error": "请先勾选要移除的回流图片"}), 400
    selected = set(sample_ids)
    removed_sample_ids = set()
    removed_tasks = 0
    for name in os.listdir(QUEUE):
        if not name.endswith(".json"):
            continue
        path = os.path.join(QUEUE, name)
        item = load_json(path, {})
        sample_id = item.get("sample_id")
        if sample_id not in selected or item.get("status") not in {
            "pending", "annotated"
        }:
            continue
        item["status"] = "removed"
        item["removed_at"] = now()
        dump_json(item, path)
        removed_sample_ids.add(sample_id)
        removed_tasks += 1
        append_ledger("reflow.jsonl", {
            "time": item["removed_at"],
            "action": "task_removed",
            "task_id": item.get("task_id"),
            "sample_id": sample_id,
        })
    if not removed_tasks:
        return jsonify({"error": "选中的图片已不在当前回流队列中"}), 404
    return jsonify({
        "ok": True,
        "removed_images": len(removed_sample_ids),
        "removed_tasks": removed_tasks,
        "queue": queue_stats(),
    })


@app.route("/api/queue/<task_id>")
def queue_item(task_id):
    if not task_id or len(task_id) != 16 or any(
        char not in "0123456789abcdef" for char in task_id
    ):
        return jsonify({"error": "无效的回流任务 ID"}), 400
    item = load_json(os.path.join(QUEUE, task_id + ".json"), None)
    if not item or item.get("status") in {"removed", "consumed"}:
        return jsonify({"error": "回流任务不存在"}), 404
    return jsonify(queue_item_view(item))


@app.route("/api/queue/<task_id>/annotation", methods=["POST"])
def save_annotation(task_id):
    if not task_id or len(task_id) != 16 or any(
        char not in "0123456789abcdef" for char in task_id
    ):
        return jsonify({"error": "无效的回流任务 ID"}), 400
    path = os.path.join(QUEUE, task_id + ".json")
    item = load_json(path, None)
    if not item or item.get("status") in {"removed", "consumed"}:
        return jsonify({"error": "回流任务不存在"}), 404
    sample = P.sample_map().get(item.get("sample_id"))
    if not sample and not item.get("upload_id"):
        return jsonify({"error": "样本不存在"}), 404
    if item.get("upload_id") and not load_json(
        os.path.join(UPLOAD_DIR, item["upload_id"] + ".json"), None
    ):
        return jsonify({"error": "上传图片不存在"}), 404
    payload = request.get_json(force=True)
    boxes = payload.get("boxes") if isinstance(payload, dict) else None
    if not isinstance(boxes, list) or not boxes:
        return jsonify({"error": "至少需要一个文本框"}), 400
    width = sample["features"]["width"] if sample else item.get("width")
    height = sample["features"]["height"] if sample else item.get("height")
    if not width or not height:
        return jsonify({"error": "无法获取图像尺寸"}), 400
    normalized = []
    for index, box in enumerate(boxes):
        if not isinstance(box, dict):
            return jsonify({"error": f"第 {index + 1} 个文本框格式无效"}), 400
        raw_coords = [box.get(k) for k in ("x1", "y1", "x2", "y2")]
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               for v in raw_coords):
            return jsonify({"error": f"第 {index + 1} 个文本框坐标无效"}), 400
        try:
            coords = [float(v) for v in raw_coords]
        except OverflowError:
            return jsonify({"error": f"第 {index + 1} 个文本框坐标无效"}), 400
        if any(not math.isfinite(v) for v in coords):
            return jsonify({"error": f"第 {index + 1} 个文本框坐标无效"}), 400
        x1, y1, x2, y2 = coords
        if (x1 < 0 or y1 < 0 or x2 > width or y2 > height
                or x2 <= x1 or y2 <= y1):
            return jsonify({"error": f"第 {index + 1} 个文本框超出图像范围或尺寸无效"}), 400
        text = box.get("text")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": f"第 {index + 1} 个文本框缺少文本"}), 400
        normalized.append({
            "x1": float(x1), "y1": float(y1),
            "x2": float(x2), "y2": float(y2),
            "text": text.strip(),
        })
    item["annotated_boxes"] = normalized
    item["status"] = "annotated"
    item["annotated_at"] = now()
    item["annotation_source"] = "web"
    dump_json(item, path)
    append_ledger("reflow.jsonl", {
        "time": now(), "action": "annotation_saved",
        "task_id": task_id, "sample_id": item["sample_id"],
        "n_boxes": len(normalized),
    })
    return jsonify({"ok": True, "task": queue_item_view(item),
                    "queue": queue_stats()})


@app.route("/api/annotations/export", methods=["GET", "POST"])
def export_annotations():
    selected_samples = None
    if request.method == "POST":
        payload = request.get_json(silent=True)
        sample_ids = payload.get("sample_ids") if isinstance(payload, dict) else None
        if (not isinstance(sample_ids, list) or not sample_ids
                or any(not isinstance(sample_id, str) for sample_id in sample_ids)):
            return jsonify({"error": "请至少选择一张图片"}), 400
        selected_samples = set(sample_ids)
    items = [load_json(os.path.join(QUEUE, f), {}) for f in os.listdir(QUEUE)
             if f.endswith(".json")]
    annotated = [
        item for item in items
        if item.get("status") == "annotated"
    ]
    if not annotated:
        return jsonify({"error": "没有已完成修正标注的回流任务"}), 400
    if selected_samples is not None:
        completed_samples = {item.get("sample_id") for item in annotated}
        incomplete = selected_samples - completed_samples
        if incomplete:
            return jsonify({
                "error": f"有 {len(incomplete)} 张所选图片尚未完成修注，请先提交修注。",
            }), 400
        annotated = [item for item in annotated
                     if item.get("sample_id") in selected_samples]
        if not annotated:
            return jsonify({"error": "所选图片中没有已提交修注的回流图片"}), 400
    samples = P.sample_map()
    latest_by_sample = {}
    for item in annotated:
        sample_id = item["sample_id"]
        current = latest_by_sample.get(sample_id)
        if current is None or item["annotated_at"] > current["annotated_at"]:
            latest_by_sample[sample_id] = item
    exported = []
    for item in sorted(latest_by_sample.values(), key=lambda i: i["sample_id"]):
        sample = samples.get(item["sample_id"])
        if sample is None:
            width, height = item.get("width"), item.get("height")
            if not width or not height:
                snapshot = load_json(
                    os.path.join(SNAP, item.get("snapshot_id", "") + ".json"), {}
                )
                width = width or snapshot.get("width")
                height = height or snapshot.get("height")
            if not width or not height:
                image = cv2.imread(os.path.join(C.ROOT, item.get("image", "")))
                if image is not None:
                    height, width = image.shape[:2]
            if not width or not height:
                return jsonify({
                    "error": f"无法获取回流图片 {item['sample_id']} 的尺寸，不能导出。",
                }), 500
            sample = {
                "id": item["sample_id"],
                "image": item["image"],
                "features": {"width": width, "height": height},
            }
        else:
            sample = dict(sample)
        sample["boxes"] = item["annotated_boxes"]
        record = P.gt_to_ls_annotation(sample, corrections={
            "source": "web_reflow",
            "task_id": item["task_id"],
            "snapshot_id": item["snapshot_id"],
            "model_version": item["model_version"],
        })
        record["data"]["source"] = "线上回流"
        record["data"]["reflow_task_id"] = item["task_id"]
        record["annotations"][0]["completed_by"] = "web"
        record["annotations"][0]["completed_at"] = item["annotated_at"]
        exported.append(record)
    payload = json.dumps(exported, ensure_ascii=False, indent=2).encode("utf-8")
    return Response(
        payload,
        mimetype="application/json",
        headers={"Content-Disposition":
                 'attachment; filename="feedback_reflow_annotations.json"'},
    )


# ---------------- 版本切换 / 回滚 ----------------
@app.route("/api/versions")
def versions():
    st = deploy_state()
    return jsonify({"active": st["active"], "rollback_to": st["rollback_to"],
                    "history": st["history"]})


@app.route("/api/deploy", methods=["POST"])
def deploy():
    b = request.get_json(force=True)
    target = b.get("deploy_version") or b.get("action")
    st = deploy_state()
    if target == "rollback":
        target = st["rollback_to"]
        if not target:
            return jsonify({"error": "无回滚点"}), 400
    rec = next((h for h in st["history"] if h["deploy_version"] == target), None)
    if not rec:
        return jsonify({"error": "部署版本不存在: " + str(target)}), 404
    model_path = os.path.join(C.ROOT, rec.get("model_path", ""))
    if not os.path.isfile(model_path):
        return jsonify({"error": "模型文件不存在: " + rec.get("model_path", "")}), 404
    old = st["active"]
    st["rollback_to"] = old["deploy_version"] if old else None
    st["active"] = rec
    dump_json(st, DEPLOY_STATE_PATH)
    global _MODEL, _MODEL_PATH
    _MODEL, _MODEL_PATH = None, None
    append_ledger("deployments.jsonl", {"time": now(), "action": "api_switch",
                                        "target": target, "from": old["deploy_version"] if old else None})
    return jsonify({"ok": True, "active": rec, "rollback_to": st["rollback_to"]})


if __name__ == "__main__":
    print("部署状态:", deploy_state()["active"])
    app.run(host=C.WEB_HOST, port=C.WEB_PORT, debug=False)
