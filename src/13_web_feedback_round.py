# -*- coding: utf-8 -*-
"""Build, train, evaluate, and conditionally deploy web-corrected samples."""
import argparse
import os
import re
from importlib import import_module

import config as C
from utils import append_ledger, dump_json, load_json, now
from web_feedback import collect_annotated_tasks, merge_annotation_tasks
from deployment import human_deploy

JOB_DIR = os.path.join(C.FEEDBACK, "training_jobs")
LATEST_JOB_PATH = os.path.join(C.FEEDBACK, "training_latest_job.json")
TRAINING_STATE_PATH = os.path.join(C.FEEDBACK, "training_state.json")
LOCK_PATH = os.path.join(C.FEEDBACK, "training.lock")
os.makedirs(JOB_DIR, exist_ok=True)


def job_path(job_id):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id or ""):
        raise ValueError("无效的训练任务 ID")
    return os.path.join(JOB_DIR, job_id + ".json")


def update_job(job_id, **changes):
    path = job_path(job_id)
    job = load_json(path, None)
    if job is None:
        raise FileNotFoundError("找不到训练任务：" + job_id)
    job.update(changes)
    job["updated_at"] = now()
    dump_json(job, path)
    dump_json(job, LATEST_JOB_PATH)
    return job


def _next_version(prefix, folders):
    pattern = re.compile(re.escape(prefix) + r"(\d+)$")
    versions = []
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            match = pattern.fullmatch(name)
            if match:
                versions.append(int(match.group(1)))
    return f"{prefix}{max(versions, default=0) + 1}"


def _load_parent_annotations(dataset_version):
    manifest_path = os.path.join(
        C.VERSIONS, dataset_version, C.MANIFEST_NAME
    )
    annotations_path = os.path.join(
        C.VERSIONS, dataset_version, "annotations.json"
    )
    manifest = load_json(manifest_path, None)
    annotations = load_json(annotations_path, None)
    if not isinstance(manifest, dict) or not isinstance(annotations, list):
        raise RuntimeError(
            f"父数据集 {dataset_version} 缺少 manifest.json 或 annotations.json"
        )
    ids = [item.get("id") for item in manifest.get("items", [])]
    if not ids or any(not isinstance(sample_id, str) for sample_id in ids):
        raise RuntimeError(f"父数据集 {dataset_version} 没有有效样本清单")
    by_id = {}
    for task in annotations:
        sample_id = task.get("data", {}).get("sample_id")
        if sample_id in ids:
            if sample_id in by_id:
                raise RuntimeError(f"父数据集存在重复标注：{sample_id}")
            by_id[sample_id] = task
    missing = set(ids) - set(by_id)
    if missing:
        raise RuntimeError(
            f"父数据集缺少 {len(missing)} 张图片的标注，无法安全累积"
        )
    return ids, by_id


def _consume_tasks(sample_ids, dataset_version, model_version, deployment):
    consumed_at = now()
    sample_ids = set(sample_ids)
    queue_dir = os.path.join(C.FEEDBACK, "queue")
    for name in os.listdir(queue_dir):
        if not name.endswith(".json"):
            continue
        path = os.path.join(queue_dir, name)
        item = load_json(path, {})
        if item.get("status") != "annotated" or item.get("sample_id") not in sample_ids:
            continue
        item["status"] = "consumed"
        item["consumed_at"] = consumed_at
        item["dataset_version"] = dataset_version
        item["model_version"] = model_version
        item["deployment_version"] = (
            deployment.get("deploy_version") if deployment.get("admission", {}).get("passed")
            else None
        )
        item["admission_passed"] = bool(
            deployment.get("admission", {}).get("passed")
        )
        dump_json(item, path)
        append_ledger("reflow.jsonl", {
            "time": consumed_at,
            "action": "annotation_consumed",
            "task_id": item.get("task_id"),
            "sample_id": item.get("sample_id"),
            "dataset_version": dataset_version,
            "model_version": model_version,
            "deployment_version": item["deployment_version"],
            "admission_passed": item["admission_passed"],
        })


def run_job(job_id):
    lock_contents = ""
    try:
        with open(LOCK_PATH, encoding="utf-8") as lock_file:
            lock_contents = lock_file.read().strip()
        if lock_contents != job_id:
            raise RuntimeError("训练任务锁不匹配，拒绝并行运行")

        update_job(job_id, status="running", stage="加载训练运行环境")
        import env_setup  # noqa: F401
        import pipeline as P
        BUILD = import_module("05_build_version")

        update_job(job_id, stage="校验修注与数据版本")
        samples = P.sample_map()
        splits = P.load_splits()
        locked_ids = set(splits.get("locked_test", []))
        collected = collect_annotated_tasks(
            os.path.join(C.FEEDBACK, "queue"), samples, locked_ids
        )
        corrections = collected["latest_by_sample"]
        if not corrections:
            raise RuntimeError("没有可纳入训练的项目样本修注")

        deployment_state = load_json(
            os.path.join(C.LEDGER, "deployment_human.json"),
            {"active": None, "history": [], "rollback_to": None},
        )
        active = deployment_state.get("active")
        training_state = load_json(TRAINING_STATE_PATH, {})
        parent_version = (
            training_state.get("dataset_version")
            or (active or {}).get("dataset_version")
        )
        if not parent_version:
            raise RuntimeError("没有可用的父数据集版本，请先部署一个基线模型")
        active_model_path = os.path.join(
            C.ROOT, (active or {}).get("model_path", "")
        )
        if not active or not os.path.isfile(active_model_path):
            raise RuntimeError("当前部署模型权重不存在，无法微调")

        parent_ids, annotation_by_id = _load_parent_annotations(parent_version)
        correction_annotations = {}
        for sample_id, item in corrections.items():
            if sample_id in locked_ids:
                raise RuntimeError(f"锁定测试集图片不能参与训练：{sample_id}")
            if sample_id not in samples:
                raise RuntimeError(f"样本索引中不存在：{sample_id}")
            boxes = item.get("annotated_boxes")
            if not isinstance(boxes, list) or not boxes:
                raise RuntimeError(f"{sample_id} 没有可用的修正文本框")
            sample = dict(samples[sample_id])
            sample["boxes"] = boxes
            task = P.gt_to_ls_annotation(sample, corrections={
                "source": "web_reflow",
                "task_id": item.get("task_id"),
                "snapshot_id": item.get("snapshot_id"),
                "model_version": item.get("model_version"),
            })
            task["data"]["source"] = "线上回流"
            task["data"]["reflow_task_id"] = item.get("task_id")
            task["annotations"][0]["completed_by"] = "web"
            task["annotations"][0]["completed_at"] = item.get("annotated_at")
            correction_annotations[sample_id] = task

        merged_ids, annotations = merge_annotation_tasks(
            parent_ids, annotation_by_id, correction_annotations
        )
        dataset_version = _next_version("DS-web-v", [C.VERSIONS])
        model_version = _next_version("M-web-v", [C.RUNS])
        update_job(
            job_id,
            stage="构建累积数据集",
            dataset_version=dataset_version,
            model_version=model_version,
            sample_count=len(merged_ids),
            new_sample_count=len(corrections),
            parent_dataset_version=parent_version,
        )
        manifest = BUILD.build_version(
            dataset_version,
            merged_ids,
            "网页线上回流修注累积",
            parent=parent_version,
            extras={
                "web_feedback": True,
                "parent_model_version": active.get("model_version"),
                "reflow_task_ids": sorted(
                    item.get("task_id", "") for item in corrections.values()
                ),
                "new_sample_ids": sorted(corrections),
            },
            annotations=annotations,
        )

        TRAIN = import_module("06_train")
        REC = import_module("06b_rec_adapter")
        EVAL = import_module("07_evaluate")
        update_job(job_id, stage="微调检测模型")
        train_config = dict(C.TRAIN_CFG)
        train_config["base_model"] = active_model_path
        train_record = TRAIN.train(
            dataset_version, model_version, train_config
        )
        update_job(job_id, stage="更新 OCR 领域适配层")
        REC.train_adapter(dataset_version, model_version)
        update_job(job_id, stage="评估锁定测试集")
        metrics = EVAL.evaluate(model_version)
        update_job(job_id, stage="检查部署准入")
        deployment = human_deploy(model_version, dataset_version, metrics)
        append_ledger("deployments.jsonl", {
            "time": now(),
            "action": "web_feedback_training",
            "deploy_version": (
                deployment.get("deploy_version")
                if deployment.get("admission", {}).get("passed")
                else None
            ),
            "model_version": model_version,
            "dataset_version": dataset_version,
            "admission_passed": bool(
                deployment.get("admission", {}).get("passed")
            ),
            "metrics": {
                key: metrics.get(key) for key in (
                    "map50", "text_acc_line", "text_acc_char",
                    "latency_ms", "model_size_mb",
                )
            },
        })

        _consume_tasks(
            corrections.keys(), dataset_version, model_version, deployment
        )
        active_after = load_json(
            os.path.join(C.LEDGER, "deployment_human.json"), {}
        ).get("active")
        dump_json({
            "dataset_version": dataset_version,
            "model_version": model_version,
            "deployment_version": (
                deployment.get("deploy_version")
                if deployment.get("admission", {}).get("passed")
                else None
            ),
            "admission_passed": bool(
                deployment.get("admission", {}).get("passed")
            ),
            "active_model_version": (
                active_after.get("model_version") if active_after else None
            ),
            "updated_at": now(),
            "job_id": job_id,
        }, TRAINING_STATE_PATH)
        result = {
            "dataset_version": dataset_version,
            "model_version": model_version,
            "parent_dataset_version": parent_version,
            "parent_model_version": active.get("model_version"),
            "sample_count": manifest["n_images"],
            "new_sample_count": len(corrections),
            "sample_ids": sorted(corrections),
            "metrics": {
                key: metrics.get(key) for key in (
                    "map50", "text_acc_line", "text_acc_char",
                    "latency_ms", "model_size_mb",
                )
            },
            "deployment": deployment,
            "deployed": bool(deployment.get("admission", {}).get("passed")),
            "weight_path": train_record.get("weight_path"),
        }
        update_job(
            job_id,
            status="succeeded",
            stage="训练和评估完成",
            completed_at=now(),
            result=result,
            error=None,
        )
    except Exception as error:
        update_job(
            job_id,
            status="failed",
            stage="训练流程失败",
            completed_at=now(),
            error=str(error),
        )
        raise
    finally:
        try:
            with open(LOCK_PATH, encoding="utf-8") as lock_file:
                current_lock = lock_file.read().strip()
            if current_lock == job_id:
                os.remove(LOCK_PATH)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    run_job(args.job_id)
