# -*- coding: utf-8 -*-
"""Unlabeled active selection and same-budget random control."""
import os
import random

import env_setup  # noqa: F401
import config as C
import pipeline as P
from utils import append_ledger, dump_json, load_json, now
import numpy as np
from ultralytics import YOLO
import tiling as T


def feedback_queue_ids():
    """Return pending sample IDs reported by the online feedback flow."""
    queue_dir = os.path.join(C.FEEDBACK, "queue")
    ids = []
    if os.path.isdir(queue_dir):
        for name in sorted(os.listdir(queue_dir)):
            if not name.endswith(".json"):
                continue
            record = load_json(os.path.join(queue_dir, name), {})
            sample_id = record.get("sample_id")
            if sample_id and record.get("status", "pending") == "pending":
                ids.append(sample_id)
    return list(dict.fromkeys(ids))


def feedback_select(model_version, used_ids, budget=None, round_no=1):
    """Prioritize real feedback, then select low-confidence samples without labels."""
    budget = budget or C.ROUND_BUDGET
    splits = P.load_splits()
    samples = P.sample_map()
    locked = set(splits["locked_test"])
    used = set(used_ids)
    pool = [
        sample_id for sample_id in splits["candidate_pool"]
        if sample_id not in used and sample_id not in locked
    ]

    cache_path = os.path.join(
        C.RESULTS, f"candidate_uncertainty_{model_version}.json"
    )
    uncertainty = load_json(cache_path, {})
    missing = [sample_id for sample_id in pool if sample_id not in uncertainty]
    if missing:
        run = load_json(
            os.path.join(C.RUNS, model_version, "reproduce.json"), {}
        )
        weight_path = os.path.join(C.ROOT, run.get("weight_path", "")) if run else ""
        if not weight_path or not os.path.exists(weight_path):
            weight_path = os.path.join(
                C.RUNS, model_version, "weights", "best.pt"
            )
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(f"找不到选样模型权重: {weight_path}")

        model = YOLO(weight_path)
        for index, sample_id in enumerate(missing, 1):
            image_path = os.path.join(C.ROOT, samples[sample_id]["image"])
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
                print(f"  无标签候选推理 {index}/{len(missing)}")
        dump_json(uncertainty, cache_path)

    queued = [
        sample_id for sample_id in feedback_queue_ids()
        if sample_id in pool
    ]
    chosen = queued[:budget]
    scored = []
    for sample_id in pool:
        if sample_id in chosen:
            continue
        score = uncertainty.get(sample_id, {}).get("uncertainty", 1.0)
        scored.append((float(score), sample_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen.extend(
        sample_id for _, sample_id in scored[:max(0, budget - len(chosen))]
    )

    if set(chosen) & locked:
        raise AssertionError("选样结果混入锁定测试集！")
    if len(chosen) != min(budget, len(pool)):
        raise RuntimeError(
            f"选样数量不足：请求 {budget}，候选池可用 {len(pool)}，"
            f"实际选出 {len(chosen)}。"
        )
    diagnostics = {
        "selection_signal": "feedback_queue_then_model_uncertainty",
        "queue_priority": queued,
        "n_selected": len(chosen),
        "selection_scores": {
            sample_id: round(score, 4)
            for score, sample_id in scored[:budget]
        },
    }
    dump_json(
        diagnostics,
        os.path.join(C.RESULTS, f"selection_feedback_R{round_no}.json"),
    )
    append_ledger("sampling.jsonl", {
        "time": now(),
        "round": round_no,
        "strategy": "feedback_uncertainty",
        "budget": budget,
        "n_selected": len(chosen),
    })
    return chosen, diagnostics


def random_select(model_version, used_ids, budget=None, round_no=1, seed=None):
    """Select a same-budget random sample from the identical candidate pool."""
    del model_version
    budget = budget or C.ROUND_BUDGET
    splits = P.load_splits()
    locked = set(splits["locked_test"])
    used = set(used_ids)
    pool = [
        sample_id for sample_id in splits["candidate_pool"]
        if sample_id not in used and sample_id not in locked
    ]
    count = min(budget, len(pool))
    rng = random.Random((seed or C.RANDOM_SEED) + round_no * 977)
    chosen = rng.sample(pool, count)
    if set(chosen) & locked:
        raise AssertionError("随机组选样混入锁定测试集！")
    append_ledger("sampling.jsonl", {
        "time": now(),
        "round": round_no,
        "strategy": "random_select",
        "budget": budget,
        "n_selected": len(chosen),
    })
    return chosen
