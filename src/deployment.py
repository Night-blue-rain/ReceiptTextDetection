# -*- coding: utf-8 -*-
"""Shared deployment admission and version-history updates."""
import os

import config as C
from utils import dump_json, load_json, now


HUMAN_DEPLOYMENT_PATH = os.path.join(C.LEDGER, "deployment_human.json")


def human_deploy(model_version, dataset_version, metrics):
    deployment = load_json(HUMAN_DEPLOYMENT_PATH, {
        "active": None, "history": [], "rollback_to": None
    })
    previous = deployment["active"]
    previous_map = (
        previous.get("metrics", {}).get("map50", -1.0) if previous else -1.0
    )
    passed = (
        metrics["map50"] >= previous_map
        and metrics["latency_ms"] <= C.ADMISSION["max_latency_ms"]
    )
    run = load_json(os.path.join(C.RUNS, model_version, "reproduce.json"), {})
    deployment_record = {
        "deploy_version": f"DEP-human-v{len(deployment['history']) + 1}",
        "model_version": model_version,
        "dataset_version": dataset_version,
        "model_path": run.get("weight_path", ""),
        "metrics": {
            key: metrics[key] for key in (
                "map50", "text_acc_line", "text_acc_char",
                "latency_ms", "model_size_mb",
            )
        },
        "admission": {
            "prev_map50": previous_map,
            "new_map50": metrics["map50"],
            "latency_ms": metrics["latency_ms"],
            "max_latency_ms": C.ADMISSION["max_latency_ms"],
            "passed": passed,
        },
        "time": now(),
    }
    if passed:
        deployment["rollback_to"] = (
            previous.get("deploy_version") if previous else None
        )
        deployment["active"] = deployment_record
        deployment["history"].append(deployment_record)
        dump_json(deployment, HUMAN_DEPLOYMENT_PATH)
    return deployment_record
