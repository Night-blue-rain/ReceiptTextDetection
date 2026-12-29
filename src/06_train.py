# -*- coding: utf-8 -*-
"""
环节④ 模型进化：YOLO 微调 + 「数据集版本 + 训练配置 + 代码版本」三元组复现
--------------------------------------------------
用法：
    python src/06_train.py DS-human-v1 M-human-v1
    python src/06_train.py DS-human-v1 M-human-v1 --epochs 15

训练完成后在 models/runs/<模型版本>/ 下写 reproduce.json：
    dataset_version, train_config_sha256, code_version, weight_sha256, metrics
训练结果写入模型目录，可按 reproduce.json 中的三元组复核。
"""
import os
import sys
import json
import argparse

import env_setup  # noqa: F401
import config as C
import pipeline as P
from utils import dump_json, load_json, now, append_ledger, sha256_file, sha256_obj
from utils import code_fingerprint, read_code_version

import torch
from ultralytics import YOLO


def train(dataset_version, model_version, cfg=None, verbose=True):
    cfg = dict(cfg or C.TRAIN_CFG)
    data_yaml = os.path.join(C.YOLO_DATA, dataset_version, "data.yaml")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError("请先运行 05_build_version.py 生成 " + dataset_version)
    manifest = load_json(os.path.join(C.VERSIONS, dataset_version, C.MANIFEST_NAME), {})
    code_ver = code_fingerprint()
    cfg_hash = sha256_obj(cfg)
    device = cfg.get("device", 0)
    if not torch.cuda.is_available():
        device = "cpu"

    out_dir = os.path.join(C.RUNS, model_version)
    os.makedirs(out_dir, exist_ok=True)
    # 记录完整训练配置（三元组之一）
    cfg_path = os.path.join(out_dir, C.TRAIN_CONFIG_NAME)
    with open(cfg_path, "w", encoding="utf-8") as f:
        for k, v in cfg.items():
            f.write(f"{k}: {v}\n")

    if verbose:
        print(f"[训练] 数据集 {dataset_version} → 模型 {model_version}")
        print(f"        三元组: {dataset_version} + {cfg_hash[:12]} + {code_ver}")
        print(f"        device={device}, epochs={cfg['epochs']}, imgsz={cfg['imgsz']}")

    model = YOLO(os.path.join(C.PRETRAINED, cfg["base_model"]))
    model.train(
        data=data_yaml,
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        lr0=cfg["lr0"],
        optimizer=cfg["optimizer"],
        patience=cfg["patience"],
        seed=cfg["seed"],
        device=device,
        project=C.RUNS,
        name=model_version,
        exist_ok=True,
        workers=0,          # Windows 上避免多进程 dataloader 问题
        verbose=False,
        plots=False,
    )
    best = os.path.join(C.RUNS, model_version, "weights", "best.pt")
    if not os.path.exists(best):
        raise RuntimeError("训练未产出 best.pt: " + best)

    rec = {
        "model_version": model_version,
        "created_at": now(),
        "reproduce_triplet": {
            "dataset_version": dataset_version,
            "train_config_sha256": cfg_hash,
            "code_version": code_ver,
        },
        "dataset_manifest_sha256": manifest.get("sha256_manifest", ""),
        "train_config": cfg,
        "weight_path": os.path.relpath(best, C.ROOT).replace("\\", "/"),
        "weight_sha256": sha256_file(best),
        "weight_size_mb": round(os.path.getsize(best) / 1024 / 1024, 3),
        "framework": "ultralytics YOLO11n (PyTorch)",
    }
    dump_json(rec, os.path.join(out_dir, "reproduce.json"))
    append_ledger("model_versions.jsonl", rec)
    if verbose:
        print(f"[训练完成] {best}  {rec['weight_size_mb']} MB")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_version", nargs="?", default="DS-human-v1")
    ap.add_argument("model_version", nargs="?", default="M-human-v1")
    ap.add_argument("--epochs", type=int, default=0)
    a = ap.parse_args()
    cfg = dict(C.TRAIN_CFG)
    if a.epochs:
        cfg["epochs"] = a.epochs
    train(a.dataset_version, a.model_version, cfg)
