# -*- coding: utf-8 -*-
"""
环节① 冷启动：公开数据解析、成像条件覆盖统计、样本划分
--------------------------------------------------
数据来源：ModelScope 公开数据集 OmniData/SROIE（ICDAR 2019 扫描收据 OCR 竞赛），
下载并解压到 data/raw_public/。本脚本把原始 8 点框 + 转录文本解析为
系统内部的统一中间格式，并按可审计的规则划分：

    锁定测试集 locked_test  —— 只用于评估，不参与训练与调参（写死哈希清单）
    冷启动集   cold_start   —— ≤30 张，按成像条件覆盖挑选
    候选池     candidate    —— 其余样本，作为后续「补样 / 线上回流」来源

同时为每张图计算亮度、对比度、清晰度、文本行密度等成像条件特征，
并给出困难类型先验分桶，供反馈选样与错误归因使用。
"""
import os
import json
import random
import hashlib

import env_setup  # noqa: F401  统一处理 DLL 路径
import config as C
from utils import dump_json, load_json, sha256_file

import cv2
import numpy as np
from PIL import Image

random.seed(C.RANDOM_SEED)


def parse_annotation(path):
    """解析 SROIE 的 x1,y1,x2,y2,x3,y3,x4,y4,transcript（文本内可能含逗号）。"""
    boxes = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 8)
            if len(parts) < 9:
                continue
            try:
                coords = [float(v) for v in parts[:8]]
            except ValueError:
                continue
            xs, ys = coords[0::2], coords[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                          "text": parts[8].strip()})
    return boxes


def image_features(img_path, boxes):
    """用 OpenCV 计算成像条件特征（真实测量，非人工指定）。"""
    im = cv2.imread(img_path)
    if im is None:
        return {}
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    heights = [b["y2"] - b["y1"] for b in boxes] or [0]
    widths = [b["x2"] - b["x1"] for b in boxes] or [0]
    return {
        "width": w, "height": h,
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "sharpness": round(sharpness, 2),
        "n_boxes": len(boxes),
        "mean_box_h": round(float(np.mean(heights)), 2),
        "max_text_len": max([len(b["text"]) for b in boxes] or [0]),
        "mean_box_w": round(float(np.mean(widths)), 2),
    }


def difficulty_tags(feat):
    """按成像条件给出困难类型先验分桶（用于闭环的定向选样与错误归因）。"""
    tags = []
    if feat.get("sharpness", 999) < 120 or feat.get("contrast", 999) < 35:
        tags.append("模糊/低对比")
    if feat.get("mean_box_h", 99) < 14:
        tags.append("密集小字")
    if feat.get("max_text_len", 0) > 32:
        tags.append("长文本行")
    if feat.get("brightness", 128) < 90 or feat.get("brightness", 128) > 200:
        tags.append("光照不均")
    if not tags:
        tags.append("常规")
    return tags


def build_index():
    """扫描 raw_public，产出标准中间格式索引。"""
    samples = []
    for split, folder in [("training", "training"), ("test", "test")]:
        img_dir = os.path.join(C.RAW_PUBLIC, "imgs", folder)
        ann_dir = os.path.join(C.RAW_PUBLIC, "annotations", folder)
        if not os.path.isdir(img_dir):
            continue
        for name in sorted(os.listdir(img_dir)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(name)[0]
            ann = os.path.join(ann_dir, stem + ".txt")
            if not os.path.exists(ann):
                continue
            boxes = parse_annotation(ann)
            if not boxes:
                continue
            ip = os.path.join(img_dir, name)
            feat = image_features(ip, boxes)
            sid = "SROIE-" + stem
            samples.append({
                "id": sid,
                "split_src": split,
                "image": os.path.relpath(ip, C.ROOT).replace("\\", "/"),
                "annotation": os.path.relpath(ann, C.ROOT).replace("\\", "/"),
                "sha256": sha256_file(ip),
                "source": "公开数据(SROIE/ICDAR2019)",
                "features": feat,
                "difficulty": difficulty_tags(feat),
                "boxes": boxes,
            })
    dump_json(samples, os.path.join(C.DATA, "standard", "samples.json"))
    return samples


def make_splits(samples):
    """划分锁定测试集 / 冷启动集 / 候选池，并给出成像条件覆盖统计。"""
    # 锁定测试集：从原始 test 划分中取，按 id 稳定排序后取前 N 张，写死哈希清单
    test_pool = sorted([s for s in samples if s["split_src"] == "test"], key=lambda s: s["id"])
    locked = test_pool[:C.LOCKED_TEST_N]
    train_pool = [s for s in samples if s["split_src"] == "training"]

    # 冷启动：按困难类型分层抽样，保证 ≤30 张同时覆盖多种成像条件
    rng = random.Random(C.RANDOM_SEED)
    by_tag = {}
    for s in train_pool:
        for t in s["difficulty"]:
            by_tag.setdefault(t, []).append(s)
    cold, seen = [], set()
    tags_order = C.ERROR_TYPES + ["常规"]
    while len(cold) < C.COLD_START_N:
        for t in tags_order:
            pool = [s for s in by_tag.get(t, []) if s["id"] not in seen]
            if pool and len(cold) < C.COLD_START_N:
                s = rng.choice(pool)
                seen.add(s["id"])
                cold.append(s)
        if len(seen) >= len(train_pool):
            break
    # 补足
    for s in rng.sample(train_pool, len(train_pool)):
        if len(cold) >= C.COLD_START_N:
            break
        if s["id"] not in seen:
            seen.add(s["id"]); cold.append(s)

    cold_ids = {s["id"] for s in cold}
    candidate = [s for s in train_pool if s["id"] not in cold_ids]

    splits = {
        "created_at": __import__("utils").now(),
        "seed": C.RANDOM_SEED,
        "source_dataset": "ModelScope OmniData/SROIE (ICDAR 2019)",
        "source_url": "https://www.modelscope.cn/datasets/OmniData/SROIE",
        "locked_test": [s["id"] for s in locked],
        "locked_test_hash": hashlib.sha256(
            ("|".join(s["sha256"] for s in locked)).encode()).hexdigest(),
        "cold_start": [s["id"] for s in cold],
        "candidate_pool": [s["id"] for s in candidate],
        "cold_start_coverage": {t: sum(1 for s in cold if t in s["difficulty"])
                                for t in tags_order},
        "note": "锁定测试集仅用于评估，训练/调参/选样均不读取该集合标签",
    }
    dump_json(splits, os.path.join(C.DATA, "splits.json"))
    return splits


if __name__ == "__main__":
    os.makedirs(os.path.join(C.DATA, "standard"), exist_ok=True)
    s = load_json(os.path.join(C.DATA, "standard", "samples.json"))
    if not s:
        print("解析公开数据标注 ...")
        s = build_index()
    print("样本总数", len(s))
    sp = make_splits(s)
    print("锁定测试集", len(sp["locked_test"]), "张，哈希", sp["locked_test_hash"][:16])
    print("冷启动", len(sp["cold_start"]), "张；候选池", len(sp["candidate_pool"]), "张")
    print("冷启动成像条件覆盖", sp["cold_start_coverage"])
    from collections import Counter
    print("全库困难类型分布", dict(Counter(t for x in s for t in x["difficulty"])))
