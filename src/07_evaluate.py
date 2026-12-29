# -*- coding: utf-8 -*-
"""
环节④ 锁定测试集评估（唯一评估入口）
--------------------------------------------------
锁定测试集由 data/splits.json 写死（含聚合哈希），评估脚本只读该集合，
训练 / 调参 / 选样脚本均不接触它，满足「锁定测试集仅用于评估」。

指标：
  - mAP@0.5（单类 text_line，全点插值 AP）
  - 文本准确率（行级 exact match / 字符级 1-CER，PaddleOCR 识别 + 领域纠错层）
  - 单张推理时延（实测 ms）、模型体积（MB）
  - 错误类型分布（漏检/误检按 5 类归因）
  - 每图明细，供错误分析与精度-时延权衡图表使用
"""
import os
import sys
import json
import time
import difflib

import env_setup  # noqa: F401
import config as C
import pipeline as P
from utils import dump_json, load_json, now, append_ledger, sha256_file
from importlib import import_module

import numpy as np
from ultralytics import YOLO
import tiling as T

ML = import_module("03_ml_backend")
OCR_CACHE = os.path.join(C.RESULTS, "ocr_cache.json")


# ---------------- PaddleOCR 识别缓存（只在锁定测试集上建立一次） ----------------
def build_ocr_cache(force=False):
    """与 03_ml_backend 共用 results/ocr_cache.json，按 sample_id 复用识别结果。"""
    cache = load_json(OCR_CACHE, {})
    sp = P.load_splits(); samples = P.sample_map()
    missing = [sid for sid in sp["locked_test"] if sid not in cache] if not force else sp["locked_test"]
    if not missing:
        return cache
    print(f"[OCR缓存] 补齐锁定测试集识别结果 {len(missing)} 张 ...")
    for i, sid in enumerate(missing, 1):
        s = samples[sid]
        recs = ML._paddle_predict(os.path.join(C.ROOT, s["image"]), sample_id=sid)
        cache[sid] = [{"box": r["box"], "text": r["text"], "score": r["score"]} for r in recs]
        if i % 10 == 0:
            print(f"  {i}/{len(missing)}")
            dump_json(cache, OCR_CACHE)
    dump_json(cache, OCR_CACHE)
    return cache


def load_rec_adapter(model_version):
    """加载与模型版本对应的识别纠错/词典适配层（06b 训练产物）。"""
    p = os.path.join(C.MODELS, "rec_adapter_" + model_version + ".json")
    return load_json(p, None)


def apply_adapter(text, adapter):
    """应用领域词典纠错：若识别文本与词典词条的编辑距离 ≤1，则纠正为词典词。"""
    if not adapter or not text:
        return text
    words = adapter.get("words", [])
    up = text.upper()
    best, bd = None, 2
    for w in words:
        if abs(len(w) - len(up)) > 1:
            continue
        # 快速编辑距离（长度差 ≤1）
        d = sum(a != b for a, b in zip(up, w)) + abs(len(up) - len(w))
        if d < bd:
            bd, best = d, w
    return best if (best and bd <= 1 and len(up) >= 3) else text


def edit_distance(a, b):
    """Levenshtein 距离，用于字符级准确率 1-CER。"""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            dp[j] = min(prev[j] + 1, dp[j - 1] + 1, prev[j - 1] + (a[i-1] != b[j-1]))
    return dp[n]


def ap_from_records(conf_tp, total_gt):
    """全点插值 AP@0.5（单类）。conf_tp: [(conf, is_tp)]"""
    if total_gt == 0:
        return 0.0
    arr = sorted(conf_tp, key=lambda x: -x[0])
    tp = fp = 0
    rs, ps = [], []
    for c, is_tp in arr:
        tp += int(is_tp); fp += int(not is_tp)
        rs.append(tp / total_gt); ps.append(tp / (tp + fp))
    r = [0.0] + rs + [1.0]
    p = [1.0] + ps + [0.0]
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    return float(sum((r[i+1] - r[i]) * p[i+1] for i in range(len(r) - 1)))


def evaluate(model_version, weight_path=None, use_cache=True):
    sp = P.load_splits(); samples = P.sample_map()
    run = load_json(os.path.join(C.RUNS, model_version, "reproduce.json"), {})
    wp = weight_path or os.path.join(C.ROOT, run.get("weight_path", "")) if run else weight_path
    if not wp or not os.path.exists(wp):
        wp = os.path.join(C.RUNS, model_version, "weights", "best.pt")
    if not os.path.exists(wp):
        raise FileNotFoundError("找不到模型权重 " + wp)

    model = YOLO(wp)
    cache = build_ocr_cache() if use_cache else {}
    adapter = load_rec_adapter(model_version)

    conf_tp, per_image, err = [], [], {t: {"fn": 0, "fp": 0} for t in C.ERROR_TYPES}
    latency, total_gt, n_text_ok, n_text_total, n_char_dist, n_char = [], 0, 0, 0, 0, 0
    for sid in sp["locked_test"]:
        s = samples[sid]
        gt = P.gt_boxes(s)
        ip = os.path.join(C.ROOT, s["image"])
        t0 = time.perf_counter()
        # 切片推理（与训练数据生成口径一致），结果已映射回原图像素坐标
        recs = T.predict_tiled(model, ip, conf=0.05)
        latency.append((time.perf_counter() - t0) * 1000)
        pred = [{"box": r["box"], "score": r["score"], "text": ""} for r in recs]
        pairs, fp, fn = P.match_boxes(pred, gt, 0.5)
        matched_p = {p[0] for p in pairs}
        for i, p in enumerate(pred):
            conf_tp.append((p["score"], i in matched_p))
        total_gt += len(gt)

        # 文本准确率：用 YOLO 检测框匹配 PaddleOCR 缓存中的识别文本
        ocr = cache.get(sid, [])
        for pi, gi, iou_v in pairs:
            # 找到与该预测框最匹配的 OCR 框，取其文本
            best, bt = 0.3, ""
            for o in ocr:
                v = P.iou(pred[pi]["box"], o["box"])
                if v > best:
                    best, bt = v, o["text"]
            if bt:
                t = apply_adapter(bt, adapter)
                g = gt[gi]["text"]
                nt, ng = t.strip().upper(), g.strip().upper()
                n_text_total += 1
                if nt == ng:
                    n_text_ok += 1
                n_char_dist += edit_distance(nt, ng)
                n_char += max(1, len(ng))

        eb = P.error_breakdown(s, pred, gt, pairs, fp, fn,
                               s["features"]["width"], s["features"]["height"])
        for t in err:
            err[t]["fn"] += eb[t]["fn"]; err[t]["fp"] += eb[t]["fp"]
        per_image.append({"id": sid, "n_gt": len(gt), "n_pred": len(pred),
                          "tp": len(pairs), "fp": len(fp), "fn": len(fn)})

    pr = sum(1 for _, t in conf_tp if t)
    out = {
        "model_version": model_version,
        "evaluated_at": now(),
        "dataset_version": run.get("reproduce_triplet", {}).get("dataset_version"),
        "reproduce_triplet": run.get("reproduce_triplet"),
        "locked_test_hash": sp["locked_test_hash"],
        "locked_test_n": len(sp["locked_test"]),
        "map50": round(ap_from_records(conf_tp, total_gt), 4),
        "precision": round(pr / max(1, len(conf_tp)), 4),
        "recall": round(pr / max(1, total_gt), 4),
        "text_acc_line": round(n_text_ok / max(1, n_text_total), 4),
        "text_acc_char": round(1 - n_char_dist / max(1, n_char), 4),
        "latency_ms": round(float(np.mean(latency)), 2),
        "latency_p95_ms": round(float(np.percentile(latency, 95)), 2),
        "model_size_mb": round(os.path.getsize(wp) / 1024 / 1024, 3),
        "error_types": err,
        "total_errors": {k: sum(v.values()) for k, v in err.items()},
        "rec_adapter_applied": bool(adapter),
        "per_image": per_image,
    }
    dump_json(out, os.path.join(C.RESULTS, f"eval_{model_version}.json"))
    append_ledger("evaluations.jsonl", {k: v for k, v in out.items() if k != "per_image"})
    print(f"[评估] {model_version}: mAP@0.5={out['map50']:.4f} "
          f"文本行准确率={out['text_acc_line']:.4f} 字符准确率={out['text_acc_char']:.4f} "
          f"时延={out['latency_ms']:.1f}ms 体积={out['model_size_mb']:.2f}MB")
    return out


if __name__ == "__main__":
    mv = sys.argv[1] if len(sys.argv) > 1 else "M-human-v1"
    evaluate(mv)
