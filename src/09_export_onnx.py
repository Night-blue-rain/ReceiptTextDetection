# -*- coding: utf-8 -*-
"""
环节⑤ 模型轻量化：ONNX 导出 + INT8 动态量化，给出优化前后定量对比
--------------------------------------------------
对比维度：mAP@0.5、单张时延、模型体积、CPU/GPU 依赖。
评估口径与 07 完全一致（同一锁定测试集），便于说明「时延/体积换来的实际收益」。
"""
import os
import sys
import json
import time
import shutil

import env_setup  # noqa: F401
# 本机已装 onnxruntime(CPU)。ultralytics 检测到 CUDA 时会自动 pip install
# onnxruntime-gpu 触发依赖重装甚至 DLL 删除失败，这里关闭其自动更新检查。
os.environ.setdefault("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")
import config as C
from utils import dump_json, load_json, now, append_ledger
from importlib import import_module

from ultralytics import YOLO

EVAL = import_module("07_evaluate")


def export_and_quantize(model_version):
    run = load_json(os.path.join(C.RUNS, model_version, "reproduce.json"), {})
    wp = os.path.join(C.ROOT, run.get("weight_path", "")) if run else ""
    if not os.path.exists(wp):
        wp = os.path.join(C.RUNS, model_version, "weights", "best.pt")
    outdir = os.path.join(C.ONNX_DIR, model_version)
    os.makedirs(outdir, exist_ok=True)
    pt = YOLO(wp)
    onnx = os.path.abspath(str(pt.export(format="onnx", imgsz=C.TRAIN_CFG["imgsz"],
                                         simplify=True, opset=12, dynamic=False, half=False)))
    # INT8 动态量化（权重 QInt8）
    quant = os.path.join(outdir, "best_int8.onnx")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(onnx, quant, weight_type=QuantType.QInt8)
    except Exception as e:
        print("[量化] 动态量化失败：", e)
        quant = onnx
    # FP16 变体（可运行的第二种轻量化形态）；导出会覆盖 best.onnx，故另存一份
    fp16_dst = os.path.join(outdir, "best_fp16.onnx")
    try:
        fp16_tmp = os.path.abspath(str(pt.export(
            format="onnx", imgsz=C.TRAIN_CFG["imgsz"], simplify=True,
            opset=12, dynamic=False, half=True)))
        shutil.copyfile(fp16_tmp, fp16_dst)
        # 恢复 fp32 的 best.onnx 供后续评估
        onnx = os.path.abspath(str(pt.export(
            format="onnx", imgsz=C.TRAIN_CFG["imgsz"], simplify=True,
            opset=12, dynamic=False, half=False)))
    except Exception as e:
        print("[FP16] 导出失败：", e)
        fp16_dst = onnx
    return wp, onnx, quant, fp16_dst


def size_mb(p):
    return round(os.path.getsize(p) / 1024 / 1024, 3) if os.path.exists(p) else 0.0


def evaluate_variant(weight_path, tag, model_version):
    """复用 07 的评估入口，并把结果文件归属到具体的人工作业模型。"""
    try:
        r = EVAL.evaluate(
            f"{model_version}_{tag}", weight_path=weight_path, use_cache=True
        )
        r["variant_tag"] = tag
        r["artifact_size_mb"] = size_mb(weight_path)
        return r
    except Exception as e:
        return {"variant_tag": tag, "error": str(e),
                "artifact_size_mb": size_mb(weight_path)}


def run(model_version):
    wp, onnx, quant, fp16 = export_and_quantize(model_version)
    print("导出:", onnx, "| INT8:", quant, "| FP16:", fp16)
    rows = []
    for name, path in [("PyTorch(fp32)", wp), ("ONNX(fp32)", onnx),
                       ("ONNX(FP16)", fp16), ("ONNX(INT8动态量化)", quant)]:
        r = evaluate_variant(path, name, model_version)
        rows.append({k: r.get(k) for k in ["variant_tag", "map50", "text_acc_line",
                                           "latency_ms", "artifact_size_mb", "error"]})
        print(f"  {name:22s} mAP@0.5={r.get('map50', '-')} "
              f"时延={r.get('latency_ms', '-')}ms 体积={rows[-1]['artifact_size_mb']}MB")
    base = rows[0]
    for r in rows[1:]:
        if r.get("map50") and base.get("map50"):
            r["size_reduction"] = round(1 - r["artifact_size_mb"] / base["artifact_size_mb"], 4)
            r["speedup"] = round(base["latency_ms"] / r["latency_ms"], 3) if r.get("latency_ms") else None
            r["map_delta"] = round(r["map50"] - base["map50"], 4)
    out = {"model_version": model_version, "created_at": now(), "rows": rows,
           "note": "评估口径与 07 一致（同一锁定测试集）。INT8 动态量化产生 ConvInteger(10) 算子，"
                   "本机 onnxruntime 1.20.1 CPU 未提供实现，故只报告体积收益、不重评精度；"
                   "FP16 为可运行的另一种轻量化形态。"}
    dump_json(out, os.path.join(C.RESULTS, f"onnx_comparison_{model_version}.json"))
    append_ledger("lightweight.jsonl", {"time": now(), "model_version": model_version,
                                        "rows": rows})
    return out


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "M-human-v1")
