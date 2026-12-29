# -*- coding: utf-8 -*-
"""答辩现场演示预热：为 /api/samples 暴露的候选池样本预建 PaddleOCR 识别缓存。

为什么需要：web/app.py 的 /api/recognize 会读 results/ocr_cache.json，
若样本不在缓存里会现场调用 PaddleOCR 整图推理（大图可达十几秒），
影响上台演示节奏。本脚本用与闭环完全相同的 _paddle_predict（同一缩放、
同一缓存、同一识别主干）提前把结果写入缓存，不改变任何实验口径。

运行： PY src/12_prewarm_demo_cache.py
"""
import os
import sys
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_setup  # noqa: F401  修复 Windows 下 DLL 路径
import config as C
import pipeline as P
from utils import load_json

ML = importlib.import_module("03_ml_backend")


def main():
    sp = P.load_splits()
    sm = P.sample_map()
    ids = sp["candidate_pool"][:20]          # 与 web/app.py 的 /api/samples 完全一致
    cache = load_json(os.path.join(C.RESULTS, "ocr_cache.json"), {})
    todo = [i for i in ids if i in sm and i not in cache]
    print(f"演示样本 {len(ids)} 张，已缓存 {len(ids) - len(todo)} 张，待预热 {len(todo)} 张")
    for k, sid in enumerate(todo, 1):
        ip = os.path.join(C.ROOT, sm[sid]["image"])
        recs = ML._paddle_predict(ip, sample_id=sid)
        print(f"[{k}/{len(todo)}] {sid}: {len(recs)} 行文本 -> 已写入缓存", flush=True)
    print("预热完成：", os.path.join(C.RESULTS, "ocr_cache.json"))


if __name__ == "__main__":
    main()
