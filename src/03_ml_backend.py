# -*- coding: utf-8 -*-
"""
环节② 智能预标注：Label Studio ML 预测后端（label-studio-ml 协议）
--------------------------------------------------
启动方式（答辩现场可选）：
    label-studio-ml start src/03_ml_backend.py --port 9090 --with \
        model_dir=models/runs
随后在 Label Studio 中通过 POST /api/ml 挂载 http://localhost:9090。

预测后端把「当前线上模型版本」的检测能力 + PaddleOCR 的识别能力
输出为 Label Studio 矩形框 + 每区域转录文本，标注员只做「改错」而非全量重画。
也可离线直接调用：python src/03_ml_backend.py --test <图片路径>
"""
import os
import sys
import json
import argparse

import env_setup  # noqa: F401
import config as C
from utils import load_json, dump_json, now

_OCR = None
_YOLO = None
_YOLO_PATH = None


def current_model_path():
    """读取部署台账，返回当前线上模型权重路径（模型版本 → 部署版本）。"""
    dep = os.path.join(C.LEDGER, "deployment_human.json")
    d = load_json(dep, {"active": None})
    active = d.get("active")
    if active:
        p = active.get("model_path")
        if p and os.path.exists(os.path.join(C.ROOT, p)):
            return os.path.join(C.ROOT, p)
    return None


def get_ocr():
    """懒加载 PaddleOCR（PP-OCR 中文/英文识别），避免每次预测重复初始化。"""
    global _OCR
    if _OCR is None:
        from paddleocr import PaddleOCR
        # enable_mkldnn=False：本机 Paddle 3.3 CPU 版 + OneDNN 对 PIR 模型存在兼容问题，
        # 关闭后推理稳定；识别主干仍为官方 PP-OCRv6 预训练模型。
        _OCR = PaddleOCR(use_doc_orientation_classify=False,
                         use_doc_unwarping=False,
                         use_textline_orientation=False,
                         enable_mkldnn=False)
    return _OCR


def get_yolo(path):
    global _YOLO, _YOLO_PATH
    if _YOLO is None or _YOLO_PATH != path:
        from ultralytics import YOLO
        _YOLO = YOLO(path)
        _YOLO_PATH = path
    return _YOLO


OCR_CACHE_FILE = os.path.join(C.RESULTS, "ocr_cache.json")
MAX_SIDE = 1600   # 大图预缩放上限：SROIE 原图可达 4961x7016，缩放后推理快 5~10 倍


def _paddle_predict(img_path, use_cache=True, sample_id=None):
    """PaddleOCR 检测 + 识别：返回 [{'box':[x1,y1,x2,y2], 'text':str, 'score':float}]。

    两个工程优化（均为真实推理，不改变识别模型）：
      1) 大图按 MAX_SIDE 等比预缩放，输出框坐标再映射回原图像素坐标系；
      2) 按样本 id 缓存识别结果到 results/ocr_cache.json，供预标注、评估、
         在线服务与回流链路共用，保证整条闭环口径一致且现场演示低延迟。
    """
    cache = load_json(OCR_CACHE_FILE, {}) if use_cache else {}
    key = sample_id or os.path.basename(img_path)
    if use_cache and key in cache:
        return cache[key]

    import cv2
    im = cv2.imread(img_path)
    if im is None:
        return []
    h0, w0 = im.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h0, w0))
    inp = cv2.resize(im, (int(w0*scale), int(h0*scale))) if scale < 1 else im
    result = get_ocr().predict(inp)
    out = []
    for page in result:
        d = page if hasattr(page, "keys") else page.json.get("res", page)
        texts = d.get("rec_texts", [])
        polys = d.get("rec_polys", d.get("dt_polys", []))
        scores = d.get("rec_scores", [1.0] * len(texts))
        for i, txt in enumerate(texts):
            poly = polys[i] if i < len(polys) else None
            if poly is None:
                continue
            xs = [float(p[0]) / scale for p in poly]
            ys = [float(p[1]) / scale for p in poly]
            out.append({"box": [min(xs), min(ys), max(xs), max(ys)],
                        "text": txt, "score": float(scores[i]) if i < len(scores) else 1.0})
    if use_cache:
        cache[key] = out
        dump_json(cache, OCR_CACHE_FILE)
    return out


def predict_image(img_path, use_yolo=True, sample_id=None, cache=True):
    """闭环关键点：有线上 YOLO 模型时，用「当前模型版本」提供检测框，
    PaddleOCR 只补文本，实现模型进化反哺预标注；冷启动阶段无模型则用 PaddleOCR 检测。"""
    import cv2
    im = cv2.imread(img_path)
    if im is None:
        return []
    h, w = im.shape[:2]
    recs = _paddle_predict(img_path, use_cache=cache, sample_id=sample_id)
    mp = current_model_path() if use_yolo else None
    if mp:
        # 用进化后的 YOLO 框替换 PaddleOCR 框（按 IoU 就近匹配文本）
        import tiling as T
        recs_y = T.predict_tiled(get_yolo(mp), img_path, conf=0.25)
        det = [{"box": r["box"], "text": "", "score": r["score"]} for r in recs_y]
        for d in det:
            best, bi = 0.0, None
            cx1, cy1, cx2, cy2 = d["box"]
            for j, r in enumerate(recs):
                rx1, ry1, rx2, ry2 = r["box"]
                ix = max(0, min(cx2, rx2) - max(cx1, rx1))
                iy = max(0, min(cy2, ry2) - max(cy1, ry1))
                inter = ix * iy
                area = (cx2-cx1)*(cy2-cy1) + (rx2-rx1)*(ry2-ry1) - inter
                iou = inter / area if area > 0 else 0
                if iou > best:
                    best, bi = iou, j
            if best > 0.3 and bi is not None:
                d["text"] = recs[bi]["text"]
        return det
    return recs


def to_ls_result(records, img_w, img_h, model_version):
    """把内部记录转成 Label Studio 的 result 结构（坐标为百分比）。"""
    result, score = [], []
    for i, r in enumerate(records):
        x1, y1, x2, y2 = r["box"]
        rid = f"region_{i}"
        result.append({
            "id": rid, "from_name": "label", "to_name": "image",
            "type": "rectanglelabels",
            "value": {"x": 100.0*x1/img_w, "y": 100.0*y1/img_h,
                      "width": 100.0*(x2-x1)/img_w, "height": 100.0*(y2-y1)/img_h,
                      "rectanglelabels": [C.CLASS_NAME]},
            "score": r.get("score", 1.0),
        })
        result.append({
            "id": rid + "_txt", "from_name": "transcript", "to_name": "image",
            "type": "textarea", "origin": "prediction",
            "value": {"text": [r.get("text", "")], "x": 100.0*x1/img_w,
                      "y": 100.0*y1/img_h, "width": 100.0*(x2-x1)/img_w,
                      "height": 100.0*(y2-y1)/img_h},
        })
        score.append(r.get("score", 1.0))
    return {"result": result, "score": float(sum(score)/len(score)) if score else 0.0,
            "model_version": model_version}


# ---------------- Label Studio ML 协议入口 ----------------
try:
    from label_studio_ml.model import LabelStudioMLBase

    class OCRMLBackend(LabelStudioMLBase):
        """遵循 label-studio-ml 预测协议：/predict 接收 tasks，返回 predictions。"""

        def predict(self, tasks, context=None, **kwargs):
            import cv2
            from label_studio_tools.core.utils.io import get_local_path
            predictions = []
            mv = os.path.basename(current_model_path() or "PP-OCRv6-pretrained")
            for task in tasks:
                img_url = task["data"].get("image", "")
                try:
                    path = get_local_path(img_url)
                except Exception:
                    path = os.path.join(C.ROOT, img_url.lstrip("/"))
                im = cv2.imread(path)
                if im is None:
                    predictions.append({"result": [], "score": 0.0, "model_version": mv})
                    continue
                h, w = im.shape[:2]
                recs = predict_image(path)
                predictions.append(to_ls_result(recs, w, h, mv))
            return predictions

except Exception as _e:      # pragma: no cover
    print("[warn] label_studio_ml 协议类加载失败：", _e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="", help="本地测试一张图片，输出 LS 预标注 JSON")
    a = ap.parse_args()
    if a.test:
        import cv2
        im = cv2.imread(a.test)
        h, w = im.shape[:2]
        recs = predict_image(a.test)
        print(json.dumps({"image": a.test, "n_regions": len(recs),
                          "prediction": to_ls_result(recs, w, h, "test")},
                         ensure_ascii=False, indent=2))
    else:
        print("请用 label-studio-ml start 启动本后端，或 --test <图片> 本地测试")
