# -*- coding: utf-8 -*-
"""
文档图像切片（tiling）工具 —— 本作业的关键工程决策
--------------------------------------------------
问题：SROIE 票据原图可达 4961×7016，文本行框高仅约 20~40 px，
归一化后约 0.005；整图 resize 到 640 后框高不足 4 px，
YOLO 的最小检测头（stride 8）几乎无法学习，实测 mAP@0.5 仅 0.05。

替代方案对比（写入报告「关键设计论证」）：
  A 直接整图 + 更大 imgsz(1280)：框高仍约 7px，且显存/时延翻倍，效果有限；
  B 切片（采用）：先把长边压到 1600，再按 640×640 重叠网格切片，
    文本行框在切片上约 15~25 px，处于 YOLO 可学习范围；
  C 换用 PaddleOCR 检测器做主力：违背「YOLO 微调」的考核要求。

坐标契约：系统内部（GT、OCR 缓存、LS 标注、错误统计）一律使用**原图像素坐标**；
切片只发生在 YOLO 训练数据生成与推理阶段，推理结果映射回原图后再交给评估/选样/前端。
"""
import os
import json
import cv2
import numpy as np

import env_setup  # noqa: F401
import config as C

LONG_SIDE = 1600
TILE = 640
OVERLAP = 96
STEP = TILE - OVERLAP


def scale_image(path):
    """等比缩放使长边 ≤ LONG_SIDE，返回 (缩放图, scale, sw, sh)。"""
    im = cv2.imread(path)
    if im is None:
        return None, 1.0, 0, 0
    h, w = im.shape[:2]
    s = min(1.0, LONG_SIDE / max(h, w))
    sm = cv2.resize(im, (int(w*s), int(h*s))) if s < 1 else im
    h2, w2 = sm.shape[:2]
    return sm, s, w2, h2


def tile_grid(sw, sh):
    """返回覆盖整张缩放图的 (x, y) 左上角列表，带 OVERLAP 重叠。"""
    def axis(n):
        xs = list(range(0, max(1, n - TILE + 1), STEP)) or [0]
        if xs[-1] + TILE < n:
            xs.append(max(0, n - TILE))
        return xs
    return [(x, y) for y in axis(sh) for x in axis(sw)]


def tile_image(sm, x, y):
    """取出一个 640×640 切片，边缘不足时补灰边。"""
    t = sm[y:y+TILE, x:x+TILE]
    if t.shape[0] < TILE or t.shape[1] < TILE:
        t = cv2.copyMakeBorder(t, 0, TILE-t.shape[0], 0, TILE-t.shape[1],
                               cv2.BORDER_CONSTANT, value=(240, 240, 240))
    return t


def boxes_in_tile(boxes, scale, x, y, min_ratio=0.55):
    """把原图坐标的 GT 框投影到切片局部坐标，返回可训练的归一化框。"""
    out = []
    for b in boxes:
        x1, y1, x2, y2 = [v * scale for v in (b["x1"], b["y1"], b["x2"], b["y2"])]
        ix1, iy1, ix2, iy2 = max(x1, x), max(y1, y), min(x2, x+TILE), min(y2, y+TILE)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        area0 = (x2-x1)*(y2-y1)
        if area0 > 0 and (ix2-ix1)*(iy2-iy1) / area0 < min_ratio:
            continue
        cx, cy = (ix1+ix2)/2 - x, (iy1+iy2)/2 - y
        bw, bh = (ix2-ix1), (iy2-iy1)
        out.append((cx/TILE, cy/TILE, bw/TILE, bh/TILE))
    return out


def predict_tiled(model, img_path, conf=0.05, imgsz=TILE):
    """切片推理 → 映射回原图坐标 → 跨切片 NMS，返回 [{'box','score'}]。"""
    sm, s, sw, sh = scale_image(img_path)
    if sm is None:
        return []
    raw = []
    for x, y in tile_grid(sw, sh):
        t = tile_image(sm, x, y)
        res = model.predict(t, imgsz=imgsz, conf=conf, verbose=False)[0]
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            # 切片 → 缩放图 → 原图
            box = [(x1+x)/s, (y1+y)/s, (x2+x)/s, (y2+y)/s]
            raw.append({"box": box, "score": float(b.conf[0])})
    if not raw:
        return []
    rects = [[r["box"][0], r["box"][1], r["box"][2]-r["box"][0],
              r["box"][3]-r["box"][1]] for r in raw]
    scores = [r["score"] for r in raw]
    try:
        idx = cv2.dnn.NMSBoxes(rects, scores, conf, 0.5)
        keep = list(np.array(idx).flatten()) if len(idx) else []
    except Exception:
        keep = list(range(len(raw)))
    return [raw[i] for i in keep]
