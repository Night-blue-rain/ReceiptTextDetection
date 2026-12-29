# -*- coding: utf-8 -*-
"""
全局配置与数据契约常量
--------------------------------------------------
所有路径、版本号、接口地址集中在此，保证「数据集版本 + 训练配置 + 代码版本」
三元组可被脚本与答辩现场同时引用。
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- 数据目录 ----------------
DATA = os.path.join(ROOT, "data")
RAW_PUBLIC = os.path.join(DATA, "raw_public")          # 网上下载的公开数据（SROIE）
DOWNLOAD = os.path.join(DATA, "_download")             # 原始下载归档
VERSIONS = os.path.join(DATA, "versions")              # 人工实验数据集版本快照
LOCKED_TEST = os.path.join(DATA, "locked_test")        # 锁定测试集（只评估，不训练/调参）
YOLO_DATA = os.path.join(DATA, "yolo")                 # 各版本 YOLO 训练格式
FEEDBACK = os.path.join(DATA, "feedback")              # 线上反馈 / 回流队列 / 预测快照
LEDGER = os.path.join(DATA, "ledger")                  # 版本台账、部署台账、回流台账

MODELS = os.path.join(ROOT, "models")
PRETRAINED = os.path.join(MODELS, "pretrained")
RUNS = os.path.join(MODELS, "runs")                    # 人工实验各轮训练产物
ONNX_DIR = os.path.join(MODELS, "onnx")               # 轻量化产物

RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")

WEB = os.path.join(ROOT, "web")
CODE_VERSION_FILE = os.path.join(LEDGER, "code_version.txt")

for _d in [VERSIONS, LOCKED_TEST, YOLO_DATA, FEEDBACK, LEDGER, RUNS, ONNX_DIR,
           RESULTS, FIGURES, os.path.join(FEEDBACK, "snapshots"),
           os.path.join(FEEDBACK, "queue")]:
    os.makedirs(_d, exist_ok=True)

# ---------------- 外部服务 ----------------
LABEL_STUDIO_URL = os.environ.get("LABEL_STUDIO_URL", "http://localhost:8080")
LABEL_STUDIO_TOKEN = os.environ.get("LABEL_STUDIO_TOKEN", "")
ML_BACKEND_URL = os.environ.get("ML_BACKEND_URL", "http://localhost:9090")
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000

# ---------------- 数据契约 ----------------
DATASET_VERSION_PREFIX = "DS-human-v"
MODEL_VERSION_PREFIX = "M-human-v"
DEPLOY_VERSION_PREFIX = "DEP-human-v"
TRAIN_CONFIG_NAME = "train_config.yaml"
MANIFEST_NAME = "manifest.json"
LEDGER_NAME = "evolution_human_ledger.json"
CODE_VERSION_NAME = "code_version.txt"

# 标注类别：单类「文本行」，YOLO 与 Label Studio 两侧保持同名
CLASS_NAME = "text_line"
CLASS_ID = 0

# ---------------- 实验预算 ----------------
COLD_START_N = 24          # 冷启动 ≤30 张（主题要求）
LOCKED_TEST_N = 60         # 锁定测试集张数
ROUND_BUDGET = 10          # 每轮补样预算（选样 vs 随机补样同预算）
ROUNDS = 3                 # 进化轮数（R1/R2/R3）
HUMAN_ROUNDS = 3           # R1 冷启动 + R2-R3 两轮补样
HUMAN_COLD_START_N = 10    # 人工冷启动使用冷启动清单前 10 张
HUMAN_ROUND_BUDGET = 10    # 人工实验每轮新增样本数
HUMAN_DATASET_PREFIX = "DS-human-v"
HUMAN_MODEL_PREFIX = "M-human-v"
HUMAN_CONTROL_DATASET_PREFIX = "DS-human-random-v"
HUMAN_CONTROL_MODEL_PREFIX = "M-human-random-v"
RANDOM_SEED = 20261225

# 成像条件/错误类型分桶（用于反馈选样与归因分析）
ERROR_TYPES = ["模糊/低对比", "倾斜/透视", "密集小字", "长文本行", "光照不均"]

# ---------------- 训练配置（会计算 hash 写入三元组） ----------------
TRAIN_CFG = {
    "base_model": "yolo11n.pt",
    "epochs": 30,
    "imgsz": 640,
    "batch": 8,
    "lr0": 0.01,
    "optimizer": "auto",
    "patience": 8,
    "seed": RANDOM_SEED,
    "device": 0,           # GPU；若无 GPU 自动回退 CPU
    "project": "models/runs",
}

# 模型上线的指标准入阈值（第 1 项要求：指标准入校验 + 流量切换 + 回滚）
ADMISSION = {
    "min_map50": 0.0,              # 由首轮基线动态写入，要求「不低于上一线上版本」
    "max_latency_ms": 400.0,       # 单张推理时延上限（CPU/GPU 实测为准）
    "require_improvement": 0.0,    # 相对上一版本 mAP@0.5 的最低增量
}
