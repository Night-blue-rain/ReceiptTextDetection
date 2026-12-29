# -*- coding: utf-8 -*-
"""通用工具：文件哈希、JSON 读写、时间、图像解码、版本台账追加。"""
import hashlib
import json
import os
import time
import datetime

import config as C


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path, block=1 << 20):
    """文件级哈希，用于数据集快照清单与三元组复现核验。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_obj(obj):
    """对象级哈希（稳定序列化），用于训练配置 / 代码版本指纹。"""
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def code_fingerprint():
    """代码版本：对 src/ 与 web/ 下所有源码做聚合哈希，写入 ledger/code_version.txt。"""
    h = hashlib.sha256()
    for folder in [os.path.join(C.ROOT, "src"), os.path.join(C.WEB)]:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            p = os.path.join(folder, name)
            if os.path.isfile(p) and name.endswith((".py", ".html", ".js", ".css")):
                h.update(name.encode())
                h.update(sha256_file(p).encode())
    fp = h.hexdigest()[:16]
    with open(C.CODE_VERSION_FILE, "w", encoding="utf-8") as f:
        f.write(fp + "\n")
    return fp


def read_code_version():
    if os.path.exists(C.CODE_VERSION_FILE):
        return open(C.CODE_VERSION_FILE, encoding="utf-8").read().strip()
    return code_fingerprint()


def dump_json(obj, path, indent=2):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent, default=str)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def append_ledger(filename, record):
    """追加一条台账记录（JSON Lines），保证每次系统行为可审计。"""
    path = os.path.join(C.LEDGER, filename)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return path


def read_ledger(filename):
    path = os.path.join(C.LEDGER, filename)
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


class Timer:
    """用于测量单张推理时延的上下文管理器。"""

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.ms = (time.perf_counter() - self.t) * 1000.0
