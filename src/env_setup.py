# -*- coding: utf-8 -*-
"""
环境引导模块（所有脚本的第一个 import）
--------------------------------------------------
本机 Python 3.13 环境中同时安装了 PyTorch(cu130)、PaddlePaddle-GPU、PaddleOCR，
Windows 下需要把各家的 CUDA/cuDNN DLL 目录加入 DLL 搜索路径，否则
`import torch` / `import paddle` 会报 WinError 127（找不到指定的程序）。
本模块统一处理该问题，保证答辩现场一条命令即可跑通，不必手动配环境变量。
"""
import os
import sys

_SITE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".pydeps"
)
# 若没有随工程附带的 .pydeps，则回退到当前解释器的 site-packages
if not os.path.isdir(_SITE):
    import sysconfig
    _SITE = sysconfig.get_paths().get("purelib") or (
        os.path.dirname(os.__file__) + "/Lib/site-packages"
    )

_DLL_SUBDIRS = [
    "nvidia/cudnn/bin",
    "nvidia/cublas/bin",
    "nvidia/cuda_runtime/bin",
    "nvidia/cufft/bin",
    "nvidia/curand/bin",
    "nvidia/cusolver/bin",
    "nvidia/cusparse/bin",
    "nvidia/nvjitlink/bin",
    "nvidia/cuda_nvrtc/bin",
    "torch/lib",
    "paddle/libs",
]


_DLL_COOKIES = []


def setup_dll_path():
    """把 CUDA / cuDNN / torch / paddle 的 DLL 目录加入搜索路径，返回已加入的目录列表。
    注意：add_dll_directory 返回的 cookie 必须保持引用，否则会被 GC 回收导致路径失效。"""
    added = []
    for sub in _DLL_SUBDIRS:
        p = os.path.join(_SITE, *sub.split("/"))
        if not os.path.isdir(p):
            continue
        try:
            _DLL_COOKIES.append(os.add_dll_directory(p))
        except Exception:
            pass
        added.append(p)
    if added:
        os.environ["PATH"] = ";".join(added) + ";" + os.environ.get("PATH", "")
    return added


# import 本模块即生效
_DLL_DIRS = setup_dll_path()

# PyTorch 的 CUDA 运行时 DLL 会补齐 PaddlePaddle-GPU 需要的依赖链，
# 因此先预加载 torch（失败则忽略，纯 CPU 环境仍可用）。
try:
    import torch as _torch  # noqa: F401
except Exception:
    pass

# 让 `python src/xxx.py` 直接运行时也能 import 同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    print("已加入 DLL 搜索路径：")
    for d in _DLL_DIRS:
        print("  ", d)
    import torch

    print("torch", torch.__version__, "cuda =", torch.cuda.is_available())
