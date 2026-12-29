# ReceiptTextDetection

面向 SROIE 收据文本行检测的课程项目，包含人工参与的数据闭环、YOLO 检测模型训练、OCR 领域适配及评估代码。

本仓库现已归档人工主线的 `M-human-v1`、`M-human-v2`、`M-human-v3` 训练输入、运行记录、权重和评估结果。可用以下文件校验已归档的复现材料：

```powershell
powershell -ExecutionPolicy Bypass -File reproduction\verify_hashes.ps1 `
  -Manifest reproduction\ARTIFACT_SHA256SUMS.txt
```

## v1–v3 历史结果与校验值

三个版本使用同一份锁定测试集（60 张，哈希见下表），每轮是累积数据集。`train_config_sha256`、`code_version` 和权重 SHA-256 来自模型训练记录；数据集清单的 SHA-256 是 `reproduce.json` 记录的 `dataset_manifest_sha256`。

| 模型 | 数据集 | 图像 / 文本框 | mAP@0.5 | P | R | 行准确率 | 字符准确率 | 数据集清单 SHA-256 | 配置 SHA-256 | 代码指纹 | 权重 SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| M-human-v1 | DS-human-v1 | 10 / 478 | 0.7718 | 0.5116 | 0.8892 | 0.8136 | 0.9660 | `7f23af4d9a068aa2ebadc2d46bf13827a2ec6d4f75ccc50a8015899c4ee2f81c` | `bd2e524b2e47c47f6ec342f6604c8228fdd0caf905bec2ea07ebb9809faaee2b` | `fdbb4ca79b089a82` | `0982c862ba6fef44d518b4a5ea9ddb53e82c8038699faf04fe932672cf4b0b0c` |
| M-human-v2 | DS-human-v2 | 20 / 908 | 0.8693 | 0.4771 | 0.9437 | 0.7704 | 0.9631 | `0c0369ed7befe86c459be7dd889e1b4aeb68d627080393c921094c271854c6a4` | `bd2e524b2e47c47f6ec342f6604c8228fdd0caf905bec2ea07ebb9809faaee2b` | `fdbb4ca79b089a82` | `535eb122eb32520504c7972891f40f60b520fbffa2aa6b2cb59fd77f385a3e71` |
| M-human-v3 | DS-human-v3 | 30 / 1237 | 0.8806 | 0.6544 | 0.9294 | 0.7156 | 0.9571 | `851fdc6ac6923543584926e6d4b179295f986c1525521305a0b1a17810f5f805` | `bd2e524b2e47c47f6ec342f6604c8228fdd0caf905bec2ea07ebb9809faaee2b` | `fdbb4ca79b089a82` | `0d03511dd61a3eed4409c179f7be180c24253323fb2d1afa99d0770d4426da96` |

锁定测试集 SHA-256：`b920918649b009766a2089f74f7b89b78494333cd3947925104ae95b62526644`。样本 ID、随机种子及划分记录见 [`data/splits.json`](data/splits.json)；原始逐图结果见 `results/eval_M-human-v1.json` 至 `results/eval_M-human-v3.json`。

## 仓库内的复现材料

- `data/versions/DS-human-v1` 至 `DS-human-v3`：逐轮 Label Studio 标注导出、版本清单、清单内的原图 SHA-256 及 PaddleOCR 格式数据。
- `data/yolo/DS-human-v1` 至 `DS-human-v3`：训练实际使用的切片图像、YOLO 标签、划分和数据配置；`data.yaml` 不含机器专属绝对路径。
- `models/runs/M-human-v1` 至 `M-human-v3`：`best.pt`、权重校验值、完整 Ultralytics 参数 (`args.yaml`)、训练配置和逐 epoch 结果。`args.yaml` 中原机器的绝对路径已规范为仓库相对路径，其余记录参数保留。
- `reproduction/sroie_subset`：上述 30 张训练样本原图及锁定测试集 60 张原图和对应原始标注，供代码读取。
- `data/standard/samples.json`：原始 987 个样本的标准索引；已将随仓库提供的 90 张样本路径改为 `reproduction/sroie_subset`。
- `reproduction/ARTIFACT_SHA256SUMS.txt`：上述归档文件的逐文件校验清单。

## 获取并核验完整 SROIE 原始数据

原始数据来源为 ModelScope 的 [OmniData/SROIE](https://www.modelscope.cn/datasets/OmniData/SROIE)。仓库不包含完整原始数据集；完整文件的 SHA-256 清单为 [`reproduction/SROIE_SOURCE_SHA256SUMS.txt`](reproduction/SROIE_SOURCE_SHA256SUMS.txt)，清单覆盖 626 张 training、361 张 test 图像及各自的文本标注。

按 [ModelScope 官方下载说明](https://modelscope.cn/docs/datasets/download) 获取数据：

```powershell
python -m pip install modelscope
modelscope download --dataset OmniData/SROIE --local_dir data/_download/SROIE
```

将下载内容整理为以下结构（文件内容须保持原样）：

```text
data/raw_public/
  imgs/training/
  imgs/test/
  annotations/training/
  annotations/test/
```

校验完整原始数据：

```powershell
powershell -ExecutionPolicy Bypass -File reproduction\verify_hashes.ps1 `
  -Manifest reproduction\SROIE_SOURCE_SHA256SUMS.txt `
  -BasePath data\raw_public
```

`data/splits.json` 固定随机种子 `20261225`、锁定测试集 60 张及其哈希。重新生成数据索引/划分后，应核对 `locked_test_hash` 与本 README 相同；训练和选样过程不得使用锁定测试集标签。

## 训练起点与运行

训练起点为官方 YOLO11n 权重。使用固定版本下载，并先核对 SHA-256：

```powershell
New-Item -ItemType Directory -Force models\pretrained | Out-Null
curl.exe -L --fail -o models\pretrained\yolo11n.pt `
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
(Get-FileHash models\pretrained\yolo11n.pt -Algorithm SHA256).Hash.ToLower()
```

预期 SHA-256：`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。该地址及哈希已与本机训练起点文件逐字节核对。

仓库记录的训练主配置为：YOLO11n、30 epochs、`imgsz=640`、`batch=8`、`lr0=0.01`、`optimizer=auto`、`patience=8`、`seed=20261225`、GPU `device=0`（训练代码在无 CUDA 时回退 CPU）。每个模型目录中的 `train_config.yaml` 和 `args.yaml` 保存训练配置及 Ultralytics 实际展开参数。

在仓库根目录安装 [`requirements.txt`](requirements.txt) 中的依赖后，可在保留历史 checkpoint 的情况下另起输出名重训，例如：

```powershell
python src\06_train.py DS-human-v1 M-human-v1-rerun
python src\06_train.py DS-human-v2 M-human-v2-rerun
python src\06_train.py DS-human-v3 M-human-v3-rerun
```

若要评估重新训练出的 OCR 行/字符指标，还需将对应的 `models/rec_adapter_M-human-vN.json` 复制为相应的 `rec_adapter_M-human-vN-rerun.json`，再运行：

```powershell
python src\07_evaluate.py M-human-v1-rerun
```

## 依赖与引用

完整依赖清单见 [`requirements.txt`](requirements.txt)。SROIE 原始数据由 ModelScope 页面标注为 MIT。YOLO11n 预训练权重来自 [Ultralytics 官方 release](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。
