# LDCNet 视网膜血管分割

[English](README.md) · [实验复现说明](REPRODUCIBILITY.md) · [逐次训练结果](FullSeedRuns/individual_percent.csv)

LDCNet 使用冻结的 FastSAM-s 编码器提取全局特征，局部分支通过卷积保留血管细节，在第四阶段使用 Mamba2D 建模长距离依赖。两条分支在四个分辨率上融合。训练时，原图与旋转视图共享网络参数，预测结果经逆旋转对齐后计算一致性损失。推理时，一幅图像只需一次前向计算。

![LDCNet 网络结构](docs/architecture.png)

完整模型包含 12,791,550 个参数，其中 1,001,067 个参与训练，占 7.83%。多个数据集可共用一份 23.83 MB 的 FastSAM-s 权重，各自保存约 4.24 MB 的任务权重。

## 直接复算论文结果

在仓库根目录执行以下命令。此步骤读取逐图记录，无需原始数据、GPU 或 PyTorch。

```bash
python -m pip install numpy==1.24.4
python verify_release.py
```

程序核对文件摘要，复算 12 次独立训练的指标及 16 组配对区间，并检查旋转、迁移、推理开销和消融实验的记录。三个汇总文件写入 `outputs/reproduced/`，原始记录保留在 `FullSeedRuns/records/`。

| 数据集 | 训练 / 验证图像 | 推理边长 | mIoU (%) | F1 (%) | ROC AUC (%) |
|:--|--:|--:|--:|--:|--:|
| CHASE_DB1 | 14 / 14 | 1024 | 83.08 ± 0.09 | 81.42 ± 0.13 | 98.998 ± 0.049 |
| DRIVE | 20 / 20 | 608 | 83.95 ± 0.03 | 83.11 ± 0.04 | 98.835 ± 0.005 |
| STARE | 10 / 10 | 704 | 86.08 ± 0.13 | 85.40 ± 0.16 | 99.294 ± 0.012 |
| HRF | 24 / 21 | 1344 | 83.18 ± 0.10 | 81.92 ± 0.11 | 98.857 ± 0.035 |

表中为固定划分下随机种子 17、29 和 43 的均值与样本标准差。每次训练在验证集上按逐图 F1 均值选择模型，随后在同一组图像上裁去填充区域并计算指标。完整结果见[汇总表](FullSeedRuns/mean_sample_sd.csv)。

## 安装

建议使用 Linux。以下示例安装 CPU 版环境。

```bash
conda create -n ldcnet python=3.8 -y
conda activate ldcnet
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python main.py --help
```

使用 CUDA 12.1 时，将安装命令中的 `whl/cpu` 改为 `whl/cu121`。原 GPU 训练采用 `mamba-ssm==2.2.2` 的选择性扫描算子。未安装该扩展时可使用 PyTorch 实现。原始实验环境见 [environment.txt](environment.txt)。

## 权重和数据

从 [FastSAM 项目](https://github.com/CASIA-IVA-Lab/FastSAM) 获取原版 FastSAM-s，存放至 `models/FastSAM/weights/FastSAM-s.pt`。程序加载前会验证[配置文件](config/study.json)中的 SHA-256。单图推理仅需图像及模型权重。

- 论文主表对应的 12 份任务权重位于 `FullSeedRuns/records/数据集/种子/best.pt`。主程序按数据集与种子自动加载。
- 原单次实验对应的 4 份任务权重位于 `model_ckpt/LDCNet_result/`，用于补充实验。
- 完整训练和验证需要按[数据清单](images.csv)准备图像和标注。四个数据集的下载入口见[英文说明](README.md#weights-and-data)。实验沿用 [FSG-Net](https://github.com/ZombaSY/FSG-Net-pytorch) 准备的数据，HRF 图像尺寸为 1344 × 896。

以 DRIVE 为例，训练图像与标注分别放在 `dataset/DRIVE/train/input/` 和 `dataset/DRIVE/train/label/`，验证集对应 `dataset/DRIVE/val/input/` 和 `dataset/DRIVE/val/label/`。若外部目录已包含 `dataset/` 和 `models/`，可以设置环境变量 `LDC_ROOT` 指向该目录，或在命令中指定 `--root`。

## 推理和评估

```bash
python main.py check --dataset DRIVE
python main.py predict --dataset DRIVE --seed 17 \
  --image dataset/DRIVE/val/input/01.tif --out outputs/example
python main.py evaluate --dataset DRIVE --seed 17 --out outputs/DRIVE-17
```

`check` 校验数据和编码器，去掉 `--dataset DRIVE` 可检查全部 133 对图像和标注。单图推理可直接执行 `predict`，将输入路径替换为自己的眼底图像。程序将图像居中填充到指定边长，再归一化。若图像大于该尺寸，需先准备相应分辨率的图像。

`predict` 输出与输入同尺寸的 `mask.png` 和 `probability.npy`。白色代表预测概率大于 0.5 的血管像素。`evaluate` 输出百分制指标 `metrics_percent.json` 和逐图记录 `per_image.json`。每次运行请指定新的或空的输出目录。可使用 `--weights` 指定自行训练的任务权重。

评价在原始图像矩形区域内进行。先汇总混淆计数，再计算血管和背景两类 IoU 的平均值。ROC AUC 根据逐像素连续概率和对应标注逐图计算，最后取平均值。不同设备和扫描算子的浮点差异可能影响阈值附近的少量像素。

## 训练与断点恢复

```bash
python main.py train --dataset DRIVE --seed 17 --smoke
python main.py train --dataset DRIVE --seed 17 --device cuda:0
python FullSeedRuns/status.py
```

第一条命令在临时目录内完成一个批次的双视图前向和反向传播。第二条命令启动完整训练。默认使用 CPU，训练、推理与评估均可加 `--device cuda:0`。

主实验采用 288 × 288 随机裁剪，批量为 4，使用 AdamW，最大学习率为 0.001，权重衰减为 0.05。预热 20 轮后使用余弦调度。两个视图的 Dice–BCE 监督损失取均值，旋转一致性损失系数固定为 0.5。基于 Dice 的自适应加权在迁移对照实验中单独比较。

新训练的文件保存在 `FullSeedRuns/runs/数据集/种子/`。重新执行原命令即可从最近一个完整轮次恢复。仅加载自己信任的续训文件。评估时使用 `best.pt`。多卡训练可执行 `bash FullSeedRuns/start_gpu.sh`，调度器会选择空闲显存至少为 16 GiB 的设备。三个种子均训练完成后，执行 `python FullSeedRuns/summarize.py` 汇总新结果。

完整代码索引、引用信息和第三方项目说明见[英文主页](README.md#repository-guide)。使用数据集、代码和预训练权重时请遵守各自的使用条款。
