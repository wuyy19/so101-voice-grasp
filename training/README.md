# 训练入口

这里保留实机策略用过的特征缓存、动作专家微调和换框评估。程序从本地的六关节 SmolVLA 检查点开始。实验使用 Python 3.12、LeRobot 0.6.1、PyTorch 2.10.0（CUDA 12.8）和 Transformers 5.5.4。先安装与 GPU 驱动匹配、支持 BF16 的 PyTorch，再在仓库根目录安装视觉组件与 LeRobot。

```bash
python -m pip install -e ".[vision]"
python -m pip install "lerobot[smolvla]==0.6.1" "transformers==5.5.4"
```

## 一条轨迹的格式

在工作目录的 `data/` 下放置同名的 `.npz` 与 `.json`。本机、工具、多形状数据分别使用 `local/`、`tools/`、`bowl/` 子目录，方块数据使用 `train/`、`val/`、`test/`。每个来源内的轨迹名应唯一。

| NPZ 字段 | 格式 |
| --- | --- |
| `front`、`wrist` | 同步的 RGB 帧，`uint8[T,144,192,3]`，时间顺序与动作对齐 |
| `ref` | 带目标框的首帧 RGB 图，`uint8[144,192,3]` |
| `front0` | 同一张干净首帧；构造正确框与替换框的配对时使用 |
| `state`、`action` | `float32[T,6]`。依次为底座、肩、肘、腕俯仰、腕旋转和夹爪。保留各来源原单位，按来源的训练轨迹计算归一化参数 |

JSON 包含 `split`（train、val 或 test）、`target`、`bbox_xyxy`。框对应原始 **640 × 480** 环境画面，四个像素端点均包含。若一张图中有其他已定位物体，可用 `distractor_boxes` 提供「物体标识 → 像素框」字典。不同轨迹的切分和各公开数据的 revision 见[训练记录](../docs/training.md)。有经复核的持续抓持段时，可另给工作目录下的 `local_hold_intervals.json`，以帧号标记训练轨迹的起止位置。

## 启动一次训练

下面的路径是占位符。`models/arm-base` 指向适配该六轴机构的 LeRobot 策略目录，包含权重、配置及 pre/postprocessor；`models/vlm` 指向本地 SmolVLM2 骨干和 tokenizer。实机实验的起始策略和自录原始数据不随仓库分发。

```bash
python training/train.py joint --workdir work --base models/arm-base --backbone models/vlm --domains cube local tools bowl --run multiobject --steps 1800 --every 180 --batch 12
python training/train.py train --workdir work --base models/arm-base --backbone models/vlm --domains cube local tools bowl --warm work/multiobject/best_trainable.pt --compare-run multiobject --run target_refined --rank --orient-tool-cue --steps 700 --every 100 --batch 12 --lr 0.00003
```

第一条命令建立冻结视觉特征缓存并联合训练。第二条使用已验证的同帧替换框，加入配对损失，再与第一轮验证结果比较。原实验在四来源联合训练前还做过一次 800 步的本机与方块预训练。[各阶段持出结果](../docs/training-results.json)

同一工作目录的缓存应配套同一份输入、标注与冻结视觉编码器。更换这些内容时应使用新的工作目录。每个运行单独保存验证历史和选中的参数，测试集只用于选权重之后的评估。

## 单独检查评估器

```bash
python -m unittest discover -s training -p "test_*.py" -v
```

这组测试在 CPU 上运行，覆盖同帧换框、像素坐标约定、不同长度轨迹的等权汇总，以及无替换框时的指标处理。
