# SO-101 语音选物与双视角抓取

在桌上的红盒和白瓶之间，说一句「拿不是瓶子的那个」，执行臂该伸向哪里，又该在什么时候闭爪？这个项目把两个问题分开处理。Qwen 根据语音和桌面画面选出目标，经过微调的 SmolVLA 根据目标框、双机位画面与六轴状态给出接近动作。夹持和抬升阶段用腕部相机观察爪内滑动，用固定相机检查盒底是否完全离桌。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="media/grasp-preview.jpg">
  <img src="media/grasp-demo.gif" alt="实机双视角：左边看红盒离开桌面再放回，右边看盒子在两根夹指之间的位置。">
</picture>

**[下载完整实机录像（MP4，29 秒）](media/grasp-and-place.mp4?raw=true)** · [实机复盘](docs/field-notes.md) · [训练与评估](docs/training.md)

录像从目标框已确定时开始。红盒重新摆位后，策略给出一段 50 步动作；第一步就有闭爪倾向，当时两指还没跨过盒子。本轮取第 5 步的肩、肘、腕俯仰目标接近纸盒，随后根据两路画面分段调整。最后能看到整个盒底离桌，再放回、开爪、撤离。

## 三个工程问题

| 问题 | 实现与结果 |
| --- | --- |
| 如何让同一场景里的不同目标产生不同动作？ | 两台 RGB 相机提供当前观察，首帧带框图作为固定参考。把框的中心和宽高接在六维关节状态后。保持图像和示范动作相同，只替换目标框，测量预测变化。[输入实现](src/so101_grasp/conditioning.py) |
| 怎么判断策略真的用到了框？ | 583 条轨迹按整条划分为 447 条训练、64 条验证、72 条测试。留出测试里，正确框的动作预测误差低于替换框的轨迹为方块 **27/34**、工具 **4/8**；工具上的效果明显弱于方块。[评估口径与数据来源](docs/training.md) |
| 怎么排除「看起来抓住了」？ | 纸盒有一角贴桌时也有夹持负载，桌上的白纸还会被盒子带动。用固定桌面作参照，跟踪盒角和盒面印字。本轮悬空段有 **83 对连续画面，5.313 秒**；放回张爪后纸盒稳定 **5.25 秒**。归位后连续三次读回六轴力矩均关闭。[逐帧记录](evidence/bench-run.json) |

## 本地复核

在仓库根目录使用 Python 3.10 或更新版本。以下命令读取仓库内的实测记录，普通笔记本即可运行。

```bash
python -m pip install -e .
python -m so101_grasp verify evidence/bench-run.json
python -m so101_grasp approach evidence/policy-step.json
```

`verify` 从逐帧时间戳、视觉漂移和舵机回读重算保持时长、放置稳定性、归位与断矩状态。`approach` 从保存的模型输出重建三个俯仰轴的编码器目标，并与实机执行的五个路点逐一比较。

## 实现入口

- [语音或文字选物](examples/ground_target.py) — 读取一张桌面照片和一段 WAV，调用百炼转写与定位，输出原图像素坐标。需要自己的百炼密钥；指定的音频和照片会发送至百炼北京服务。
- [目标条件微调](training/README.md) — 数据格式、冻结视觉特征缓存、同场景换框损失与验证集选权重。运行训练需要自行准备数据和起始权重。
- [检查点推理](examples/predict_chunk.py) — 用本地权重、两路 RGB 画面、带目标信息的首帧和当前关节状态生成 50 × 6 的动作序列，输出 JSON。
- [夹爪接触判定](src/so101_grasp/contact.py) — 根据目标位置、实际位置及连续负载记录判定试提时机。[实机调试过程](docs/field-notes.md)

策略基于 Hugging Face 的 LeRobot 与 SmolVLA；语音识别使用 Qwen3-ASR，目标定位使用 Qwen3-VL。项目实现集中在目标条件输入、数据与评估、策略动作接入和实机验证。[LeRobot](https://github.com/huggingface/lerobot) · [SmolVLA 模型卡](https://huggingface.co/lerobot/smolvla_base)
