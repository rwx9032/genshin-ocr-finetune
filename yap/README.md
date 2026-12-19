# Yap 微调准备

本分支针对 Yap 的灰度文本识别器，保留上游 `index_2_word.json` 中的类别顺序及 CTC 空白类别。模型输入为 `[N, 1, 32, 384]`、范围 `[0, 1]`，输出为 `[24, N, 2218]`。现阶段没有训练结果。

## 环境与上游文件

在工作目录准备隔离 Python 环境，并安装对应 CUDA 的 PyTorch 和 torchvision。RTX 3060 可使用官方 CUDA 12.8 wheel。再安装 `requirements-yap.txt`。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r yap/requirements-yap.txt
git clone https://github.com/Alex-Beng/Yap.git third_party/Yap
git -C third_party/Yap checkout c15882ab8f670a5def84bf89137590d0b4dabdef
```

上游模型和字典位于 `third_party/Yap/models/`。上游代码及模型分别遵循其项目许可，游戏字体、图像、下载的模型和训练输出不提交到本仓库。

## 训练数据

准备经检测框裁好的单行文字图片，标签文件每行 `图片相对路径<TAB>原文`，训练集和验证集使用不同文本，并将图片路径相对于 `data/`。图片应对应 Yap 实际输入，包含渐入、不同背景及空白区域。推荐使用真实游戏截图及正确标注，并额外保留未用于选模的独立测试集。

训练脚本将图片转成灰度，按高度 32 缩放并在右侧补黑至 384。它只使用长度不超过 8 个字符且所有字符都在上游字典中的样本，并打印跳过数量。上游字典中没有的汉字无法识别，若需扩充字典，还需同步修改模型输出层及 BetterGI 的字典和消费者。

## 校验与训练

```powershell
$py = '.venv/Scripts/python'
$model = 'third_party/Yap/models/model_training.onnx'
$dict = 'third_party/Yap/models/index_2_word.json'
& $py yap/finetune.py verify --model $model --dictionary $dict
& $py yap/finetune.py train --model $model --dictionary $dict --image-dir data --train-labels data/train_list.txt --val-labels data/val_list.txt --output output/yap --epochs 3 --batch-size 16
& $py yap/finetune.py export --model $model --dictionary $dict --checkpoint output/yap/best.pt --output output/yap/model_training.onnx
```

训练入口要求 CUDA。`verify` 对照原始 ONNX 和可训练计算图，导出时对比 PyTorch 和 ONNX Runtime 的批次 1、4、5 输出。原模型计算图通过 `onnx2torch` 恢复，7 个线性矩阵显式设为可训练参数。字符字典不改变，检查点不包含优化器状态。

这个流程尚未在 BetterGI 实际界面、真实截图或训练后模型上验证。导出 ONNX 保持固定高度与宽度，批次动态。要部署前请确认本机 BetterGI 的 Yap 模型位置及其字典版本，保留原文件备份。
