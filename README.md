# 原神 Yap OCR 微调

基于 [Yap](https://github.com/Alex-Beng/Yap) 原始 ONNX 识别模型微调短文本，适用于 BetterGI 的 Yap 文字识别引擎。训练采用 PyTorch、CTC 和原模型字符字典，主要覆盖拾取/交互提示、文字渐入、发光及低对比度背景。

## 模型与字典

Yap 输入为 FP32 灰度图 `[N, 1, 32, 384]`，像素范围 `[0, 1]`，输出为 `[24, N, C]`；第 0 类为 CTC 空白。类别数 `C` 与字典长度一致。

- 本机 BetterGI 已安装的模型和配套字典位于 `C:\Program Files\BetterGI\Assets\Model\Yap\`，这对文件实测为 2,201 类。
- 上游 Yap 提交 `c15882ab8f670a5def84bf89137590d0b4dabdef` 的模型和配套字典为 2,218 类。Colab 默认使用这一对文件，也可以指定上传的 BetterGI 原版模型与字典。

两种原版模型均完成了 CPU 前向兼容性验证。训练和导出应始终使用同一对模型与字典。实际游戏截图上的准确率须通过真实样本评测。

## 快速开始

[在 Colab 打开 Yap 专用笔记本](https://colab.research.google.com/github/rwx9032/genshin-ocr-finetune/blob/Yap/colab_finetune_validation.ipynb)

笔记本包含 GPU 检查、下载 Yap 原版模型、生成数据、基线评测、训练、导出和测试，每一环节可单独运行。

本地 Windows 可在项目目录建立隔离环境，以 RTX 3060 为例使用 PyTorch CUDA 12.8：

~~~powershell
python -m venv .venv
$py = '.venv/Scripts/python'
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r yap/requirements-yap.txt
~~~

使用当前 BetterGI 的原版文件：

~~~powershell
$model = 'C:/Program Files/BetterGI/Assets/Model/Yap/model_training.onnx'
$dict = 'C:/Program Files/BetterGI/Assets/Model/Yap/index_2_word.json'
& $py yap/finetune.py verify --model $model --dictionary $dict
~~~

也可以克隆上游模型到项目的 `third_party/Yap`，并把上述两个变量改为其 `models/` 内的对应文件。

## 数据准备

从简体中文 TextMap 中筛选完整的 1–8 字短文本，保留当前 Yap 字典支持的文本。规范化空白、大小写及连续数字后，同一模板按 90% / 5% / 5% 比例划分到训练、验证或测试集。

~~~powershell
& $py scripts/extract_textmap.py --dictionary $dict
& $py scripts/generate_dataset.py --train-variants 2 --eval-variants 2
~~~

可以用 `--textmap` 指定已有的 TextMap JSON；默认下载到 `cache/TextMapCHS.json`。生成器支持 `--font`、`--bg-dir`、`--pill-overlay` 和 `--workers`。默认对出现在不超过 5 条训练短文本中的汉字额外生成 2 张样本，可用 `--rare-threshold` 和 `--rare-extra-variants` 调整。优先使用本地 `assets/fonts/zh-cn.ttf`，其次是系统 CJK 字体。字体缺失的文本会被报告并跳过。 `data/preview_grid.png` 可用于查看合成样式。

`corpus/summary.json` 记录类别数、分组数量和字典缺失字符，`corpus/character_frequencies.csv` 统计训练文本中汉字的出现频次；`data/{train,val,test}_list.txt` 和相应的 `_meta.jsonl` 保存图像标签与样式。

## 训练及验证

~~~powershell
& $py scripts/eval_bettergi_onnx.py --model $model --dictionary $dict --image-dir data --labels data/val_list.txt --metadata data/val_meta.jsonl --output results/baseline_val.json
& $py yap/finetune.py train --model $model --dictionary $dict --image-dir data --train-labels data/train_list.txt --val-labels data/val_list.txt --output output/yap --epochs 3 --batch-size 16 --lr 0.00001
& $py scripts/export_bettergi_onnx.py --model $model --dictionary $dict --checkpoint output/yap/best.pt --output output/yap/model_training.onnx
& $py scripts/eval_bettergi_onnx.py --model $model --dictionary $dict --image-dir data --labels data/test_list.txt --metadata data/test_meta.jsonl --output results/baseline_test.json
& $py scripts/eval_bettergi_onnx.py --model output/yap/model_training.onnx --dictionary $dict --image-dir data --labels data/test_list.txt --metadata data/test_meta.jsonl --output results/finetuned_test.json
~~~

训练每轮校验，按验证集严格整行准确率保存最佳模型，原模型也参与验证比较。测试报告包含整行准确率、CER、删除错误行数、四字识别为三个字的数量，以及渐入等样式的独立统计。

输出的 ONNX 固定高 32、宽 384，支持动态批次，导出时验证 batch 1、4、5 的 CPU 前向结果。若选定新模型，备份 BetterGI 的 `Assets/Model/Yap/` 中原文件后，将新 `model_training.onnx` 与这次训练使用的原始 `index_2_word.json` 配套替换。

详见 [技术说明](yap/README.md)。
