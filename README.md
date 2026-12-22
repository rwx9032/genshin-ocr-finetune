# 原神短文本 OCR · Yap 48 步稳定版

面向《原神》简体中文界面的单行识别模型，适合 BetterGI 中的拾取物品名、交互提示等 1–8 字短文本。输入是已定位的文字裁图。模型结合常规和渐入两个识别分支，在没有文字或整行结果不可靠时返回空字符串。应用可在下一帧重试。

[下载稳定版模型](https://huggingface.co/rwx9032/Genshin-Yap-48-step/tree/21483f564476bb904906f0377bff7516f2103b7e) · [训练与评测说明](yap/README.md) · [上游 Yap](https://github.com/Alex-Beng/Yap)

## 在 BetterGI 中使用

1. 退出 [BetterGI](https://github.com/babalae/better-genshin-impact)，备份 `Assets/Model/Yap/` 下原有的模型和字典。
2. 下载 [model_training.onnx](https://huggingface.co/rwx9032/Genshin-Yap-48-step/resolve/21483f564476bb904906f0377bff7516f2103b7e/model_training.onnx) 和 [index_2_word.json](https://huggingface.co/rwx9032/Genshin-Yap-48-step/resolve/21483f564476bb904906f0377bff7516f2103b7e/index_2_word.json)，按原文件名放入该目录。保留 BetterGI 自带的物品清单 `all_list.json`。
3. 重启 BetterGI，选择 Yap 引擎。CPU 推理无需安装 Python。

## 识别效果

下表来自稳定版 ONNX 在 ONNX Runtime CPU 上的合成单帧测试。常规组使用 2,000 条文本，弱和极弱两组共用另外 2,000 条文本，分别按 12%–24% 和 6.5%–12% 的基础不透明度渲染。测试文本按归一化模板与训练、校准数据隔离。

| 场景 | 图片数 | 非空输出 | 其中错误 | 输出率 | 输出正确率 | 全部图片整行正确率 |
|---|---:|---:|---:|---:|---:|---:|
| 常规 | 2,000 | 1,974 | 6 | 98.70% | 99.70% | 98.40% |
| 弱对比度 | 2,000 | 1,099 | 3 | 54.95% | 99.73% | 54.80% |
| 极弱对比度 | 2,000 | 484 | 7 | 24.20% | 98.55% | 23.85% |
| 无字背景 | 200 | 0 | 0 | 0% | — | 100% |

输出正确率只统计非空结果，要求整行及标点完全匹配。全部图片整行正确率还计入漏识别，无字背景的正确结果为空。例如极弱组有 477 张识别正确、7 张误识别、1,516 张未输出。实机表现随字体、背景和渐入阶段变化，复杂背景仍可能误报。[查看评测记录](https://huggingface.co/rwx9032/Genshin-Yap-48-step/blob/21483f564476bb904906f0377bff7516f2103b7e/metrics.json)

## 从稳定版继续训练

在仓库根目录使用 Python 3.12 虚拟环境。以下 PowerShell 示例使用支持 CUDA 12.8 的 PyTorch。仅做 CPU 验证时可将 `cu128` 换成 `cpu`。

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r yap/requirements-yap.txt
& $py yap/stable.py download
& $py yap/stable.py verify
~~~

下载命令根据 [stable.json](yap/stable.json) 固定 Hugging Face 版本并核对五个文件的 SHA-256。权重保存在 `pretrained/stable/`。验证命令比较完整 PyTorch 模型与发布版 ONNX 在批量大小 1、4、5 时的输出。

准备有权使用的中文字体并放到 `assets/fonts/zh-cn.ttf`。以下示例从 TextMap 生成分组数据，微调渐入分支，导出后在同一份测试集上比较两个模型。

~~~powershell
& $py scripts/extract_textmap.py --dictionary pretrained/stable/index_2_word.json
& $py scripts/generate_dataset.py --stable --font assets/fonts/zh-cn.ttf
& $py yap/stable.py train --stage low --train data/train.tsv --val data/val.tsv --out output/low --epochs 3 --batch 16 --lr 0.00001
& $py yap/stable.py export --model output/low --out output/bettergi
& $py yap/stable.py evaluate --labels data/test.tsv
& $py yap/stable.py evaluate --model output/bettergi --labels data/test.tsv
~~~

`output/bettergi/` 中的两个文件可用于部署。公开脚本支持从稳定权重继续微调，重新生成的数据随 TextMap 版本、字体和背景变化，无法逐张还原发布评测集。请在替换模型前用自己的实机裁图复测。

原始单分支模型的训练入口 `yap/finetune.py` 和 Colab 笔记本保留供旧流程使用。48 步自适应模型的训练、验证和导出统一使用 `yap/stable.py`。
