# 48 步 Yap 训练与评测

先按[项目首页](../README.md)配置环境并运行 `python yap/stable.py download`。下文的命令都在仓库根目录、已激活的虚拟环境中执行。

## 模型结构

`training_graph.onnx` 定义单个识别分支的计算图。`load_native.py` 将图还原为 PyTorch 模块，并将七个线性层权重矩阵注册为可训练参数。`model.pt` 保存常规分支，`fade_components.pt` 保存渐入分支和三个辅助网络。完整模型由 `load_adaptive.py` 组装。

输入是范围 0–1 的 FP32 灰度图 `[N, 1, 32, 384]`。原始裁图缩放到 221×32，右侧补黑 163 像素。数据加载器将 384×32 的图片视为已补边输入，只保留左侧 221 列。请勿把尚未缩放的 384×32 原始截图直接作为补边样本。

渐入分支合并原图与上下平移一像素的结果。模型根据局部垂直梯度与常规分支加权融合，再结合文字存在性、清晰度、整行验证分数和各时间步的不确定度决定是否输出。拒识时所有时间步均返回空白类。

部署图输出 `[48, N, 2201]` 的 CTC 概率。沿最后一维取最大值索引，合并相邻重复索引，再移除空白索引 0，最后按 `index_2_word.json` 映射到字符。字典顺序必须与权重一致。

## 数据与划分

`scripts/extract_textmap.py` 默认读取 `cache/TextMapCHS.json`，缺失时下载。可用 `--textmap` 指定本地文件。脚本筛选字典覆盖的 1–8 字文本，在 NFKC 归一化、忽略大小写和空白、合并连续数字后按模板划分训练、验证和测试集。`corpus/character_frequencies.csv` 记录训练文本中的汉字频次。

`scripts/generate_dataset.py --stable` 为每条可渲染文本生成常规、弱、极弱三种样本，每五条文本添加一个无字背景。默认给含低频汉字的训练文本额外渲染两组三种样本，可通过 `--rare-threshold` 和 `--rare-extra-variants` 调整。稳定版使用 285×32 裁图，模拟渐变、噪声和模糊，再按部署尺寸缩放补边。`--bg-dir` 可提供已确认无字的背景图。用于独立评测时，请按场景分开背景来源，避免相邻帧跨集合。可查看 `data/preview_grid.png` 检查字体和布局。

也可自行准备 UTF-8、无表头、制表符分隔的清单。三列依次为相对清单的图片路径、完整文本和组别。无字图中间一列必须留空。

~~~text
images/001.png	柳德米拉	normal
images/002.png	米哈伊尔	weak
images/003.png	甜甜花	extreme
images/004.png		blank
~~~

训练程序拒绝训练集和验证集间重复的模板或同路径图片。它无法发现改名后的重复截图，测试集也需单独隔离。

## 分组件微调

每次训练只更新 `--stage` 指定的组件。可针对问题单独训练，或把上一阶段的输出目录传入下一阶段的 `--model`。

| 参数 | 作用 | 建议样本 |
|---|---|---|
| `clear` | 常规分支，CTC 损失 | 清晰文字、易混字和生僻字 |
| `low` | 渐入分支，CTC 损失 | 弱、极弱文字和少量常规样本 |
| `presence` | 判断是否有文字 | 文字和无字背景，两类都要有 |
| `screen` | 区分常规与渐入 | 常规和渐入样本，两类都要有 |
| `verifier` | 判断拒识前的整行预测是否正确 | 包含正确和错误预测的独立校准样本 |

例如在微调渐入分支后，用另行留出的校准数据训练验证器。

~~~bash
python yap/stable.py train --stage low --train data/train.tsv --val data/val.tsv --out output/low --epochs 3 --batch 16 --lr 0.00001
python yap/stable.py train --model output/low --stage verifier --train data/calibration.tsv --val data/calibration_val.tsv --out output/verified --epochs 2
python yap/stable.py export --model output/verified --out output/bettergi
python yap/stable.py evaluate --model output/bettergi --labels data/test.tsv
~~~

生成器只生成 `train.tsv`、`val.tsv` 和 `test.tsv`。上例中的两份校准清单需要单独准备。验证器的标签由冻结的识别分支实时生成，按解码结果与标注是否完全相同赋值。若调整了识别分支，需重新评估拒识效果。

默认优先使用 CUDA，可加 `--device cpu`。每轮按验证损失选择最低的一轮，输出目录包含完整训练权重、计算图、字典和 `selection.json`。后续微调重新初始化优化器。请使用空目录，并与起始模型对比后再决定是否部署。

## 导出和验收

导出使用 ONNX opset 13、动态批次，检查图结构并对比 PyTorch 和 ONNX Runtime CPU 输出。`evaluate` 按组报告样本数、非空输出数、非空错误数和整行完全匹配数。`coverage` 表示输出率，`precision` 表示非空结果中的整行正确率，空分母返回 `null`。`exact_rate` 包含全部样本。无字组的 `coverage` 即误报率。

用同一份独立测试清单比较发布模型和候选模型。还应回放真实渐入帧、无文字画面和易漏字的短句。仅提高拒识比例也可能提高输出正确率，因此需同时查看输出率和全部图片整行正确率。
