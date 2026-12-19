# BetterGI 原神 `PP-OCRv6_small_rec` 微调与验证套件

基于解包文本仓库 [`Dimbreath/AnimeGameData`](https://gitlab.com/Dimbreath/AnimeGameData)（`TextMapCHS.json` + `ExcelBinOutput/*.json`）构造贴近 BetterGI 真实输入分布的单行合成数据集，用于微调 BetterGI 0.68 默认内置的 **`PP-OCRv6_small_rec`** 识别模型，并在 Google Colab（如 Gemini Pro 附带的 200 Compute Units）上闭环验证精度提升后导出兼容 BetterGI 的 `slim.onnx`。

---

## 目录结构

```text
genshin-ocr-finetune/
├── scripts/
│   ├── extract_textmap.py       # 拉取解包 TextMap/ExcelBinOutput，按 ppocrv6_dict 过滤，零泄漏切分
│   ├── generate_dataset.py      # 合成原神 UI 图片（含实测像素级胶囊框、淡入/发光动效、松散裁框）
│   ├── export_bettergi_onnx.py  # 导出 slim.onnx（含 Paddle 3.3 linear_v2/f64 修复）并校验 BetterGI 契约
│   └── eval_bettergi_onnx.py    # 1:1 复刻 BetterGI C# 预处理与 CTC 解码，支持基线对比与单图测试
├── configs/
│   └── rec_ppocrv6_small_genshin.yml  # 基于 PaddleOCR v3.7.0 的 FP32 微调配置（保留原 18,708 词典）
├── colab_finetune_validation.ipynb    # 一键在 Colab L4/A100/T4 跑通完整微调与对比的 Notebook
└── README.md
```

---

## 一、快速开始（Google Colab 推荐）

1. 将整个 `genshin-ocr-finetune/` 目录打包上传到 Google Drive（例如 `/MyDrive/genshin-ocr-finetune/`）或直接上传文件到 Colab 工作区。
2. 打开 `colab_finetune_validation.ipynb`，将运行时切换为 **GPU（推荐 L4 或 T4，追求速度可选 A100）**。
3. 顺序执行所有单元格：
   - 自动检测 `nvidia-smi` 的 CUDA 主版本（`cu126` vs `cu130`），避免安装 `paddlepaddle-gpu==3.3.1` 时降级 NCCL 破坏 Colab 预装环境；
   - 拉取 `PaddleOCR v3.7.0` 和官方预训练权重 `PP-OCRv6_small_rec_pretrained.pdparams` 以及 HuggingFace 基线 `PP-OCRv6_small_rec_onnx`；
   - 从 `Dimbreath/AnimeGameData` 提取零泄漏语料，生成训练/验证/困难评测集；
   - **先跑基线评测**，再执行 **FP32 微调**（规避 Paddle 3.3 + NumPy 2.0 的 AMP crash 与 EMA dtype 问题）；
   - 自动导出 `slim.onnx` + `inference.yml`，校验 BetterGI `HasBatchContract`；
   - 打印基线 vs 微调后逐项对比，并打包 `PP-OCRv6_small_rec_genshin.zip`。

---

## 二、关于原神字体与 UI 对话框素材

### 1. 原神字体（强烈建议在 Colab 上提供）
默认优先自动探测本地 `assets/fonts/zh-cn.ttf`，找不到时回退使用系统 `Noto Sans CJK SC`（Windows 下回退微软雅黑）以便开箱验证。要获得最大实机精度提升，可直接从 PC 原神客户端目录提取未加密的原版字体：

- **PC 客户端路径**：`Genshin Impact game\GenshinImpact_Data\StreamingAssets\MiHoYoSDKRes\HttpServerResources\font\zh-cn.ttf`（字体名 `SDK_SC_Web Heavy`，即汉仪文黑-85W）。
- **本地使用**：复制到项目目录 `assets/fonts/zh-cn.ttf`（已加入 `.gitignore`，不会提交到 Git），`scripts/generate_dataset.py` 会自动加载。
- **Colab 使用**：上传到 Google Drive 后在 Notebook 中设置 `FONT_PATH`，或直接传参 `--font /path/to/zh-cn.ttf`。

### 2. 对话/拾取胶囊框 UI 资源
- 公开的原神贴图仓库 `Escartem/GenshinTextures` 已被 DMCA 下架；如果需要原版 Unity UI 九宫格贴图，只能在本地用解包工具（如 `Escartem/AssetStudio` 或 `Escartem/GIAssetLib`）从游戏资源包提取。
- **默认无需提取贴图也能高精度逼近实机效果**：`scripts/generate_dataset.py` 已根据实机 `299×71` 交互胶囊截图的像素剖面参数化复现：
  - 深蓝灰半透明主体填充 `RGB ≈ (41, 52, 65)`（右侧平滑渐隐至透明）；
  - 上下内缘柔和高光斜角渐变 `RGB ≈ (95..135, 105..142, 115..152)`；
  - 米金色细描边 `RGB ≈ (216, 210, 189)`（`#D8D2BD`）及外侧暗边；
  - `50%` 模拟 `AutoPickTrigger` 的内部紧裁框 + `50%` 完整胶囊框（含上下描边与高光，覆盖对话框与 `Det` 输出框）。
- 如果你日后在本地提取出了原版透明 RGBA 胶囊贴图，可直接通过 `--pill-overlay /path/to/pill.png` 传入做三段式拉伸合成；也可以通过 `--bg-dir /path/to/screenshots/` 传入真实游戏截图作为背景。

---

## 三、本地验证命令（无需 GPU）

```bash
cd genshin-ocr-finetune
.venv/bin/python scripts/extract_textmap.py
.venv/bin/python scripts/generate_dataset.py --train-num 400 --val-num 150 --hard-num 120
.venv/bin/python scripts/eval_bettergi_onnx.py --download-stock
.venv/bin/python scripts/export_bettergi_onnx.py --verify-only \
  --onnx pretrained/stock_v6_small_onnx/inference.onnx \
  --yml pretrained/stock_v6_small_onnx/inference.yml
.venv/bin/python scripts/eval_bettergi_onnx.py \
  --model pretrained/stock_v6_small_onnx/inference.onnx \
  --yml pretrained/stock_v6_small_onnx/inference.yml \
  --data-dir data --label-file data/hard_eval_list.txt \
  --out-json results/stock_hard_eval.json
```

---

## 四、部署回 BetterGI 0.68 测试

1. **确保关闭 ncnn OCR 后端**（设置 → 硬件加速 → ncnn 中关闭 OCR）：ncnn 读的是 `rec_dyn.param/bin`，不会加载你的 `slim.onnx`。
2. **快速替换测试**（不改动 18,708 官方词典）：
   - 备份 BetterGI 目录下的 `Assets\Model\PaddleOCR\Rec\V6\PP-OCRv6_small_rec_infer\slim.onnx`；
   - 用导出的 `slim.onnx` 覆盖（保留同目录的 `inference.yml`，BetterGI 从 `PostProcess.character_dict` 读取词典）。
3. **长期持久化方案**：参考 `babalae/bettergi-plugins` 中的 `PpOcrV5Service.cs` 打一个独立的 `PluggableImpl` OCR 插件放到 `Plugins` 目录，避免软件更新覆盖模型。
