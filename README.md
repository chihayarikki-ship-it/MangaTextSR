# MangaTextSR v4.1 — 纯 Rust 漫画「画面 × 文字」双通道 4× 保真超分工具

<!-- no-claude-badge:start -->
[![Anthropic Claude: Opted Out](https://img.shields.io/badge/Anthropic_Claude-Opted_Out-dc2626.svg)](./CLAUDE.md)
<!-- no-claude-badge:end -->
[![License: MIT](https://img.shields.io/badge/License-MIT-334155.svg)](./LICENSE)

**专为高清平板与大屏阅读打造的纯 Rust 原生桌面工具**：将低分辨率电子书漫画（`KFX` / `EPUB` / `MOBI` / `AZW3` / `CBZ` / `ZIP` / **散图文件夹**）按 **画面网点保真 + 对白文字专精锐化** 两条独立 AI 通道联合 4× 超分，一步直出带 `ComicInfo.xml` 的高清平板 `CBZ`。

> **v4.1 亮点**：全栈纯 Rust + FP16 轻量化 ONNX + DirectML 全显卡 GPU 加速！**无需安装 Python、无需首次联网下载组件、不限 NVIDIA / AMD / Intel 显卡**——绿色压缩包瘦身至 **66.80 MB**（含全部 AI 模型与原生桌面/CLI 双程序），**解压双击 `MangaTextSR.exe` 即用**，并内置 **单页即时 1:1 滑块对比预览**。

---

## 核心特性

1. **画面 × 文字双通道 4× 超分，彻底解决「文字糊 / 网点崩」两难**
   - **画面通道**：`Real-ESRGAN animevideov3 (4× FP16)` 连续灰阶与网点保真超分，保留原画颗粒、铅笔质感与细密网点，绝不把网点乱脑补成脏块。
   - **文字检测**：内置漫画专用 `PP-OCRv4` 文本检测 + 改进 `DBPostProcess`（空心 L/U 形连体框递归谷底切分 + 轮廓实心度自适应外扩 + 80% 包含去重），同时支持 **白底黑字** 与 **黑底白字** 双路识别（暗色水墨/网点防误检）。
   - **文字通道**：`TextBSR (4× FP16)` 官方文字超分模型分桶合批推理，配合 **13×13 椭圆核形态学闭运算（`MORPH_CLOSE`）+ 尺度自适应高斯羽化**，只锐化对白文字与气泡内域，零白边光晕、绝不污染周边线条与网点。
2. **单页即时试跑与 1:1 滑块对比预览（v4.1 新增）**
   - 队列每本书均可一键打开 **「预览对比」** 浮窗，复用后台常驻 GPU 引擎即时试跑任意页（不落盘）。
   - 支持切页、滚轮平滑缩放（适配窗口 / 1:1 / 200% / 400%）、画面拖拽平移与左右滑块分割对比。
   - 顶部一键切换 **「原图 vs 4× 增强」** 或 **「无损 PNG vs WebP Q90」**（实时显示本页 PNG 与 Q90 真实体积与省流比例），并可叠加显示 **文字检测框（白底黑字 / 黑底白字）**。
3. **100% 纯 Rust 七类漫画源原生直读（零 `kfxlib` / 零外部工具）**
   - 原生直读 **KFX（Binary Ion 容器）**、**EPUB**、**MOBI / AZW3**、**CBZ / ZIP** 与 **散图文件夹**（自然排序 + 可选 `ComicInfo.xml` 继承 + 目录指纹缓存）。
   - 拖入文件夹采用 **智能三级判定**：本层有电子书就展开书目 → 否则本层 ≥ 3 张图当单本散图漫画 → 否则自动扫描一级子目录散图卷（自动跳过 `CBZ` 输出目录、纯文字书、DRM 加密书与自产输出），**原文件只读绝不修改**。
4. **三档平板交付模式 + 断点续跑 + 全量回读校验**
   - **平板默认保真（`tablet-balanced`）**：4× 无损 PNG（黑白页自动单通道 `L`），零压缩损失。
   - **平板瘦身（`tablet-q90`）**：4× WebP Q90，**体积直降约 75%**（64 页仅 ~65 MB），肉眼近无损。
   - **平板极限无损（`tablet-lossless`）**：逐页对比标准 PNG 与无损 WebP 自动择小。
   - **三路并发流水线与断点缓存**：GPU 推理 + CPU 跨页文字检测预取 + 4 线程异步编码落盘；切换画质档位 100% 复用已算缓存（64 页秒切 WebP Q90 仅 ~23 秒）；写完自动并行回读校验每页字节与像素 SHA-256 及原书完整性。

---

## 1:1 真实漫画画质对比

### 1. 网点与连续灰阶保真（不脑补、不丢网点）
![网点保真对比](docs/showcase/01-multimodel-screentone.png)

### 2. 对白与拟声词 4× 锐化（文字如印刷矢量般清晰，形态学柔融零光晕）
![对白锐化对比](docs/showcase/02-dialogue-sharpening.png)

### 3. 黑底白字反色专精通道（自动反色送 TextBSR 再反色融合）
![黑底白字对比](docs/showcase/03-inverted-dark-text.png)

### 4. WebP Q90 平板瘦身（省约 75% 体积，1:1 近无损）
![WebP Q90 瘦身对比](docs/showcase/04-webp-q90-slimming.png)

### 5. Rust v4.1 (FP16 DirectML) vs Python v3.4 (PyTorch) 1:1 像素对齐验收
> 左：原图 4× 最近邻 ｜ 中：Python v3.4 ｜ 右：纯 Rust v4.1 FP16（全页像素 MAE `0.251–0.322`、PSNR `41.46–43.97 dB`、99% 像素差 ≤ 2）

![Rust vs Python 1:1 对比](docs/showcase/05-rust-v4-parity.png)

---

## 快速使用（Windows 64 位绿色免安装）

1. 前往 [**Releases**](https://github.com/chihayarikki-ship-it/MangaTextSR/releases/latest) 下载 `MangaTextSR-v4.1.0-win64.zip`（已内置全部 FP16 ONNX 模型与 DirectML GPU 加速库，解压即用，**无需 Python、无需额外下载**）。
2. 解压到任意文件夹，双击 **`MangaTextSR.exe`**。
3. 把 `.kfx` / `.epub` / `.mobi` / `.azw3` / `.cbz` / `.zip` 文件或散图文件夹拖进窗口，可先点 **「预览对比」** 1:1 试跑单页确认画质与体积，再点击 **「开始增强」**。
4. 默认输出到原书同级 `CBZ` 文件夹（原文件只读不动）。

### 命令行 CLI 用法

```powershell
# 运行环境与模型 SHA-256 自检
.\mangatextsr-cli.exe --verify-runtime

# 单本电子书或散图文件夹增强（默认无损 PNG）
.\mangatextsr-cli.exe --input "D:\Manga\book.kfx" --profile tablet-balanced
.\mangatextsr-cli.exe --input "D:\Manga\Vol01_散图目录" --profile tablet-q90

# 批量目录增强并输出 WebP Q90 平板瘦身版
.\mangatextsr-cli.exe --input "D:\Manga\shelf" --output-dir "D:\Out" --profile tablet-q90

# 预览并安全清理旧版本缓存
.\mangatextsr-cli.exe --clean-obsolete-cache --dry-run
.\mangatextsr-cli.exe --clean-obsolete-cache
```

---

## 实机性能参考（RTX 5070 · Windows 11 · DirectML）

测试样本：真实 64 页 KFX 漫画（1011×1448 → 4044×5792，检出 **920 处文字区含 25 处黑底白字**）

| 指标 | Python v3.4.0 | Rust v4.0.0 (FP32) | 纯 Rust v4.1.0 (FP16) |
| :--- | :---: | :---: | :---: |
| 绿色包体积（含全部模型与引擎） | 5,000+ MB（装完） | 97.44 MB | **66.80 MB**（瘦身 31.4%） |
| 64 页 KFX 解包耗时 | 375 ms | 27.8 ms | **36.5 ms** |
| 64 页首次增强（无损 PNG） | 95.9 s (CUDA) | 210.0 s (DirectML) | **209.7 s** (DirectML FP16 全显卡通用) |
| 64 页复用缓存切 WebP Q90 | ~28 s / 70.3 MB | 23.25 s / 65.22 MB | **23.35 s / 65.41 MB** |
| 1:1 画质对比（vs Python v3.4） | 基线 | MAE 0.25–0.32 | **MAE 0.251–0.322 / PSNR 41.5–44.0 dB** |

---

## 从源码编译与打包

环境要求：Rust 1.85+（2024 edition）、Windows 10/11 x64（MSVC Build Tools）。

```powershell
# 1. 下载最新 Release 中的 models/*.onnx 放到 ./models/ 目录（SHA-256 见 models/manifest.json）

# 2. 编译 Release 桌面版与 CLI
cargo build --release --bins

# 3. 运行全量单元测试与集成测试
cargo test --release

# 4. 一键构建绿色免安装发行包 dist/MangaTextSR-v4.1.0-win64.zip
powershell -ExecutionPolicy Bypass -File tools\pack_release.ps1
```

## 开源致谢

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)（`realesr-animevideov3` 画面超分模型）
- [TextBSR](https://github.com/csxmli2016/TextBSR)（文字超分模型）
- [PaddleOCR / RapidOCR](https://github.com/RapidAI/RapidOCR)（`ch_PP-OCRv4_det_infer` 文字检测模型）
- [ort](https://github.com/pykeio/ort)（ONNX Runtime Rust 绑定）与 [egui / eframe](https://github.com/emilk/egui)（原生桌面 GUI）
