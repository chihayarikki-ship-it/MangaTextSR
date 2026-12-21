# MangaTextSR v4.0 — 纯 Rust 漫画「画面 × 文字」双通道 4× 保真超分工具

**专为高清平板与大屏阅读打造的纯 Rust 原生桌面工具**：将低分辨率 Kindle / 电子书漫画（`KFX` / `EPUB` / `MOBI` / `AZW3` / `CBZ`）按 **画面网点保真 + 对白文字专精锐化** 两条独立 AI 通道联合 4× 超分，一步直出带 `ComicInfo.xml` 的高清平板 `CBZ`。

> **v4.0 全栈 Rust 重写亮点**：彻底告别 5 GB+ 的 Python / PyTorch / CUDA 运行时！**无需安装 Python、无需首次联网下载组件、不限显卡品牌（NVIDIA / AMD / Intel 均可 DirectML GPU 加速）**——下载 Release 绿色压缩包，**解压双击 `MangaTextSR.exe` 即可开跑**。

---

## 核心特性

1. **画面 × 文字双通道 4× 超分，彻底解决「文字糊 / 网点崩」两难**
   - **画面通道**：`Real-ESRGAN animevideov3 (4×)` 连续灰阶与网点保真超分，保留原画颗粒、铅笔质感与细密网点，绝不把网点乱脑补成脏块。
   - **文字检测**：内置漫画专用 `PP-OCRv4` 文本检测 + 改进 `DBPostProcess`（空心 L/U 形连体框递归谷底切分 + 轮廓实心度自适应外扩 + 80% 包含去重），同时支持 **白底黑字** 与 **黑底白字** 双路识别（暗色水墨/网点防误检）。
   - **文字通道**：`TextBSR` 官方文字超分模型分桶合批 4× 推理，配合 **13×13 椭圆核形态学闭运算（`MORPH_CLOSE`）+ 尺度自适应高斯羽化**，只锐化对白文字与气泡内域，零白边光晕、绝不污染周边线条与网点。
2. **100% 纯 Rust 五格式原生只读解包（零 `kfxlib` / 零外部工具）**
   - 原生直读 **KFX（Binary Ion 容器）**、**EPUB**、**MOBI / AZW3**、**CBZ**。
   - 自动识别固定版式漫画与纯文字书（自动跳过文字书、DRM 加密书、自产输出文件），**原书只读绝不修改**；KFX 打开速度较 Python `kfxlib` 提速 **10–13×**，295 页真书逐字节 SHA-256 100% 一致。
3. **三档平板交付模式 + 断点续跑 + 全量回读校验**
   - **平板默认保真（`tablet-balanced`）**：4× 无损 PNG（黑白页自动单通道 `L`），零压缩损失。
   - **平板瘦身（`tablet-q90`）**：4× WebP Q90，**体积直降约 75%**（64 页仅 ~65 MB），肉眼近无损。
   - **平板极限无损（`tablet-lossless`）**：逐页对比标准 PNG 与无损 WebP 自动择小。
   - **断点续跑与并发流水线**：GPU 推理 + CPU 跨页文字检测预取 + 4 线程异步编码落盘；切换画质档位 100% 复用已算缓存（64 页秒切 WebP Q90 仅 ~23 秒）；写完自动并行回读校验每页字节与像素 SHA-256 及原书完整性。
4. **原生 `egui` 桌面窗口 + 命令行 CLI 双入口**
   - 桌面版 `MangaTextSR.exe` 启动零黑框，原生支持文件/文件夹拖放、多本批量队列、防覆盖二次确认、实时进度与 ETA、以及一键「清理旧缓存…」。
   - 命令行版 `mangatextsr-cli.exe` 支持脚本批处理与运行环境自检（`--verify-runtime`）。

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

### 5. Rust v4.0 (DirectML) vs Python v3.4 (PyTorch) 1:1 像素对齐验收
> 左：原图 4× 最近邻 ｜ 中：Python v3.4 ｜ 右：纯 Rust v4.0（全页像素 MAE `0.25–0.32`、PSNR `41.5–44.0 dB`、99% 像素差 ≤ 2）

![Rust vs Python 1:1 对比](docs/showcase/05-rust-v4-parity.png)

---

## 快速使用（Windows 64 位绿色免安装）

1. 前往 [**Releases**](https://github.com/chihayarikki-ship-it/MangaTextSR/releases/latest) 下载 `MangaTextSR-v4.0.0-win64.zip`（已内置全部 ONNX 模型与 DirectML GPU 加速库，解压即用，**无需 Python、无需额外下载**）。
2. 解压到任意文件夹，双击 **`MangaTextSR.exe`**。
3. 把 `.kfx` / `.epub` / `.mobi` / `.azw3` / `.cbz` 文件或整文件夹拖进窗口，选好画质档位，点击 **「开始增强」**。
4. 默认输出到原书同级 `CBZ` 文件夹（原文件只读不动）。

### 命令行 CLI 用法

```powershell
# 运行环境与模型 SHA-256 自检
.\mangatextsr-cli.exe --verify-runtime

# 单本增强（默认无损 PNG）
.\mangatextsr-cli.exe --input "D:\Manga\book.kfx" --profile tablet-balanced

# 批量目录增强并输出 WebP Q90 平板瘦身版
.\mangatextsr-cli.exe --input "D:\Manga\folder" --output-dir "D:\Out" --profile tablet-q90

# 预览并安全清理旧版本缓存
.\mangatextsr-cli.exe --clean-obsolete-cache --dry-run
.\mangatextsr-cli.exe --clean-obsolete-cache
```

---

## 实机性能参考（RTX 5070 · Windows 11 · DirectML）

测试样本：真实 64 页 KFX 漫画（1011×1448 → 4044×5792，检出 **920 处文字区含 25 处黑底白字**）

| 指标 | Python v3.4.0 | 纯 Rust v4.0.0 |
| :--- | :---: | :---: |
| 解压后运行时总占用（含模型） | 5,000+ MB | **125.3 MB**（GUI）/ **158.3 MB**（含 CLI） |
| 64 页 KFX 解包耗时 | 375 ms | **27.8 ms** |
| 64 页首次增强（无损 PNG） | 95.9 s (CUDA BF16) / 310.6 MB | **210.0 s** (DirectML FP32 全显卡通用) / **349.4 MB** |
| 64 页复用缓存切 WebP Q90 | ~28 s / 70.3 MB | **23.25 s** / **65.22 MB** |

---

## 从源码编译与打包

环境要求：Rust 1.85+（2024 edition）、Windows 10/11 x64（MSVC Build Tools）。

```powershell
# 1. 下载最新 Release 中的 models/*.onnx 放到 ./models/ 目录（SHA-256 见 models/manifest.json）

# 2. 编译 Release 桌面版与 CLI
cargo build --release --bins

# 3. 运行全量单元测试与集成测试
cargo test --release

# 4. 一键构建绿色免安装发行包 dist/MangaTextSR-v4.0.0-win64.zip
powershell -ExecutionPolicy Bypass -File tools\pack_release.ps1
```

## 开源致谢

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)（`realesr-animevideov3` 画面超分模型）
- [TextBSR](https://github.com/csxmli2016/TextBSR)（文字超分模型）
- [PaddleOCR / RapidOCR](https://github.com/RapidAI/RapidOCR)（`ch_PP-OCRv4_det_infer` 文字检测模型）
- [ort](https://github.com/pykeio/ort)（ONNX Runtime Rust 绑定）与 [egui / eframe](https://github.com/emilk/egui)（原生桌面 GUI）
