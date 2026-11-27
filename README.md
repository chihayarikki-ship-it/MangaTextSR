# KFX 漫画增强工具 (Manga Enhancer)

> **v3.4.0** · Windows 桌面漫画超分增强工具 · **画面与文字双通道分离超分 + 形态学柔边融合 + 断点缓存 + 批量跨书 GPU 模型复用**

把低分辨率电子漫画（支持 **`.kfx` / `.epub` / `.mobi` / `.azw3` / `.cbz`**）放大至适合高刷平板与电纸书阅读的高清版本：**只清晰化线条与汉字笔画，忠实保留网点与连续灰阶、绝不脑补假波点、绝不改写原文件**。

---

## 核心特性

- **双通道分离增强**
  - **画面通道**：平板模式采用轻量保真模型 `realesr-animevideov3`（4× 放大，原生 `BF16 + NHWC` 整页直出），保留真实灰阶与网点，避免重型 GAN 产生的假波点与五官扭曲。
  - **文字通道**：CPU 端用 `PP-OCRv4`（仅检测，不做识别重写）定位对白，配合连体空心框递归切分、白底黑字 + **黑底白字反色分支**，送入 23 层文本恢复网络 `TextBSR`（原生 `BF16 + NHWC`）锐化笔画，再以 `MORPH_CLOSE` 闭运算柔边遮罩无光晕贴回。
- **多格式漫画输入**
  - 原生支持 `.kfx` / `.epub` / `.mobi` / `.azw3` / `.cbz`（除 `.kfx` 依赖 `kfxlib` 外，其余均零外部依赖纯 Python 解包），自动拦截 DRM 加密书与可重排纯文字小说。
- **三路并行流水线 & 批量复用 GPU 模型**
  - GPU 推理第 `N` 页的同时，CPU 后台线程预取第 `N+1` 页文字检测，4 线程后台编码池异步完成第 `N-1` 页缓存 PNG 落盘与 CBZ 编码。
  - 多本队列通过单常驻工作进程（`worker.py --batch`）顺序执行，全程复用已加载的 GPU 模型，单本失败/跳过不中断整批。
- **数据安全与可复现验证**
  - 原书全程只读；支持按版本隔离的断点续接缓存与一键「清理旧缓存…」；发布前强制回读暂存容器做逐页 CRC、尺寸、格式与像素 SHA-256 指纹核对，全部通过才原子发布。

---

## 处理原理

```mermaid
flowchart LR
    A["源书 (.kfx / .epub / .mobi / .azw3 / .cbz)"] --> B["画面通道: realesr-animevideov3 4x (BF16+NHWC)"]
    A --> C["文字检测: CPU PP-OCRv4 仅检测 (跨页预取)"]
    C --> D["空心连体框切分 + 白底/黑底双路筛选"]
    D --> E["文字通道: TextBSR 4x (原生 BF16+NHWC)"]
    E --> F["形态学闭运算 + 尺度自适应羽化遮罩"]
    B --> G["精准融合 (纯黑白单通道 L / 彩页 RGB)"]
    F --> G
    G --> H["后台 4 线程异步缓存 & CBZ/KFX 编码"]
    H --> I["回读 CRC + 像素 SHA-256 校验 -> 原子发布"]
```

---

## 支持格式与制作模式

| 制作模式 (`--profile`) | 支持输入 | 放大倍率 | 输出容器与编码 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| `tablet-balanced`（GUI 默认） | `.kfx / .epub / .mobi / .azw3 / .cbz` | 4× | 无损 PNG → `.cbz` | 平板本地阅读、追求零编码损耗 |
| `tablet-q90` | `.kfx / .epub / .mobi / .azw3 / .cbz` | 4× | WebP Q90（`method=2`，体积省约 75%）→ `.cbz` | 平板大批量存书、兼顾高画质与轻体积 |
| `tablet-lossless` | `.kfx / .epub / .mobi / .azw3 / .cbz` | 4× | 逐页择小 PNG / 无损 WebP → `.cbz` | 归档级完全无损 |
| `kindle` | 仅 `.kfx` | 2× | JPEG / 实验无损 PNG → `.kfx` | 保留原 KFX 目录与缩略图结构回写 |

---

## 目录结构

```text
├── app/                   核心源码（纯相对路径，无硬编码）
│   ├── main.pyw           GUI 入口
│   ├── gui.py             PySide6 主窗口、拖拽与批量队列
│   ├── worker.py          独立子进程（单本 / --batch 常驻 / 预检 / 筛选）
│   ├── pipeline.py        任务编排、跨页检测预取、异步缓存与编码池
│   ├── enhance.py         双通道模型推理（画面 SR + PP-OCRv4 + TextBSR）
│   ├── bookio.py          多格式只读源书适配器（EPUB / MOBI / AZW3 / CBZ）
│   ├── kfxio.py           KFX 容器读写、缩略图同步与结构校验
│   ├── tablet.py          平板 CBZ 顺序流式封装、像素指纹与并发校验
│   ├── cache.py           配方签名断点缓存与旧版缓存安全清理
│   ├── queue.py           多本队列状态管理
│   ├── config.py          版本号与全部可调参数唯一真值
│   ├── paths.py           路径解析与受支持扩展名定义
│   ├── imageutils.py      图片尺寸/内存预算与透明通道处理
│   ├── ipc.py             进程间 #EVT# JSON 事件协议
│   └── control.py         跨层取消异常定义
├── launcher/              Windows 无黑框 C# 启动器源码（Program.cs）
├── runtime/               模型结构定义与清单（大体积权重与内置环境由 .gitignore 排除）
│   ├── textbsr_arch.py    TextBSR RRDBNet 结构定义
│   ├── kpf2kfx.py         kfxlib calibre 桩
│   └── models/manifest.json
├── tools/                 辅助工具
│   ├── verify_runtime.py  运行环境、模型哈希与前向推理自检
│   ├── clean_data.py      日志与历史旧缓存安全清理（支持 --obsolete-cache 干跑）
│   └── build_launcher.ps1 编译 Windows 启动器 exe
├── tests/                 330 项自动化单元测试（tests/run_all.py --fast）
└── docs/                  使用说明、模块契约与第三方依赖/许可索引
```

---

## 下载即用（推荐，无需手动配置环境）

1. 前往本仓库右侧 **Releases** 页面，下载单个成品压缩包 `KFX漫画增强工具-v3.4.0-Win64.zip`（已内置启动器 `.exe`、全部源码、全部 4 个 AI 模型与解析组件）。
2. 解压到任意文件夹，直接双击 **`KFX漫画增强工具.exe`**。
3. **首次运行**会自动弹窗询问，点击「是」即可自动下载独立的 Python 3.12 与 AI 推理环境（检测到 NVIDIA 显卡自动装 CUDA 加速版，否则装 CPU 版；不改系统环境变量）；装完后自动打开主界面，以后永久离线双击即用。

---

## 开发者从源码运行

### 1. 安装 Python 依赖（Python 3.12+）

```bash
pip install -r requirements.txt
# NVIDIA 显卡请按本机 CUDA 版本安装对应 PyTorch CUDA wheel
```

> 如需处理 `.kfx` 文件，还需将开源的 `kfxlib`（来自 Calibre KFX Input/Output 插件，GPL v3）放入 `runtime/kfxlib/`；仅处理 `.epub / .mobi / .azw3 / .cbz` 时无需 `kfxlib`。

### 2. 准备模型权重

将以下预训练模型放入 `runtime/models/`，文件名与 SHA-256 须与 [runtime/models/manifest.json](runtime/models/manifest.json) 和 [app/config.py](app/config.py) 一致：

| 文件名 | 用途 | 上游来源 |
| :--- | :--- | :--- |
| `realesr-animevideov3.pth` | 平板 4× 保真画面超分 | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause) |
| `textbsr-official.pth` | 4× 文字专用退化恢复（`bsrgan_text_256`） | [TextBSR](https://github.com/csxmli2016/textbsr) (CC BY-NC-SA 4.0) |
| `ch_PP-OCRv4_det_infer.onnx` | PP-OCRv4 文字检测（仅检测） | [RapidOCR / PaddleOCR](https://github.com/RapidAI/RapidOCR) (Apache-2.0) |
| `4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth` | Kindle 2× 兼容档画面模型（可选） | [MangaJaNai](https://github.com/the-database/MangaJaNai) (CC BY-NC 4.0) |

### 3. 启动界面或命令行

```bash
# 启动图形界面
python app/main.pyw

# 命令行单本增强（平板瘦身 WebP Q90）
python app/worker.py --input "comic.epub" --profile tablet-q90 --device cuda

# 清理早于当前配方的历史旧缓存（先干跑预演，加 -y 执行）
python tools/clean_data.py --obsolete-cache

# 运行快速回归测试（无需 GPU / 样本书）
python tests/run_all.py --fast -q
```

---

## 界面预览

![待处理清单界面](docs/screenshots/04-待处理清单.png)

更多说明请查看：
- [使用说明](docs/使用说明.md)
- [模块契约与架构说明](docs/模块契约.md)
- [第三方依赖与许可说明](docs/依赖来源.md)

---

## 许可声明

本仓库自研代码采用 [MIT License](LICENSE)。外部模型权重与第三方库遵循其各自原始许可协议（特别是 `TextBSR` / `MangaJaNai` 模型的非商业条款及 `kfxlib` 的 GPL v3 协议），详见 [runtime/THIRD_PARTY.md](runtime/THIRD_PARTY.md) 与 [docs/依赖来源.md](docs/依赖来源.md)。
