# MangaTextSR

**漫画画面 × 文字双通道 4× 保真超分桌面工具** — 忠实保留原画网点与灰阶、让中/日/英对白小字达到印刷级锐利、原生直读整本电子漫画一步输出平板高清 CBZ。

![Version](https://img.shields.io/badge/version-v3.4.0-2f6feb)
![Platform](https://img.shields.io/badge/platform-Windows%2064--bit-0078d6)
![Formats](https://img.shields.io/badge/input-KFX%20%7C%20EPUB%20%7C%20MOBI%20%7C%20AZW3%20%7C%20CBZ-1f7a3d)
![Acceleration](https://img.shields.io/badge/GPU-CUDA%20BF16%20%2F%20CPU-76b900)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## 为什么做 MangaTextSR？

用传统通用超分工具（Waifu2x / Real-ESRGAN GUI / MangaJaNai 单模型）放大电子漫画时，几乎都会踩到同样的坑：**画面和文字互相打架、整本电子书还要手动解包再重打包**。

**MangaTextSR** 专门针对漫画排版与压缩退化设计了一套**画面/文字双通道分离超分 + 形态学柔边融合**架构：

| 痛点 | 传统单模型超分工具 | **MangaTextSR** |
| :--- | :--- | :--- |
| **对白小字** | 细笔画糊成毛边、笔画粘连，或者用 OCR 识别重写导致错别字/字体违和 | **`PP-OCRv4` 只定位不改字 + `TextBSR` 23 层专用文本恢复网络**，原生修锐原字形 |
| **灰阶网点与人物五官** | 重型 Manga/GAN 模型往光滑灰阶与人脸上**强行脑补假波点**、扭曲小五官 | **轻量保真 `realesr-animevideov3` 4×**，只去压缩噪点与清线，忠实还原真实网点 |
| **黑底白字章节条/旁白** | 常被漏检或边缘发虚泛灰 | **独立黑底白字反色分支**（先反色进 TextBSR 再反色贴回）+ 纯黑内域保护 |
| **气泡边缘接缝** | 局部贴片容易出现矩形白边或灰蒙光晕 | **空心连体框递归谷底切分 + 形态学闭运算（`MORPH_CLOSE`）+ 尺度自适应羽化遮罩** |
| **电子书格式繁杂** | 要先用 Calibre 解包成几百张图、超分完再手动压缩、阅读方向丢失 | **原生直读 `.kfx / .epub / .mobi / .azw3 / .cbz`**，自动剔除文字小说与 DRM，保留书名/作者/从右到左方向，一步直出 CBZ 或回写 KFX |
| **速度、体积与安全性** | 逐页跑慢、多本反复重载模型、无损动辄几百 MB、中途断电白跑 | **RTX 5070 64 页 4× 仅 ~96 秒**；多本队列跨书复用 GPU；支持断点续跑；可选 **WebP Q90 瘦身 77%**；发布前逐页 CRC + 像素 SHA-256 核验，原书全程只读 |

---

## 实测 1:1 放大画质对比

以下均为真实电子漫画 4× 放大后的 **1:1 局部原图对照**（点击图片可放大细看）：

### 1. 密集灰阶网点多模型对比：不脑补假波点、不拉蜘蛛网
> 对比可见：`MangaJaNai` 会在平滑灰阶上强行生成密集假波点，`IllustrationJaNai` 会把暗块拉成裂泥/蜘蛛网；`MangaTextSR` 采用 `realesr-animevideov3` 忠实保留连续灰阶与真实网点。

![密集灰阶网点多模型对比](docs/showcase/01-multimodel-screentone.png)

### 2. 密集竖排对白锐化与无光晕柔边融合
> `PP-OCRv4` 结合递归谷底切分精准拆分多列紧邻气泡，`TextBSR` 恢复压缩糊字，形态学闭运算遮罩保证气泡边缘干净无矩形接缝。

![气泡分列召回与无越界融合对比](docs/showcase/02-dialogue-sharpening.png)

### 3. 黑底白字章节条 / 人物名牌 / 旁白框 / 招式名反色增强
> 左：原图 Bicubic 4× ｜ 中：关闭反色分支 ｜ 右：**MangaTextSR 黑底白字反色 TextBSR**（白字笔画锋利收尖，纯黑底干净不泛灰）。

![黑底白字反色增强对照](docs/showcase/03-inverted-dark-text.png)

### 4. BF16 加速与 WebP Q90 瘦身（体积省 77%，肉眼几乎无差）
> 左：FP32 无损 PNG（314 MB）｜ 中：**BF16+NHWC 无损 PNG（310 MB，提速 21%，平均像素差仅 0.1–0.2/255）**｜ 右：**WebP Q90（70.3 MB，体积缩小 77.4%）**。

![BF16 与 WebP Q90 对照](docs/showcase/04-webp-q90-slimming.png)

---

## 下载即用（Windows 64 位，零命令行配置）

1. 前往本仓库右侧 [**Releases**](https://github.com/chihayarikki-ship-it/MangaTextSR/releases/latest) 页面，下载单个成品压缩包 **`MangaTextSR-v3.4.0-win64.zip`**（约 `124.5 MB`，已内置启动器 `.exe`、全部源码、全部 4 个 AI 模型与多格式解析组件）。
2. 解压到任意目录，直接双击 **`KFX漫画增强工具.exe`**。
3. **首次运行**会自动弹窗提示，点击「是」即可自动下载独立的 Python 3.12 与 AI 推理环境（自动检测 NVIDIA 显卡装 CUDA 12.8 加速版，无独显自动装 CPU 版；优先国内镜像，绝不修改系统环境变量）。
4. 安装完成后**自动打开主界面**，以后永久离线双击即用。

![批量队列主界面](docs/screenshots/04-待处理清单.png)

---

## 实测性能（64 页真实漫画 · RTX 5070 12GB）

| 场景 | 总耗时 | 画面段 (`art`) | 文字段 (`text`) | 缓存+编码+校验 | 输出体积 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **首次全量计算（无损 PNG · 4×）** | **`95.9 s`**（约 1.5 s/页） | `24.4 s`（BF16 1536 单块直出） | `62.3 s`（原生 BF16 NHWC） | `7.4 s`（4 线程异步隐藏） | `310.6 MB` |
| **同配方切 WebP Q90（复用缓存）** | **`28.2 s`** | 复用缓存（0 s） | 复用缓存（0 s） | 4 线程 WebP `method=2` | **`70.3 MB`（省 77.4%）** |
| **二次重跑无损 PNG（全缓存命中）** | **`10.5 s`** | 复用缓存（0 s） | 复用缓存（0 s） | 顺序直写 + 并发回读校验 | `310.6 MB` |

---

## 底层架构

```mermaid
flowchart LR
    A["源书 (.kfx / .epub / .mobi / .azw3 / .cbz)"] --> B["画面通道: realesr-animevideov3 4x (BF16 + NHWC 整页直出)"]
    A --> C["文字检测: CPU PP-OCRv4 仅检测 (跨页预取)"]
    C --> D["空心连体框递归切分 + 白底/黑底双路统计筛选"]
    D --> E["文字通道: TextBSR 4x (原生 BF16 + NHWC, 反色自动还原)"]
    E --> F["形态学闭运算 (MORPH_CLOSE) + 尺度自适应羽化遮罩"]
    B --> G["精准贴回融合 (纯黑白单通道 L / 彩页 RGB)"]
    F --> G
    G --> H["后台 4 线程异步缓存 PNG & CBZ/KFX 编码"]
    H --> I["回读 CRC + 像素 SHA-256 指纹核验 -> 原子发布"]
```

---

## 支持格式与制作模式

| 制作模式 (`--profile`) | 支持输入格式 | 放大倍率 | 输出格式 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| `tablet-balanced`（默认） | `.kfx / .epub / .mobi / .azw3 / .cbz` | 4× | 无损 PNG → `.cbz` | 平板阅读、追求零编码损耗 |
| `tablet-q90` | `.kfx / .epub / .mobi / .azw3 / .cbz` | 4× | WebP Q90（体积省 ~75%）→ `.cbz` | 平板批量囤书、兼顾高画质与轻体积 |
| `tablet-lossless` | `.kfx / .epub / .mobi / .azw3 / .cbz` | 4× | 逐页择小 PNG / 无损 WebP → `.cbz` | 归档级完全无损 |
| `kindle` | 仅 `.kfx` | 2× | JPEG / 实验无损 PNG → `.kfx` | 保留原 KFX 目录、页序与缩略图回写 |

---

## 开发者从源码运行

```bash
# 1. 安装依赖（Python 3.12+，NVIDIA 显卡请安装对应 CUDA 版 PyTorch）
pip install -r requirements.txt

# 2. 将模型权重放入 runtime/models/（详见 runtime/models/manifest.json）
#    - realesr-animevideov3.pth
#    - textbsr-official.pth
#    - ch_PP-OCRv4_det_infer.onnx
#    - 4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth (可选，仅 Kindle 2x 兼容档需要)

# 3. 启动 GUI 或命令行
python app/main.pyw
python app/worker.py --input "comic.epub" --profile tablet-q90 --device cuda

# 4. 清理旧版本失效缓存（先干跑预演，加 -y 执行）
python tools/clean_data.py --obsolete-cache

# 5. 运行 330 项快速回归测试（无需 GPU / 样本书）
python tests/run_all.py --fast -q
```

### 目录结构

```text
├── KFX漫画增强工具.exe     Windows 单入口启动器（缺失环境时自动引导下载）
├── app/                   核心源码（纯相对路径，模块解耦）
│   ├── gui.py / main.pyw  PySide6 主窗口、多格式拖拽与批量队列
│   ├── worker.py          独立子进程（单本 / --batch 跨书复用 / 预检 / 筛选）
│   ├── pipeline.py        三路并行编排（跨页检测预取 + 异步缓存/编码池）
│   ├── enhance.py         双通道推理（画面 SR + PP-OCRv4 + TextBSR + 形态学融合）
│   ├── bookio.py          多格式只读适配层（EPUB / MOBI / AZW3 / CBZ）
│   ├── kfxio.py           KFX 容器解析、换图、缩略图同步与结构校验
│   ├── tablet.py          平板 CBZ 顺序流式封装、像素指纹与并发校验
│   └── cache.py / config.py / queue.py / paths.py / imageutils.py / ipc.py
├── launcher/Program.cs    C# 启动器源码（tools/build_launcher.ps1 编译）
├── tools/                 自动装环境、运行时自检、旧缓存清理与 Release 打包脚本
├── tests/                 330 项自动化单元测试
└── docs/                  使用说明、模块契约、依赖许可与画质对比图
```

---

## 更多文档与许可声明

- [详细使用说明](docs/使用说明.md) ｜ [模块契约与架构](docs/模块契约.md) ｜ [第三方依赖与模型许可](docs/依赖来源.md)
- 本仓库自研源码采用 [MIT License](LICENSE)。外部模型权重与第三方库遵循各自原始协议（其中 `TextBSR` 为 CC BY-NC-SA 4.0、`MangaJaNai` 为 CC BY-NC 4.0、`kfxlib` 为 GPL v3），详见 [runtime/THIRD_PARTY.md](runtime/THIRD_PARTY.md)。
