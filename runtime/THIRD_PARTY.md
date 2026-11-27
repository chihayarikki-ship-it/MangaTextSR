# Third-party components

- MangaJaNai model: https://github.com/the-database/MangaJaNai , official 1.0.0 release, 4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth.
- TextBSR architecture and model: https://github.com/csxmli2016/textbsr , Xiaoming Li. Architecture copied from models/TextEnhancement.py, release 0.2.0 bsrgan_text_256.pth. Upstream README states CC BY-NC-SA 4.0; setup.py also references S-Lab License 1.0. Original README included as TextBSR_README.md.
- PP-OCRv4 detector, distributed by RapidOCR: https://github.com/RapidAI/RapidOCR ; https://github.com/PaddlePaddle/PaddleOCR . RapidOCR/PaddleOCR code includes Apache 2.0 notices. Only detector is used; recognition does not rewrite the text.
- kfxlib: John Howell, 2016–2026, GPL v3. Copied from existing project src/research/kfxlib with original notices preserved.
- Python, PyTorch, torchvision, NumPy, Pillow, OpenCV, ONNX Runtime, spandrel, and remaining dependencies: original notices and package metadata included under python/Lib/site-packages and deps.

The bundled runtime is collected into this project. Processing uses no external Python executable, online inference service, Kindle Previewer or calibre installation.

## Deployment update (3.1.4)

- ONNX Runtime uses the official CPU package 1.19.2 from https://pypi.org/project/onnxruntime/1.19.2/ . The detector uses CPUExecutionProvider; PyTorch CUDA remains available for art and text enhancement.
- Wheel: `onnxruntime-1.19.2-cp312-cp312-win_amd64.whl`, 11,086,411 bytes. SHA-256 verified against PyPI: `190103273ea4507638ffc31d66a980594b237874b65379e273125150eb044857`.
- Original ONNX Runtime license and third-party notices are preserved in `python/Lib/site-packages/onnxruntime`. Total runtime footprint is now approximately 5.55 GB; the initial deployment counts below are historical.

## Deployment notes (2026-11-13)

- Everything listed above is bundled inside `runtime\`: the tool needs no user-installed Python, calibre, Kindle Previewer or online service.
- Layout: `runtime\python` = CPython 3.12.10 in embedded-style layout (20,280 files / 5,765.4 MB), `runtime\deps` = 1,593 files / 61.1 MB (1,532 files / 60.0 MB before the beautifulsoup4 addition). `runtime\python\python312._pth` adds `../deps` and `..` to `sys.path`.
- Model checksums are pinned in `app\config.py` and recorded in `runtime\models\manifest.json` + `tools\model_hashes.json`: art `eacf8210543446f3573d4ea1625f6fc11a3b2a5e18b38978873944be146417a8`, text `e09528c1b52e2b04d1e9cd421ebfdacb92b58df4ad881382388e6d57a275a8c2`, PP-OCRv4 det `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9`.
- One extra pure-Python dependency was added during deployment: beautifulsoup4 4.15.0 + soupsieve 4.1 (both MIT). Reason: `lxml 6.1.3`'s `lxml.html.soupparser` imports the legacy top-level name `BeautifulSoup`, so `import kfxlib` fails without it. Installed with `pip install --no-deps --target runtime\deps`.
- Per-component license file index: `docs\依赖来源.md` (section 6).
- Verification: `runtime\python\python.exe tools\verify_runtime.py` -> 24 checks, exit code 0.
