# -*- coding: utf-8 -*-
"""
kpf2kfx.py -- 独立的 KPF / KPF-ZIP -> KFX 转换器（零 calibre 依赖）

内核来自 jhowell 的 KFX Output 插件（GPL v3, Copyright 2016-2026 John Howell），
本项目只保留 KPF -> KFX 所需的那部分 kfxlib，并用轻量桩替换 calibre 专有模块，
因此不需要安装 calibre 本体。

用法：
    python kpf2kfx.py book.kpf                    -> book.kfx
    python kpf2kfx.py book.kpf -o out.kfx
    python kpf2kfx.py book.kpf --book             -> 生成 EBOK 而不是 PDOC
    python kpf2kfx.py book.kpf --pages 0          -> 自动生成估算页码
    python kpf2kfx.py book.kpf -v                 -> 打印详细日志

环境变量：
    KFXTOOL_UTF8=1   强制以 UTF-8 输出（供上层程序按 UTF-8 解码）
"""

import argparse
import locale
import logging
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


# ---------------------------------------------------------------- 输出编码

def setup_output():
    """Windows 中文控制台是 GBK，Python 默认 UTF-8，必须对齐才不会乱码。"""
    if os.environ.get("KFXTOOL_UTF8"):
        enc = "utf-8"
    else:
        try:
            enc = locale.getpreferredencoding(False) or "utf-8"
        except Exception:
            enc = "utf-8"
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding=enc, errors="replace")
        except Exception:
            pass


# ---------------------------------------------------------------- calibre 桩

def install_calibre_stub():
    """
    kfxlib 在少数几处 import calibre（都在 try/except ImportError 里），
    只有 generate_kpf_common.py 的 tweaks 是裸 import，而它只用于读
    Kindle Previewer 路径 —— KPF -> KFX 这条路上根本不会被加载。
    这里仍然装一套最小桩，保证任何间接引用都能安全通过。
    """
    if "calibre" in sys.modules:
        return

    class _Tweaks(dict):
        def get(self, key, default=None):
            return dict.get(self, key, default)

    calibre = types.ModuleType("calibre")
    calibre.__path__ = []          # 标记为包，避免 import 时抛别的异常

    utils = types.ModuleType("calibre.utils")
    utils.__path__ = []

    config_base = types.ModuleType("calibre.utils.config_base")
    config_base.tweaks = _Tweaks()

    constants = types.ModuleType("calibre.constants")
    constants.numeric_version = (9, 16, 0)

    # calibre.utils.soupparser：calibre 用自研版本替代 lxml.html.soupparser，
    # 因为后者依赖已废弃的 BeautifulSoup3。kfxlib 只在「字典书」分支用到它，
    # 普通小说走不到，这里给一个基于 lxml 的最小实现兜底。
    soupparser = types.ModuleType("calibre.utils.soupparser")

    def _soup_fromstring(data, *args, **kwargs):
        from lxml import etree as _etree
        parser = _etree.HTMLParser(encoding="utf-8")
        return _etree.fromstring(data, parser=parser)

    soupparser.fromstring = _soup_fromstring
    utils.soupparser = soupparser

    utils.config_base = config_base
    calibre.utils = utils
    calibre.constants = constants

    sys.modules.update({
        "calibre": calibre,
        "calibre.utils": utils,
        "calibre.utils.config_base": config_base,
        "calibre.utils.soupparser": soupparser,
        "calibre.constants": constants,
    })


# ---------------------------------------------------------------- 转换核心

def convert(kpf_path, out_path, cde_type="PDOC", pages=-1, asin=None, verbose=False):
    """把 KPF / kfx-zip 重新打包成可侧载的 KFX。返回 (ok, message)。"""
    from kfxlib import YJ_Book, YJ_Metadata, file_write_binary, set_logger, JobLog

    logger = logging.getLogger("kfxtool")
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    log = JobLog(logger)
    set_logger(log)

    try:
        md = YJ_Metadata(replace_existing_authors_with_sort=True)
        if cde_type == "EBOK":
            md.asin = asin or True
            md.cde_content_type = "EBOK"
        else:
            md.asin = True
            md.cde_content_type = "PDOC"

        book = YJ_Book(kpf_path)
        book.decode_book(set_metadata=md, set_approximate_pages=pages)
        kfx_data = book.convert_to_single_kfx()
    except Exception as exc:                      # noqa: BLE001
        set_logger()
        import traceback
        return False, "转换异常: %s\n%s" % (exc, traceback.format_exc())
    finally:
        set_logger()

    if not kfx_data:
        detail = "\n".join(log.errors) if log.errors else "未知原因"
        return False, detail

    file_write_binary(out_path, kfx_data)
    return True, ""


def main(argv=None):
    setup_output()
    install_calibre_stub()

    parser = argparse.ArgumentParser(
        prog="kpf2kfx",
        description="KPF / KPF-ZIP -> KFX（独立版，基于 KFX Output 插件内核）")
    parser.add_argument("infile", help="输入文件（.kpf 或 .kfx-zip）")
    parser.add_argument("-o", "--output", help="输出 .kfx 路径（默认与输入同目录同名）")
    parser.add_argument("-b", "--book", action="store_true",
                        help="生成 EBOK（图书）而不是默认的 PDOC（个人文档）")
    parser.add_argument("-a", "--asin", help="指定 EBOK 使用的 ASIN")
    parser.add_argument("-p", "--pages", type=int, default=-1,
                        help="缺失时生成 n 个估算页码（0 = 自动）")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出详细日志")
    args = parser.parse_args(argv)

    infile = os.path.abspath(args.infile)
    if not os.path.isfile(infile):
        print("[错误] 输入文件不存在: %s" % infile)
        return 2

    ext = os.path.splitext(infile)[1].lower()
    if ext not in (".kpf", ".kfx-zip"):
        print("[错误] 目前只支持 .kpf / .kfx-zip 输入，收到: %s" % ext)
        return 2

    if args.output:
        outfile = os.path.abspath(args.output)
    else:
        outfile = os.path.splitext(infile)[0] + ".kfx"

    ok, msg = convert(
        infile, outfile,
        cde_type="EBOK" if args.book else "PDOC",
        pages=args.pages,
        asin=args.asin,
        verbose=args.verbose,
    )

    if ok:
        size = os.path.getsize(outfile)
        print("[完成] %s  (%.1f MB)" % (os.path.basename(outfile), size / 1048576.0))
        return 0

    print("[失败] %s" % msg)
    return 1


if __name__ == "__main__":
    sys.exit(main())
