//! MangaTextSR 命令行入口（纯 Rust CLI，支持单本、批量目录、模型/运行环境自检与旧缓存清理）。

use anyhow::{Result, bail};
use clap::{Parser, ValueEnum};
use manga_text_sr::book;
use manga_text_sr::cache::{self, CacheMode};
use manga_text_sr::config::{self, DeviceKind, EnhanceConfig, OutputProfile};
use manga_text_sr::enhance::Enhancer;
use manga_text_sr::paths;
use manga_text_sr::pipeline::{self, JobEvent, JobOptions};
use manga_text_sr::queue;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliProfile {
    TabletBalanced,
    TabletQ90,
    TabletLossless,
}

impl From<CliProfile> for OutputProfile {
    fn from(v: CliProfile) -> Self {
        match v {
            CliProfile::TabletBalanced => OutputProfile::TabletBalanced,
            CliProfile::TabletQ90 => OutputProfile::TabletQ90,
            CliProfile::TabletLossless => OutputProfile::TabletLossless,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDevice {
    Auto,
    Directml,
    Cuda,
    Cpu,
}

impl From<CliDevice> for DeviceKind {
    fn from(v: CliDevice) -> Self {
        match v {
            CliDevice::Auto => DeviceKind::Auto,
            CliDevice::Directml => DeviceKind::DirectMl,
            CliDevice::Cuda => DeviceKind::Cuda,
            CliDevice::Cpu => DeviceKind::Cpu,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "mangatextsr-cli",
    version = config::APP_VERSION,
    about = "MangaTextSR 纯 Rust 原生命令行工具（KFX/EPUB/MOBI/AZW3/CBZ/ZIP/散图目录 4x 画面×文字双通道增强）"
)]
struct Args {
    /// 输入单本源书或目录（可多次指定）
    #[arg(short, long)]
    input: Vec<PathBuf>,

    /// 显式指定单本输出路径（仅单本时有效）
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// 统一输出目录（默认输出到原书同级 CBZ 目录）
    #[arg(long)]
    output_dir: Option<PathBuf>,

    /// 输出画质档位
    #[arg(long, value_enum, default_value_t = CliProfile::TabletBalanced)]
    profile: CliProfile,

    /// 推理设备
    #[arg(long, value_enum, default_value_t = CliDevice::Auto)]
    device: CliDevice,

    /// 允许覆盖已存在的目标 CBZ
    #[arg(long)]
    force: bool,

    /// 忽略已有缓存并重算覆盖
    #[arg(long)]
    rebuild_cache: bool,

    /// 完全禁用断点缓存
    #[arg(long)]
    no_cache: bool,

    /// 清理非当前配方的旧版本缓存
    #[arg(long)]
    clean_obsolete_cache: bool,

    /// 仅预览不实际删除（配合 --clean-obsolete-cache）
    #[arg(long)]
    dry_run: bool,

    /// 自检模型文件 SHA-256 与 ONNX Runtime 显卡推理状态
    #[arg(long)]
    verify_runtime: bool,
}

fn verify_runtime(device: DeviceKind) -> Result<()> {
    println!("=== {} v{} 运行环境自检 ===", config::APP_NAME, config::APP_VERSION);
    let mdir = paths::models_dir();
    println!("模型目录：{}", mdir.display());
    for (file, expected) in [
        (config::ART_MODEL_FILE, config::ART_MODEL_SHA256),
        (config::TEXT_MODEL_FILE, config::TEXT_MODEL_SHA256),
        (config::DET_MODEL_FILE, config::DET_MODEL_SHA256),
    ] {
        let p = mdir.join(file);
        if !p.is_file() {
            bail!("缺失模型文件：{}", p.display());
        }
        let got = cache::sha256_file(&p)?;
        if got != expected {
            bail!("模型校验失败：{file}\n  期望: {expected}\n  实际: {got}");
        }
        let mb = std::fs::metadata(&p)?.len() as f64 / (1024.0 * 1024.0);
        println!("  [OK] {file} ({mb:.2} MB, SHA-256 匹配)");
    }

    let mut cfg = EnhanceConfig::default();
    cfg.device = device;
    let enh = Enhancer::new(cfg)?;
    println!("  [OK] ONNX Runtime 推理会话就绪，当前后端：{}", enh.device_label);
    println!("全部检查通过！");
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();

    if args.verify_runtime {
        return verify_runtime(args.device.into());
    }

    if args.clean_obsolete_cache {
        let recipe = cache::recipe_hash(&EnhanceConfig::default());
        let rep = cache::prune_obsolete_cache(None, &recipe, args.dry_run)?;
        let mb = rep.total_bytes as f64 / (1024.0 * 1024.0);
        if args.dry_run {
            println!(
                "[预览] 发现 {} 个旧缓存目录（{:.2} MB），保留当前配方 {} 个，跳过锁定 {} 个",
                rep.obsolete_dirs.len(),
                mb,
                rep.kept_current,
                rep.skipped_locked
            );
        } else {
            println!(
                "已清理 {} 个旧缓存目录，释放 {:.2} MB（保留当前 {} 个，跳过锁定 {} 个）",
                rep.removed_dirs, mb, rep.kept_current, rep.skipped_locked
            );
        }
        return Ok(());
    }

    if args.input.is_empty() {
        bail!("请通过 --input <文件或目录> 指定待增强漫画，或运行 --verify-runtime / --clean-obsolete-cache");
    }

    let (expanded, skipped_out, skipped_unsup) = queue::expand_input_paths(&args.input);
    if skipped_out > 0 {
        println!("已跳过 {skipped_out} 个自产输出文件");
    }
    if skipped_unsup > 0 {
        println!("已跳过 {skipped_unsup} 个不支持格式的文件");
    }
    if expanded.is_empty() {
        bail!("未找到任何支持的漫画源书（kfx / epub / mobi / azw3 / cbz / zip 或散图文件夹）");
    }
    if args.output.is_some() && expanded.len() > 1 {
        bail!("--output 仅适用于单本输入，多本请使用 --output-dir");
    }

    let mut valid_books = Vec::new();
    for p in expanded {
        match book::open_book(&p, true, true) {
            Ok(b) => {
                println!(
                    "[就绪] 《{}》({}, {} 页) <- {}",
                    b.info().title,
                    b.info().format.to_ascii_uppercase(),
                    b.info().pages,
                    p.display()
                );
                valid_books.push(p);
            }
            Err(e) => {
                eprintln!("[跳过] {}：{e}", p.display());
            }
        }
    }
    if valid_books.is_empty() {
        bail!("所有输入均非可增强的固定版式漫画");
    }

    let mut cfg = EnhanceConfig::default();
    cfg.device = args.device.into();
    let mut enhancer = Enhancer::new(cfg)?;
    println!(
        "=== 引擎已就绪：后端={} | 档位={} ===",
        enhancer.device_label,
        OutputProfile::from(args.profile).as_str()
    );

    let cache_mode = if args.no_cache {
        CacheMode::Disabled
    } else if args.rebuild_cache {
        CacheMode::Rebuild
    } else {
        CacheMode::Normal
    };

    let opts = JobOptions {
        output_dir: args.output_dir,
        output_path: args.output,
        profile: args.profile.into(),
        cache_mode,
        force_overwrite: args.force,
        cache_root: None,
    };
    let cancel = Arc::new(AtomicBool::new(false));

    let mut ok_cnt = 0usize;
    let mut fail_cnt = 0usize;
    for (idx, src) in valid_books.iter().enumerate() {
        let mut emit = |ev: JobEvent| match ev {
            JobEvent::PageProgress {
                page,
                total,
                cached,
                regions,
                inverted,
                eta_s,
                ..
            } => {
                if page == 1 || page % 5 == 0 || page == total {
                    let tag = if cached { "缓存" } else { "新算" };
                    println!(
                        "  [{page:>3}/{total}] {tag} | 文字={regions:>2} (反色={inverted}) | ETA={eta_s:.1}s"
                    );
                }
            }
            JobEvent::Verifying { total, .. } => {
                println!("  正在并行回读校验全部 {total} 页与原书完整性…");
            }
            JobEvent::Log(msg) => println!("{msg}"),
            _ => {}
        };
        match pipeline::run_book(src, &mut enhancer, &opts, &cancel, (idx + 1) as u64, &mut emit) {
            Ok(_) => ok_cnt += 1,
            Err(e) => {
                fail_cnt += 1;
                eprintln!("❌ 失败（{}）：{e}", src.display());
            }
        }
    }

    println!("=== 全部完成：成功 {ok_cnt} 本，失败 {fail_cnt} 本 ===");
    if fail_cnt > 0 {
        bail!("有 {fail_cnt} 本书处理失败");
    }
    Ok(())
}
