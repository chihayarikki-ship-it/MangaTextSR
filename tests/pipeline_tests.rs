use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
use manga_text_sr::book::BookInfo;
use manga_text_sr::cache::{self, BookCache, CacheMode};
use manga_text_sr::cbz::{self, StreamingCbzWriter};
use manga_text_sr::config::{EnhanceConfig, OutputProfile};
use manga_text_sr::pipeline::OutputPathLock;
use manga_text_sr::queue::{self, BookQueue, QueueItemStatus};
use std::fs;
use tempfile::tempdir;

#[test]
fn test_cache_roundtrip_corruption_and_prune() {
    let tmp = tempdir().unwrap();
    let cfg = EnhanceConfig::default();
    let recipe = cache::recipe_hash(&cfg);

    // 切换设备不应改变 recipe_hash
    let mut cfg_cpu = cfg.clone();
    cfg_cpu.device = manga_text_sr::config::DeviceKind::Cpu;
    assert_eq!(recipe, cache::recipe_hash(&cfg_cpu));

    let src_sha = "0123456789abcdef0123456789abcdef";
    let mut bc = BookCache::open(tmp.path(), src_sha, &recipe, CacheMode::Normal)
        .unwrap()
        .unwrap();

    // 同一目录第二次打开应被排他锁拦住
    assert!(BookCache::open(tmp.path(), src_sha, &recipe, CacheMode::Normal).is_err());

    let gray = GrayImage::from_fn(64, 80, |x, y| Luma([((x * 3 + y * 5) % 256) as u8]));
    let img = DynamicImage::ImageLuma8(gray);
    let png = cache::encode_png_bytes(&img, true).unwrap();
    let px_sha = cache::pixel_hash(&img);
    bc.save_encoded_png(0, &png, 64, 80, true, px_sha.clone(), 5, 1)
        .unwrap();
    bc.flush_meta().unwrap();

    // 正常回读
    let (loaded, meta) = bc.load_page(0).expect("缓存命中失败");
    assert_eq!(meta.regions, 5);
    assert_eq!(meta.inverted_regions, 1);
    assert_eq!(cache::pixel_hash(&loaded), px_sha);

    // 模拟单页文件损坏：自动失效返回 None
    let bad_path = bc.dir().join(&meta.file);
    fs::write(&bad_path, b"corrupted").unwrap();
    assert!(bc.load_page(0).is_none());

    // 制造一个旧版本缓存目录并测试 prune（先 dry_run，再真删）
    let old_dir = tmp.path().join("abcdef0123456789_oldrecipe0000000");
    fs::create_dir_all(&old_dir).unwrap();
    fs::write(old_dir.join("dummy.png"), vec![1u8; 4096]).unwrap();

    // 当前目录正被 bc 锁定 -> 必须跳过；旧目录被识别为可清理
    let dry = cache::prune_obsolete_cache(Some(tmp.path()), &recipe, true).unwrap();
    assert_eq!(dry.skipped_locked, 1);
    assert_eq!(dry.obsolete_dirs.len(), 1);
    assert_eq!(dry.removed_dirs, 0);
    assert!(old_dir.exists());

    drop(bc);
    let real = cache::prune_obsolete_cache(Some(tmp.path()), &recipe, false).unwrap();
    assert_eq!(real.kept_current, 1);
    assert_eq!(real.removed_dirs, 1);
    assert!(!old_dir.exists());
}

#[test]
fn test_cbz_streaming_and_verify_all_profiles() {
    let tmp = tempdir().unwrap();
    let fake_src = tmp.path().join("source.cbz");
    fs::write(&fake_src, b"dummy source bytes").unwrap();
    let src_sha = cache::sha256_file(&fake_src).unwrap();

    let gray_page = DynamicImage::ImageLuma8(GrayImage::from_fn(96, 128, |x, y| {
        Luma([if (x + y) % 7 == 0 { 20 } else { 245 }])
    }));
    let color_page = DynamicImage::ImageRgb8(RgbImage::from_fn(96, 128, |x, y| {
        Rgb([(x * 2) as u8, (y * 2) as u8, 120])
    }));
    let info = BookInfo {
        path: fake_src.clone(),
        title: "测试漫画 <Vol.1 & 特别篇>".into(),
        authors: "作者A, 作者B".into(),
        language: "zh".into(),
        reading_direction: "rtl".into(),
        format: "cbz".into(),
        pages: 2,
    };

    for profile in [
        OutputProfile::TabletBalanced,
        OutputProfile::TabletQ90,
        OutputProfile::TabletLossless,
    ] {
        let out_cbz = tmp.path().join(format!("out_{}.cbz", profile.as_str()));
        let mut writer = StreamingCbzWriter::create(&out_cbz).unwrap();
        let e1 = cbz::encode_page(&gray_page, profile, None, None).unwrap();
        let e2 = cbz::encode_page(&color_page, profile, None, None).unwrap();
        writer.write_page(1, &e1).unwrap();
        writer.write_page(2, &e2).unwrap();
        let (path, records) = writer.finish(&info, profile).unwrap();
        let rep = cbz::verify_cbz(&path, &records, &fake_src, &src_sha).unwrap();
        assert!(rep.ok);
        assert_eq!(rep.pages_checked, 2);
        assert!(rep.comic_info_ok);
        assert!(rep.source_unchanged);
        if profile != OutputProfile::TabletQ90 {
            assert_eq!(rep.pixel_hashes_checked, 2);
        }
    }
}

#[test]
fn test_queue_and_output_lock() {
    let tmp = tempdir().unwrap();
    let f1 = tmp.path().join("book1.kfx");
    let f2 = tmp.path().join("book2.epub");
    let out_self = tmp.path().join("book1_平板4倍_画面与文字增强无损.cbz");
    let txt = tmp.path().join("readme.txt");
    fs::write(&f1, b"1").unwrap();
    fs::write(&f2, b"2").unwrap();
    fs::write(&out_self, b"3").unwrap();
    fs::write(&txt, b"4").unwrap();

    let (expanded, skipped_out, _skipped_unsup) =
        queue::expand_input_paths(&[tmp.path().to_path_buf()]);
    assert_eq!(expanded.len(), 2);
    assert_eq!(skipped_out, 1);

    let mut q = BookQueue::new();
    let id1 = q.add_verified(f1.clone(), "书1".into(), "KFX".into(), 10).unwrap();
    // 重复路径被拦截
    assert!(q.add_verified(f1.clone(), "书1".into(), "KFX".into(), 10).is_none());
    let id2 = q.add_verified(f2.clone(), "书2".into(), "EPUB".into(), 20).unwrap();

    q.items[0].status = QueueItemStatus::Failed;
    q.items[1].status = QueueItemStatus::Running;
    // 运行中项不允许删除
    assert!(!q.remove_by_id(id2));
    assert_eq!(q.reset_failed_and_cancelled(), 1);
    assert_eq!(q.items[0].status, QueueItemStatus::Pending);
    assert!(q.remove_by_id(id1));

    // 输出锁防并发冲突
    let lock_target = tmp.path().join("same_out.cbz");
    let _g = OutputPathLock::acquire(&lock_target).unwrap();
    assert!(OutputPathLock::acquire(&lock_target).is_err());
}

#[test]
fn test_smart_three_level_dir_expansion() {
    let tmp = tempdir().unwrap();

    // 第 2 级：单本散图目录（>=3 张图）
    let single_vol = tmp.path().join("SingleVol");
    fs::create_dir_all(&single_vol).unwrap();
    for i in 1..=3 {
        fs::write(single_vol.join(format!("{i:03}.jpg")), b"img").unwrap();
    }
    let (res2, _, _) = queue::expand_input_paths(&[single_vol.clone()]);
    assert_eq!(res2, vec![single_vol.clone()]);

    // 第 3 级：父目录下有多个散图子卷 + 一个 CBZ 输出目录（CBZ 必须被跳过）
    let shelf = tmp.path().join("MangaShelf");
    let v1 = shelf.join("Vol01");
    let v2 = shelf.join("Vol02");
    let out_cbz_dir = shelf.join("CBZ");
    let tiny = shelf.join("OnlyTwoImgs");
    for d in [&v1, &v2, &out_cbz_dir, &tiny] {
        fs::create_dir_all(d).unwrap();
    }
    for i in 1..=3 {
        fs::write(v1.join(format!("{i}.png")), b"img").unwrap();
        fs::write(v2.join(format!("{i}.webp")), b"img").unwrap();
        fs::write(out_cbz_dir.join(format!("{i}.png")), b"img").unwrap();
    }
    fs::write(tiny.join("1.jpg"), b"img").unwrap();
    fs::write(tiny.join("2.jpg"), b"img").unwrap();

    let (res3, _, _) = queue::expand_input_paths(&[shelf]);
    assert_eq!(res3, vec![v1, v2]);
}
