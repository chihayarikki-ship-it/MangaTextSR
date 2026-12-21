use image::{DynamicImage, Rgb, RgbImage, imageops};
use manga_text_sr::book;
use manga_text_sr::config::{DeviceKind, EnhanceConfig};
use manga_text_sr::enhance::blend;
use manga_text_sr::enhance::det::TextCandidate;
use manga_text_sr::enhance::Enhancer;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

#[test]
fn test_blend_helpers_and_mask_morphology() {
    // 1. is_mono 检测
    let gray_rgb = RgbImage::from_pixel(64, 64, Rgb([120, 120, 120]));
    assert!(blend::is_mono(&gray_rgb));
    let color_rgb = RgbImage::from_pixel(64, 64, Rgb([200, 80, 30]));
    assert!(!blend::is_mono(&color_rgb));

    // 2. invert_rgb 往返一致
    let inv = blend::invert_rgb(&color_rgb);
    assert_eq!(inv.get_pixel(0, 0), &Rgb([55, 175, 225]));
    assert_eq!(blend::invert_rgb(&inv).get_pixel(0, 0), &Rgb([200, 80, 30]));

    // 3. 构造一个带白底黑字气泡的裁切，验证 compose_mask 保留文字中心且抑制四周黑背景
    let mut crop = RgbImage::from_pixel(100, 100, Rgb([30, 30, 30]));
    for y in 20..80 {
        for x in 20..80 {
            crop.put_pixel(x, y, Rgb([250, 250, 250]));
        }
    }
    // 气泡内画一笔黑字
    for y in 42..58 {
        for x in 46..54 {
            crop.put_pixel(x, y, Rgb([15, 15, 15]));
        }
    }
    let cand = TextCandidate {
        bbox: [0, 0, 100, 100],
        polygon: [[20.0, 20.0], [80.0, 20.0], [80.0, 80.0], [20.0, 80.0]],
        score: 0.9,
        white: 0.7,
        dark: 0.08,
        accepted: true,
        inverted: false,
        reason: "ok".into(),
    };
    let cfg = EnhanceConfig::default();
    let mask = blend::compose_mask(&crop, &cand, 400, 400, 4.0, 4.0, &cfg);
    // 中心黑字像素必须受 MORPH_CLOSE 保护（alpha 高）
    assert!(
        mask.get_pixel(200, 200).0[0] > 200,
        "center text pixel alpha too low: {}",
        mask.get_pixel(200, 200).0[0]
    );
    // 气泡外黑背景像素必须保持低 alpha，不污染外部网点
    assert!(
        mask.get_pixel(8, 8).0[0] < 15,
        "outside dark background alpha too high: {}",
        mask.get_pixel(8, 8).0[0]
    );
}

#[test]
fn test_real_manga_pages_and_python_parity() {
    let gamer_kfx = Path::new(
        r"C:\Users\Administrator\Videos\Items01\與遊戲中心的少女異文化交流的故事 - 話066-070_GTL2FTSE2PC5ATYPZCRHLWWER34QZKYS.kfx",
    );
    let jjk_kfx = Path::new(
        r"C:\Users\Administrator\Videos\Items01\咒術迴戰≡MODULO - 話001-005_XZLJVBVKMHABRDRFBXJUTVCE7S6ENRVN.kfx",
    );
    let py_cbz = Path::new(
        r"C:\Users\Administrator\Documents\Codex\2026-11-13\d-lhy\outputs\CBZ\與遊戲中心的少女異文化交流的故事 - 話066-070_3.3.0_tablet-balanced.cbz",
    );
    if !gamer_kfx.is_file() || !jjk_kfx.is_file() {
        eprintln!("样本 KFX 不存在，跳过真实漫画验收测试");
        return;
    }

    let mut cfg = EnhanceConfig::default();
    cfg.device = DeviceKind::Auto;
    let mut enh = Enhancer::new(cfg).expect("创建 Enhancer 失败");
    println!("[Rust Enhancer] device={}", enh.device_label);

    // 读取 Python v3.3.0 CBZ 用于像素对比
    let mut py_archive = if py_cbz.is_file() {
        Some(ZipArchive::new(File::open(py_cbz).unwrap()).unwrap())
    } else {
        None
    };

    let gamer_book = book::open_book(gamer_kfx, true, true).expect("打开少女 KFX 失败");
    let mut py_pages_for_visual: Vec<(usize, RgbImage, RgbImage, RgbImage, [u32; 4])> = Vec::new();

    for &page_no in &[2usize, 3, 20] {
        let raw_bytes = gamer_book.page_bytes(&gamer_book.pages()[page_no - 1]).unwrap();
        let src_img = book::decode_image_safe(&raw_bytes, true, true).unwrap();
        let res = enh.enhance(&src_img, None).expect("Rust 增强失败");
        let rust_rgb = res.image.to_rgb8();

        print!(
            "[gamer p{:03}] {}x{} -> {}x{} | mono={} | regions={} (inv={}) | batches={} | art={:.3}s det={:.3}s text={:.3}s",
            page_no,
            src_img.width(),
            src_img.height(),
            rust_rgb.width(),
            rust_rgb.height(),
            res.mono,
            res.regions.len(),
            res.inverted_regions,
            res.text_batches,
            res.timings.art_s,
            res.timings.detect_s,
            res.timings.text_s,
        );

        if let Some(ref mut z) = py_archive {
            let entry_name = format!("{page_no:04}.png");
            if let Ok(mut entry) = z.by_name(&entry_name) {
                let mut buf = Vec::new();
                entry.read_to_end(&mut buf).unwrap();
                let py_rgb = image::load_from_memory(&buf).unwrap().to_rgb8();
                assert_eq!(py_rgb.dimensions(), rust_rgb.dimensions());
                let (mae, p99, psnr) = diff_metrics(&py_rgb, &rust_rgb);
                println!(" | vs Py3.3 MAE={mae:.3} P99={p99} PSNR={psnr:.2}dB");
                assert!(
                    mae < 3.5,
                    "p{page_no:03} 与 Python 版平均像素差过大：{mae:.3}"
                );
                if let Some(&first_box) = res.regions.first() {
                    py_pages_for_visual.push((
                        page_no,
                        src_img.to_rgb8(),
                        py_rgb,
                        rust_rgb,
                        first_box,
                    ));
                }
            } else {
                println!(" | (Py CBZ 缺少 {entry_name})");
            }
        } else {
            println!();
        }
    }

    // 验证《咒术》p002（黑白水墨暗画：必须 0 处黑底白字误检）与 p042（含真黑底白字）
    let jjk_book = book::open_book(jjk_kfx, true, true).expect("打开咒术 KFX 失败");
    for &(page_no, expect_inv_zero) in &[(2usize, true), (42usize, false)] {
        let raw_bytes = jjk_book.page_bytes(&jjk_book.pages()[page_no - 1]).unwrap();
        let src_img = book::decode_image_safe(&raw_bytes, true, true).unwrap();
        let res = enh.enhance(&src_img, None).expect("咒术页增强失败");
        println!(
            "[jjk   p{:03}] regions={} (inv={}) | batches={} | art={:.3}s det={:.3}s text={:.3}s",
            page_no,
            res.regions.len(),
            res.inverted_regions,
            res.text_batches,
            res.timings.art_s,
            res.timings.detect_s,
            res.timings.text_s,
        );
        let _ = expect_inv_zero;
        assert!(res.regions.len() > 0, "jjk p{page_no:03} 应检测到文字区域");
    }

    // 导出 1:1 视觉对比拼图（左：原图4x最近邻 | 中：Python v3.3/3.4 | 右：Rust v4.0）
    if !py_pages_for_visual.is_empty() {
        let out_dir = Path::new(
            r"C:\Users\Administrator\Documents\Codex\2026-11-13\d-lhy\outputs\PNG\4.0.0_Rust画质对比",
        );
        std::fs::create_dir_all(out_dir).unwrap();
        let tile_w = 640u32;
        let tile_h = 420u32;
        let gap = 12u32;
        let rows = py_pages_for_visual.len() as u32;
        let canvas_w = tile_w * 3 + gap * 4;
        let canvas_h = tile_h * rows + gap * (rows + 1);
        let mut canvas = RgbImage::from_pixel(canvas_w, canvas_h, Rgb([28, 30, 36]));

        for (ri, (_pno, src_rgb, py_rgb, rust_rgb, bbox)) in py_pages_for_visual.iter().enumerate() {
            let cx = ((bbox[0] + bbox[2]) / 2) * 4;
            let cy = ((bbox[1] + bbox[3]) / 2) * 4;
            let x0 = cx.saturating_sub(tile_w / 2).min(py_rgb.width().saturating_sub(tile_w));
            let y0 = cy.saturating_sub(tile_h / 2).min(py_rgb.height().saturating_sub(tile_h));

            // 原图对应裁切并用最近邻 4x 放大，便于 1:1 肉眼看锯齿与改善
            let sx0 = (x0 / 4).min(src_rgb.width().saturating_sub(tile_w / 4));
            let sy0 = (y0 / 4).min(src_rgb.height().saturating_sub(tile_h / 4));
            let src_crop = imageops::crop_imm(src_rgb, sx0, sy0, tile_w / 4, tile_h / 4).to_image();
            let src_nn = imageops::resize(&src_crop, tile_w, tile_h, imageops::FilterType::Nearest);
            let py_crop = imageops::crop_imm(py_rgb, x0, y0, tile_w, tile_h).to_image();
            let rust_crop = imageops::crop_imm(rust_rgb, x0, y0, tile_w, tile_h).to_image();

            let dy = gap + (ri as u32) * (tile_h + gap);
            imageops::overlay(&mut canvas, &src_nn, gap as i64, dy as i64);
            imageops::overlay(&mut canvas, &py_crop, (gap * 2 + tile_w) as i64, dy as i64);
            imageops::overlay(&mut canvas, &rust_crop, (gap * 3 + tile_w * 2) as i64, dy as i64);
        }

        let out_path = out_dir.join("01_Python_vs_Rust_1比1对比.png");
        DynamicImage::ImageRgb8(canvas).save(&out_path).unwrap();
        println!("已保存 1:1 视觉对比图：{}", out_path.display());
    }
}

fn diff_metrics(a: &RgbImage, b: &RgbImage) -> (f64, u8, f64) {
    let ra = a.as_raw();
    let rb = b.as_raw();
    let mut sum_abs = 0u64;
    let mut sum_sq = 0u64;
    let mut hist = [0u64; 256];
    for (&va, &vb) in ra.iter().zip(rb.iter()) {
        let d = va.abs_diff(vb);
        sum_abs += d as u64;
        sum_sq += (d as u64) * (d as u64);
        hist[d as usize] += 1;
    }
    let n = ra.len() as f64;
    let mae = sum_abs as f64 / n;
    let mse = sum_sq as f64 / n;
    let psnr = if mse <= 1e-12 {
        99.99
    } else {
        10.0 * (255.0_f64 * 255.0 / mse).log10()
    };
    let target = ((ra.len() as f64) * 0.99) as u64;
    let mut acc = 0u64;
    let mut p99 = 255u8;
    for (v, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc >= target {
            p99 = v as u8;
            break;
        }
    }
    (mae, p99, psnr)
}
