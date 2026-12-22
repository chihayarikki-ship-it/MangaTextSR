use image::{ImageFormat, Rgb, RgbImage};
use manga_text_sr::book::{ClassifyKind, classify_input, open_book};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Cursor, Write};
use std::path::Path;
use tempfile::tempdir;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

fn make_png(w: u32, h: u32, color: [u8; 3]) -> Vec<u8> {
    let img = RgbImage::from_pixel(w, h, Rgb(color));
    let mut cur = Cursor::new(Vec::new());
    img.write_to(&mut cur, ImageFormat::Png).unwrap();
    cur.into_inner()
}

#[test]
fn test_epub_comic_and_reflowable_and_drm() {
    let dir = tempdir().unwrap();
    let p1 = make_png(40, 60, [220, 20, 20]);
    let p2 = make_png(44, 60, [20, 220, 20]);

    let epub_path = dir.path().join("manga.epub");
    {
        let f = std::fs::File::create(&epub_path).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = SimpleFileOptions::default();
        z.start_file("META-INF/container.xml", opts).unwrap();
        z.write_all(br#"<?xml version="1.0"?><container version="1.0"><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#).unwrap();
        z.start_file("OEBPS/images/01.png", opts).unwrap();
        z.write_all(&p1).unwrap();
        z.start_file("OEBPS/images/02.png", opts).unwrap();
        z.write_all(&p2).unwrap();
        z.start_file("OEBPS/text/p1.xhtml", opts).unwrap();
        z.write_all(br#"<html><body><img src="../images/01.png"/></body></html>"#).unwrap();
        z.start_file("OEBPS/text/p2.xhtml", opts).unwrap();
        z.write_all(br#"<html><body><svg><image xlink:href="../images/02.png"/></svg></body></html>"#).unwrap();
        z.start_file("OEBPS/content.opf", opts).unwrap();
        z.write_all(
            r#"<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Rust测试EPUB</dc:title><dc:creator>作者A</dc:creator><dc:language>ja</dc:language>
    <meta property="rendition:layout">pre-paginated</meta>
  </metadata>
  <manifest>
    <item id="p1" href="text/p1.xhtml" media-type="application/xhtml+xml"/>
    <item id="p2" href="text/p2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine page-progression-direction="rtl"><itemref idref="p1"/><itemref idref="p2"/></spine>
</package>"#
                .as_bytes(),
        )
        .unwrap();
        z.finish().unwrap();
    }

    assert_eq!(classify_input(&epub_path), ClassifyKind::Comic(2));
    let book = open_book(&epub_path, true, true).unwrap();
    assert_eq!(book.info().title, "Rust测试EPUB");
    assert_eq!(book.info().authors, "作者A");
    assert_eq!(book.info().reading_direction, "rtl");
    assert_eq!(book.pages()[0].size, (40, 60));
    assert_eq!(book.pages()[1].size, (44, 60));
    assert_eq!(book.page_bytes(&book.pages()[0]).unwrap(), p1);
}

#[test]
fn test_cbz_natural_sort_and_comicinfo() {
    let dir = tempdir().unwrap();
    let cbz_path = dir.path().join("vol1.cbz");
    {
        let f = std::fs::File::create(&cbz_path).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = SimpleFileOptions::default();
        z.start_file("ComicInfo.xml", opts).unwrap();
        z.write_all(b"<ComicInfo><Title>CBZComic</Title><Writer>ArtistB</Writer><Manga>YesAndRightToLeft</Manga></ComicInfo>").unwrap();
        z.start_file("__MACOSX/._ghost.png", opts).unwrap();
        z.write_all(b"junk").unwrap();
        z.start_file("page10.png", opts).unwrap();
        z.write_all(&make_png(34, 40, [3, 3, 3])).unwrap();
        z.start_file("page2.png", opts).unwrap();
        z.write_all(&make_png(32, 40, [2, 2, 2])).unwrap();
        z.start_file("page1.png", opts).unwrap();
        z.write_all(&make_png(30, 40, [1, 1, 1])).unwrap();
        z.finish().unwrap();
    }
    let book = open_book(&cbz_path, true, true).unwrap();
    assert_eq!(book.info().title, "CBZComic");
    assert_eq!(book.info().reading_direction, "rtl");
    let sizes: Vec<(u32, u32)> = book.pages().iter().map(|p| p.size).collect();
    assert_eq!(sizes, vec![(30, 40), (32, 40), (34, 40)]);
}

#[test]
fn test_mobi_cres_and_html_order() {
    let dir = tempdir().unwrap();
    let img0 = make_png(40, 50, [10, 10, 200]);
    let mut img1 = b"CRES\0\0\0\0\0\0\0\0".to_vec();
    img1.extend_from_slice(&make_png(42, 52, [200, 10, 10]));
    let thumb = make_png(16, 16, [99, 99, 99]);

    let html = br#"<html><body><img recindex="00002"/><img recindex="00001"/></body></html>"#;
    let mut exth_body = Vec::new();
    let entries: &[(u32, &[u8])] = &[
        (100, "漫画家C".as_bytes()),
        (503, "Rust测试MOBI".as_bytes()),
        (524, b"zh"),
        (527, b"rtl"),
        (531, b"true"),
        (202, &2u32.to_be_bytes()),
    ];
    for (t, v) in entries {
        exth_body.extend_from_slice(&t.to_be_bytes());
        exth_body.extend_from_slice(&((8 + v.len()) as u32).to_be_bytes());
        exth_body.extend_from_slice(v);
    }
    let mut exth = b"EXTH".to_vec();
    exth.extend_from_slice(&((12 + exth_body.len()) as u32).to_be_bytes());
    exth.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    exth.extend_from_slice(&exth_body);

    let mut rec0 = Vec::new();
    rec0.extend_from_slice(&1u16.to_be_bytes()); // compression=1
    rec0.extend_from_slice(&0u16.to_be_bytes());
    rec0.extend_from_slice(&(html.len() as u32).to_be_bytes());
    rec0.extend_from_slice(&1u16.to_be_bytes()); // 1 text record
    rec0.extend_from_slice(&4096u16.to_be_bytes());
    rec0.extend_from_slice(&0u16.to_be_bytes()); // encryption=0
    rec0.extend_from_slice(&0u16.to_be_bytes());
    let mut mobi_hdr = vec![0u8; 232];
    mobi_hdr[0..4].copy_from_slice(b"MOBI");
    mobi_hdr[4..8].copy_from_slice(&232u32.to_be_bytes());
    mobi_hdr[12..16].copy_from_slice(&65001u32.to_be_bytes());
    mobi_hdr[92..96].copy_from_slice(&2u32.to_be_bytes()); // first_image=2
    mobi_hdr[112..116].copy_from_slice(&0x40u32.to_be_bytes()); // EXTH flag
    rec0.extend_from_slice(&mobi_hdr);
    rec0.extend_from_slice(&exth);

    let records: Vec<&[u8]> = vec![&rec0, html, &img0, &img1, &thumb];
    let mut pdb = vec![0u8; 78];
    pdb[60..64].copy_from_slice(b"BOOK");
    pdb[64..68].copy_from_slice(b"MOBI");
    pdb[76..78].copy_from_slice(&(records.len() as u16).to_be_bytes());

    let mut off = 78 + records.len() * 8 + 2;
    for (i, r) in records.iter().enumerate() {
        pdb.extend_from_slice(&(off as u32).to_be_bytes());
        pdb.push(0);
        pdb.extend_from_slice(&(i as u32).to_be_bytes()[1..4]);
        off += r.len();
    }
    pdb.extend_from_slice(&[0, 0]);
    for r in records {
        pdb.extend_from_slice(r);
    }

    let mobi_path = dir.path().join("test.azw3");
    std::fs::write(&mobi_path, pdb).unwrap();

    let book = open_book(&mobi_path, true, true).unwrap();
    assert_eq!(book.info().title, "Rust测试MOBI");
    assert_eq!(book.info().authors, "漫画家C");
    assert_eq!(book.info().reading_direction, "rtl");
    assert_eq!(book.pages().len(), 2);
    assert_eq!(book.pages()[0].size, (42, 52));
    assert_eq!(book.pages()[1].size, (40, 50));
}

#[test]
fn test_real_kfx_books_if_present() {
    let cases = [
        (
            r"C:\Users\Administrator\Videos\Items01\與遊戲中心的少女異文化交流的故事 - 話066-070_GTL2FTSE2PC5ATYPZCRHLWWER34QZKYS.kfx",
            64usize,
            "安原宏和",
        ),
        (
            r"C:\Users\Administrator\Videos\Items01\望愛前輩是朋友 - 話046-050_IIDBKOXUFWRLUZXF55GFFKTFJOK3HAHZ.kfx",
            95usize,
            "あきやまえんま",
        ),
        (
            r"C:\Users\Administrator\Videos\Items01\咒術迴戰≡MODULO - 話001-005_XZLJVBVKMHABRDRFBXJUTVCE7S6ENRVN.kfx",
            136usize,
            "芥見下々",
        ),
    ];
    for (p, expect_pages, expect_author_substr) in cases {
        let path = Path::new(p);
        if !path.is_file() {
            continue;
        }
        let t0 = std::time::Instant::now();
        let book = open_book(path, true, true).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[RUST KFX] {} -> pages={} title={:?} authors={:?} opened in {:.1}ms",
            path.file_name().unwrap().to_string_lossy(),
            book.info().pages,
            book.info().title,
            book.info().authors,
            ms
        );
        assert_eq!(book.info().pages, expect_pages);
        assert!(book.info().authors.contains(expect_author_substr));
        // Compute aggregate SHA-256 of all pages in order
        let mut h = Sha256::new();
        for page in book.pages() {
            let bytes = book.page_bytes(page).unwrap();
            h.update(&bytes);
        }
        println!("  all_pages_sha256={}", hex::encode(h.finalize()));
    }
}

#[test]
fn test_dir_book_and_zip_manga() {
    let dir = tempdir().unwrap();

    // 1. 散图文件夹（自然排序 1, 2, 10 + 跳过隐藏文件 + ComicInfo.xml 继承）
    let manga_dir = dir.path().join("Vol01_散图测试");
    std::fs::create_dir_all(&manga_dir).unwrap();
    let img1 = make_png(80, 120, [250, 250, 250]);
    let img2 = make_png(80, 120, [200, 200, 200]);
    let img10 = make_png(80, 120, [150, 150, 150]);
    std::fs::write(manga_dir.join("10.png"), &img10).unwrap();
    std::fs::write(manga_dir.join("1.png"), &img1).unwrap();
    std::fs::write(manga_dir.join("2.png"), &img2).unwrap();
    std::fs::write(manga_dir.join(".hidden.png"), &img1).unwrap();
    std::fs::write(
        manga_dir.join("ComicInfo.xml"),
        "<ComicInfo><Title>散图漫画第一卷</Title><Writer>作者X</Writer><Manga>YesAndRightToLeft</Manga></ComicInfo>",
    )
    .unwrap();

    let book = open_book(&manga_dir, true, true).unwrap();
    assert_eq!(book.info().format, "dir");
    assert_eq!(book.info().title, "散图漫画第一卷");
    assert_eq!(book.info().authors, "作者X");
    assert_eq!(book.info().reading_direction, "rtl");
    assert_eq!(book.pages().len(), 3);
    assert_eq!(book.pages()[0].location, "1.png");
    assert_eq!(book.pages()[1].location, "2.png");
    assert_eq!(book.pages()[2].location, "10.png");

    // 2. .zip 漫画归档正常识别
    let zip_path = dir.path().join("sample_manga.zip");
    {
        let f = File::create(&zip_path).unwrap();
        let mut z = ZipWriter::new(f);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        z.start_file("002.png", opts).unwrap();
        z.write_all(&img2).unwrap();
        z.start_file("001.png", opts).unwrap();
        z.write_all(&img1).unwrap();
        z.finish().unwrap();
    }
    let zbook = open_book(&zip_path, true, true).unwrap();
    assert_eq!(zbook.info().format, "zip");
    assert_eq!(zbook.pages().len(), 2);
    assert_eq!(zbook.pages()[0].location, "001.png");

    // 3. 非漫画纯文本 .zip 必须被拦截
    let bad_zip = dir.path().join("not_a_manga.zip");
    {
        let f = File::create(&bad_zip).unwrap();
        let mut z = ZipWriter::new(f);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        z.start_file("readme.txt", opts).unwrap();
        z.write_all(b"hello").unwrap();
        z.finish().unwrap();
    }
    assert!(open_book(&bad_zip, true, true).is_err());
}
