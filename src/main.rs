//! MangaTextSR 桌面版主入口（Windows 下隐藏控制台黑框，支持把文件/文件夹拖到 exe 图标启动）。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

fn main() {
    let initial_paths: Vec<PathBuf> = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .collect();

    if let Err(e) = manga_text_sr::gui::run_gui(initial_paths) {
        eprintln!("启动桌面界面失败：{e}");
    }
}
