//! 多本漫画任务队列管理（路径规范化去重、目录本层展开、自产输出拦截、失败重置）。

use crate::paths;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueItemStatus {
    Pending,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl QueueItemStatus {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Pending => "等待中",
            Self::Running => "增强中",
            Self::Done => "已完成",
            Self::Failed => "失败",
            Self::Cancelled => "已取消",
        }
    }
}

#[derive(Debug, Clone)]
pub struct QueueItem {
    pub id: u64,
    pub source: PathBuf,
    pub title: String,
    pub format: String,
    pub pages: usize,
    pub status: QueueItemStatus,
    pub output: Option<PathBuf>,
    pub elapsed_s: f64,
    pub regions_total: usize,
    pub inverted_total: usize,
    pub cached_pages: usize,
    pub error: Option<String>,
}

#[derive(Debug, Default)]
pub struct AddPathsSummary {
    pub added: Vec<PathBuf>,
    pub skipped_duplicates: usize,
    pub skipped_outputs: usize,
    pub skipped_unsupported: usize,
}

/// 智能三级目录判定与输入路径展开：
/// 1. 本层包含支持的电子书（.kfx / .epub / .mobi / .azw3 / .cbz / .zip）→ 展开加入这些电子书；
/// 2. 否则本层包含 >= 3 张有效图片 → 将该目录本身识别为单本散图漫画；
/// 3. 否则扫描一级子目录（跳过名为 `CBZ` 或隐藏目录），每个含 >= 3 张图片的目录识别为一卷散图漫画。
pub fn expand_input_paths(inputs: &[PathBuf]) -> (Vec<PathBuf>, usize, usize) {
    let mut items = Vec::new();
    let mut skipped_outputs = 0usize;
    let mut skipped_unsupported = 0usize;

    for p in inputs {
        if p.is_dir() {
            let Ok(rd) = fs::read_dir(p) else {
                skipped_unsupported += 1;
                continue;
            };
            let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            children.sort();

            // 第 1 级：本层电子书文件
            let mut ebooks = Vec::new();
            let mut image_count = 0usize;
            let mut subdirs = Vec::new();

            for child in children {
                let name = child
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("");
                if name.starts_with('.') {
                    continue;
                }
                if child.is_file() {
                    if paths::looks_like_output(&child) {
                        skipped_outputs += 1;
                    } else if paths::is_supported_input(&child) {
                        ebooks.push(child);
                    } else if paths::is_supported_image(&child) {
                        image_count += 1;
                    }
                } else if child.is_dir() && !name.eq_ignore_ascii_case("cbz") {
                    subdirs.push(child);
                }
            }

            if !ebooks.is_empty() {
                items.extend(ebooks);
            } else if image_count >= 3 {
                // 第 2 级：本层就是单本散图漫画目录
                items.push(p.clone());
            } else {
                // 第 3 级：扫描一级子目录里的散图卷
                for sub in subdirs {
                    if count_dir_images(&sub) >= 3 {
                        items.push(sub);
                    }
                }
            }
        } else if p.is_file() {
            if paths::looks_like_output(p) {
                skipped_outputs += 1;
            } else if paths::is_supported_input(p) {
                items.push(p.clone());
            } else {
                skipped_unsupported += 1;
            }
        } else {
            skipped_unsupported += 1;
        }
    }
    (items, skipped_outputs, skipped_unsupported)
}

fn count_dir_images(dir: &Path) -> usize {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter(|e| {
            let p = e.path();
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            p.is_file() && !name.starts_with('.') && paths::is_supported_image(&p)
        })
        .count()
}

pub fn norm_key(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase()
}

#[derive(Debug, Default)]
pub struct BookQueue {
    next_id: u64,
    pub items: Vec<QueueItem>,
    seen: HashSet<String>,
}

impl BookQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_verified(
        &mut self,
        source: PathBuf,
        title: String,
        format: String,
        pages: usize,
    ) -> Option<u64> {
        let key = norm_key(&source);
        if self.seen.contains(&key) {
            return None;
        }
        self.next_id += 1;
        let id = self.next_id;
        self.seen.insert(key);
        self.items.push(QueueItem {
            id,
            source,
            title,
            format,
            pages,
            status: QueueItemStatus::Pending,
            output: None,
            elapsed_s: 0.0,
            regions_total: 0,
            inverted_total: 0,
            cached_pages: 0,
            error: None,
        });
        Some(id)
    }

    pub fn contains(&self, path: &Path) -> bool {
        self.seen.contains(&norm_key(path))
    }

    pub fn remove_by_id(&mut self, id: u64) -> bool {
        if let Some(pos) = self.items.iter().position(|it| it.id == id) {
            if self.items[pos].status == QueueItemStatus::Running {
                return false;
            }
            let removed = self.items.remove(pos);
            self.seen.remove(&norm_key(&removed.source));
            return true;
        }
        false
    }

    pub fn clear_non_running(&mut self) {
        self.items.retain(|it| it.status == QueueItemStatus::Running);
        self.seen = self.items.iter().map(|it| norm_key(&it.source)).collect();
    }

    pub fn reset_failed_and_cancelled(&mut self) -> usize {
        let mut n = 0;
        for it in &mut self.items {
            if matches!(it.status, QueueItemStatus::Failed | QueueItemStatus::Cancelled) {
                it.status = QueueItemStatus::Pending;
                it.error = None;
                n += 1;
            }
        }
        n
    }

    pub fn pending_sources(&self) -> Vec<(u64, PathBuf)> {
        self.items
            .iter()
            .filter(|it| it.status == QueueItemStatus::Pending)
            .map(|it| (it.id, it.source.clone()))
            .collect()
    }

    pub fn counts(&self) -> (usize, usize, usize, usize) {
        let mut pending = 0;
        let mut done = 0;
        let mut failed = 0;
        let mut cancelled = 0;
        for it in &self.items {
            match it.status {
                QueueItemStatus::Pending | QueueItemStatus::Running => pending += 1,
                QueueItemStatus::Done => done += 1,
                QueueItemStatus::Failed => failed += 1,
                QueueItemStatus::Cancelled => cancelled += 1,
            }
        }
        (pending, done, failed, cancelled)
    }
}
