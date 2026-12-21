//! Explicit user-initiated local file attachments for prompts.
//!
//! Files attached via `/file <path>` in the REPL or `--file <path>` on `turnq run`
//! are read directly from disk (including paths outside the workspace root) and
//! embedded into the next user message so the model receives their contents
//! rather than just a path string.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Maximum size of a single attached local text file (256 KiB).
pub(crate) const MAX_ATTACHED_FILE_BYTES: usize = 256 * 1024;

/// Maximum combined size of all files attached to a single prompt (512 KiB).
pub(crate) const MAX_TOTAL_ATTACHED_BYTES: usize = 512 * 1024;

const BINARY_SNIFF_BYTES: usize = 8 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AttachedFile {
    pub path: PathBuf,
    pub content: String,
    pub bytes: usize,
}

impl AttachedFile {
    pub(crate) fn display_path(&self) -> String {
        self.path.display().to_string()
    }
}

pub(crate) fn expand_user_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        if let Ok(home) = crate::portal::home_dir() {
            return home;
        }
    } else if let Some(rest) = trimmed
        .strip_prefix("~/")
        .or_else(|| trimmed.strip_prefix("~\\"))
    {
        if let Ok(home) = crate::portal::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(trimmed)
}

pub(crate) fn load_attached_file(
    raw_path: &str,
    existing_bytes: usize,
) -> Result<AttachedFile, String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err("Provide a file path (for example: /file path/to/file.txt).".into());
    }
    let path = expand_user_path(trimmed);
    load_attached_path(&path, existing_bytes)
}

pub(crate) fn load_attached_path(
    path: &Path,
    existing_bytes: usize,
) -> Result<AttachedFile, String> {
    let meta =
        fs::metadata(path).map_err(|err| format!("Cannot read `{}`: {err}", path.display()))?;
    if meta.is_dir() {
        return Err(format!(
            "`{}` is a directory; attach a file instead.",
            path.display()
        ));
    }
    if meta.len() > MAX_ATTACHED_FILE_BYTES as u64 {
        return Err(format!(
            "`{}` is too large ({:.1} KiB; maximum is {} KiB per file).",
            path.display(),
            meta.len() as f64 / 1024.0,
            MAX_ATTACHED_FILE_BYTES / 1024
        ));
    }
    let file =
        File::open(path).map_err(|err| format!("Cannot open `{}`: {err}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_ATTACHED_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("Cannot read `{}`: {err}", path.display()))?;
    if bytes.len() > MAX_ATTACHED_FILE_BYTES {
        return Err(format!(
            "`{}` exceeds the {} KiB per-file limit.",
            path.display(),
            MAX_ATTACHED_FILE_BYTES / 1024
        ));
    }
    if existing_bytes.saturating_add(bytes.len()) > MAX_TOTAL_ATTACHED_BYTES {
        return Err(format!(
            "Attaching `{}` exceeds the {} KiB total limit for one prompt.",
            path.display(),
            MAX_TOTAL_ATTACHED_BYTES / 1024
        ));
    }
    let sniff_len = bytes.len().min(BINARY_SNIFF_BYTES);
    if bytes[..sniff_len].contains(&0) {
        return Err(format!(
            "`{}` looks like a binary file; only UTF-8 text files can be attached.",
            path.display()
        ));
    }
    let content = String::from_utf8(bytes).map_err(|_| {
        format!(
            "`{}` is not valid UTF-8 text; only text files can be attached.",
            path.display()
        )
    })?;
    let len = content.len();
    let canonical = crate::paths::canonical(path).unwrap_or_else(|_| path.to_path_buf());
    Ok(AttachedFile {
        path: canonical,
        content,
        bytes: len,
    })
}

pub(crate) fn format_prompt_with_attachments(files: &[AttachedFile], prompt: &str) -> String {
    if files.is_empty() {
        return prompt.to_owned();
    }
    let mut out = String::new();
    for file in files {
        out.push_str(&format!(
            "<attached_file path=\"{}\" bytes=\"{}\">\n",
            file.display_path(),
            file.bytes
        ));
        out.push_str(&file.content);
        if !file.content.ends_with('\n') && !file.content.is_empty() {
            out.push('\n');
        }
        out.push_str("</attached_file>\n\n");
    }
    out.push_str(prompt);
    out
}

pub(crate) fn format_attachment_list(files: &[AttachedFile]) -> String {
    if files.is_empty() {
        return "No files attached. Use /file <path> to attach a local text file to your next message.".into();
    }
    let total: usize = files.iter().map(|f| f.bytes).sum();
    let mut lines = Vec::with_capacity(files.len() + 2);
    lines.push(format!(
        "Attached files for next message ({}, {} bytes total):",
        files.len(),
        total
    ));
    for (idx, file) in files.iter().enumerate() {
        lines.push(format!(
            "  {}. {} ({} bytes)",
            idx + 1,
            file.display_path(),
            file.bytes
        ));
    }
    lines.push("Use /file rm <N> to remove one or /file clear to clear all.".into());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("turnq-attach-{label}-{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn loads_text_file_and_formats_prompt() {
        let dir = temp_dir("text");
        let path = dir.join("note.txt");
        fs::write(&path, "hello local world").expect("write");

        let file = load_attached_path(&path, 0).expect("load");
        assert_eq!(file.content, "hello local world");
        assert_eq!(file.bytes, 17);

        let formatted = format_prompt_with_attachments(&[file.clone()], "summarize this");
        assert!(formatted.contains("<attached_file path=\""));
        assert!(formatted.contains("note.txt\" bytes=\"17\">"));
        assert!(formatted.contains("hello local world\n</attached_file>\n\nsummarize this"));

        let list = format_attachment_list(&[file]);
        assert!(list.contains("1. "));
        assert!(list.contains("17 bytes"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_directory_binary_and_invalid_utf8() {
        let dir = temp_dir("reject");
        let bin = dir.join("blob.bin");
        fs::write(&bin, [0u8, 1, 2, 3]).expect("write bin");
        let bad_utf8 = dir.join("bad.txt");
        fs::write(&bad_utf8, [0xffu8, 0xfe, 0xfd]).expect("write bad utf8");

        assert!(load_attached_path(&dir, 0)
            .unwrap_err()
            .contains("directory"));
        assert!(load_attached_path(&bin, 0).unwrap_err().contains("binary"));
        assert!(load_attached_path(&bad_utf8, 0)
            .unwrap_err()
            .contains("UTF-8"));
        assert!(load_attached_file("   ", 0).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn enforces_per_file_and_total_limits() {
        let dir = temp_dir("limits");
        let huge = dir.join("huge.txt");
        fs::write(&huge, vec![b'a'; MAX_ATTACHED_FILE_BYTES + 1]).expect("write huge");
        assert!(load_attached_path(&huge, 0)
            .unwrap_err()
            .contains("too large"));

        let small = dir.join("small.txt");
        fs::write(&small, "12345").expect("write small");
        assert!(load_attached_path(&small, MAX_TOTAL_ATTACHED_BYTES - 2)
            .unwrap_err()
            .contains("total limit"));

        let _ = fs::remove_dir_all(&dir);
    }
}
