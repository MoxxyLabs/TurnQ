//! Canonical paths other programs accept.

use std::io;
use std::path::{Path, PathBuf};

pub(crate) trait PathExt {
    /// `canonicalize` without the `\\?\` prefix Windows puts on the result.
    /// cmd.exe refuses such a path as a working directory and runs in the
    /// Windows directory instead, and git, node and others reject it as an
    /// argument. Paths that only work with the prefix keep it.
    fn canonical(&self) -> io::Result<PathBuf>;
}

impl PathExt for Path {
    fn canonical(&self) -> io::Result<PathBuf> {
        self.canonicalize().map(without_verbatim_prefix)
    }
}

pub(crate) fn canonical(path: impl AsRef<Path>) -> io::Result<PathBuf> {
    path.as_ref().canonical()
}

/// Moves `from` over `to`, replacing it. On Windows a scanner or indexer that
/// has just opened either file makes the move fail for a moment, so it is
/// tried again briefly. `to` is never removed first: a failed move keeps it.
pub(crate) fn replace_file(from: impl AsRef<Path>, to: impl AsRef<Path>) -> io::Result<()> {
    let (from, to) = (from.as_ref(), to.as_ref());
    let mut wait_ms = 10;
    loop {
        match std::fs::rename(from, to) {
            Err(error)
                if cfg!(windows)
                    && error.kind() == io::ErrorKind::PermissionDenied
                    && wait_ms <= 160 =>
            {
                std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                wait_ms *= 2;
            }
            result => return result,
        }
    }
}

#[cfg(not(windows))]
fn without_verbatim_prefix(path: PathBuf) -> PathBuf {
    path
}

#[cfg(windows)]
fn without_verbatim_prefix(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(plain_form) {
        Some(plain) => PathBuf::from(plain),
        None => path,
    }
}

/// `\\?\C:\dir` as `C:\dir` and `\\?\UNC\host\share` as `\\host\share`, when the
/// plain form names the same file: short enough for programs without long path
/// support, and free of names Windows reads differently without the prefix.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn plain_form(path: &str) -> Option<String> {
    const MAX_PATH: usize = 260;
    let rest = path.strip_prefix(r"\\?\")?;
    let plain = match rest.strip_prefix(r"UNC\") {
        Some(share) => format!(r"\\{share}"),
        None => {
            let bytes = rest.as_bytes();
            let is_drive = bytes.len() >= 3
                && bytes[0].is_ascii_alphabetic()
                && bytes[1] == b':'
                && bytes[2] == b'\\';
            if !is_drive {
                return None;
            }
            rest.to_owned()
        }
    };
    let safe = plain.len() < MAX_PATH
        && rest
            .split('\\')
            .skip(1)
            .all(|name| !name.ends_with(['.', ' ']) && !is_device_name(name));
    safe.then_some(plain)
}

fn is_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end();
    let upper = stem.to_ascii_uppercase();
    matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (upper.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.as_bytes()[3].is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_the_verbatim_prefix_only_where_the_plain_path_means_the_same() {
        assert_eq!(
            plain_form(r"\\?\C:\Users\me\proj").as_deref(),
            Some(r"C:\Users\me\proj")
        );
        assert_eq!(plain_form(r"\\?\C:\").as_deref(), Some(r"C:\"));
        assert_eq!(
            plain_form(r"\\?\UNC\server\share\proj").as_deref(),
            Some(r"\\server\share\proj")
        );
        assert_eq!(plain_form(r"C:\Users\me"), None);
        assert_eq!(plain_form(r"\\?\Volume{1b3d}\proj"), None);
        assert_eq!(plain_form(r"\\?\C:\proj\nul"), None);
        assert_eq!(plain_form(r"\\?\C:\proj\COM1.txt"), None);
        assert_eq!(plain_form(r"\\?\C:\proj\ends-with-dot."), None);
        assert_eq!(plain_form(&format!(r"\\?\C:\{}", "a".repeat(260))), None);
    }

    #[test]
    fn replacing_a_file_keeps_no_copy_of_the_old_one() {
        let dir = std::env::temp_dir().join(format!("turnq-replace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (new, old) = (dir.join("state.tmp"), dir.join("state.json"));
        std::fs::write(&old, "old").unwrap();
        std::fs::write(&new, "new").unwrap();
        replace_file(&new, &old).unwrap();
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "new");
        assert!(!new.exists());
        assert!(replace_file(&new, &old).is_err());
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "new");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn canonical_paths_resolve_and_carry_no_verbatim_prefix() {
        let here = std::env::temp_dir().canonical().unwrap();
        assert!(here.is_absolute());
        assert!(!here.to_string_lossy().starts_with(r"\\?\"));
        assert!(Path::new("no-such-turnq-path").canonical().is_err());
    }
}
