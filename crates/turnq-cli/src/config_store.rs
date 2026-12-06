//! Single validated, locked, atomic writer for `config.toml`.
//!
//! All configuration mutations (`setup`, `install`, `pull`, `dflash`, `/think`, `/context`)
//! route through this module so every candidate document is parsed
//! by `Config::from_toml` (and optionally backend-validated) BEFORE replacing
//! the file on disk. Any rejected mutation leaves the original bytes intact.

use crate::config::Config;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use toml_edit::{value, DocumentMut, Item, Table};

pub(crate) struct CleanupPath(pub(crate) PathBuf);

impl Drop for CleanupPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(crate) fn exclusive_file(path: PathBuf) -> io::Result<(File, CleanupPath)> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(&path)?;
    Ok((file, CleanupPath(path)))
}

pub(crate) fn read_regular(path: &Path) -> io::Result<Option<String>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() => fs::read_to_string(path).map(Some),
        Ok(_) => Err(io::Error::other(
            "Choose a regular configuration file, without a symlink.",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

pub(crate) fn ensure_table<'a>(doc: &'a mut DocumentMut, key: &str) -> &'a mut Table {
    if !doc.contains_key(key) || !doc[key].is_table() {
        let mut t = Table::new();
        t.set_implicit(true);
        doc[key] = Item::Table(t);
    }
    doc[key].as_table_mut().expect("inserted table")
}

/// Atomically replace `path` with `content` under a same-directory exclusive lock,
/// verifying the file did not change since `original` was read and preserving permissions.
pub(crate) fn write_atomic(
    path: &Path,
    original: Option<&str>,
    content: &str,
) -> Result<(), String> {
    let directory = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        Some(_) => Path::new("."),
        None => return Err("Choose a configuration file path.".into()),
    };
    let mut lock_name = path
        .file_name()
        .ok_or_else(|| "Choose a configuration file name.".to_owned())?
        .to_os_string();
    lock_name.push(".setup.lock");
    fs::create_dir_all(directory)
        .map_err(|e| format!("Cannot create {}: {e}.", directory.display()))?;

    let mut random = [0u8; 8];
    getrandom::fill(&mut random)
        .map_err(|e| format!("Cannot prepare a configuration file ({e})."))?;
    let temporary_path = directory.join(format!(
        ".turnq-cfg-{:016x}.tmp",
        u64::from_ne_bytes(random)
    ));
    let (mut file, temporary) = exclusive_file(temporary_path)
        .map_err(|e| format!("Cannot create temporary configuration file ({e})."))?;
    file.write_all(content.as_bytes())
        .map_err(|e| format!("Cannot write temporary configuration file ({e})."))?;
    file.sync_all()
        .map_err(|e| format!("Cannot flush temporary configuration file ({e})."))?;
    drop(file);

    let lock_path = directory.join(lock_name);
    let (lock_file, _lock) = exclusive_file(lock_path.clone()).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            format!(
                "Another TurnQ process may be writing this configuration. If it ended, remove {} and retry.",
                lock_path.display()
            )
        } else {
            format!("Cannot acquire configuration lock {}: {error}.", lock_path.display())
        }
    })?;
    drop(lock_file);

    let current = read_regular(path)
        .map_err(|e| format!("Cannot read configuration {}: {e}.", path.display()))?;
    if current.as_deref() != original {
        return Err(
            "The configuration changed during the update. Retry the configuration change.".into(),
        );
    }

    if original.is_some() {
        let perms = fs::metadata(path)
            .map_err(|e| format!("Cannot inspect configuration {}: {e}.", path.display()))?
            .permissions();
        fs::set_permissions(&temporary.0, perms)
            .map_err(|e| format!("Cannot preserve permissions on {}: {e}.", path.display()))?;
        fs::rename(&temporary.0, path)
            .map_err(|e| format!("Cannot save configuration {}: {e}.", path.display()))?;
    } else {
        fs::hard_link(&temporary.0, path)
            .map_err(|e| format!("Cannot create configuration {}: {e}.", path.display()))?;
    }
    Ok(())
}

/// Load `path` (or initialize `schema = 1`), apply `mutate`, validate via `Config::from_toml`
/// (and optionally validate `validate_profile` via `Config::backend`), then write atomically.
///
/// If validation or mutation fails, `path` is never modified.
pub(crate) fn update<T>(
    path: &Path,
    validate_profile: Option<&str>,
    mutate: impl FnOnce(&mut DocumentMut) -> Result<T, String>,
) -> Result<(T, Config), String> {
    let original = read_regular(path)
        .map_err(|e| format!("Cannot read configuration {}: {e}.", path.display()))?;
    let mut doc: DocumentMut = match original.as_deref() {
        Some(text) => text
            .parse()
            .map_err(|e| format!("Existing config.toml is invalid TOML: {e}."))?,
        None => "schema = 1\n".parse().expect("valid schema header"),
    };
    if doc.get("schema").and_then(Item::as_integer) != Some(1) {
        doc["schema"] = value(1);
    }

    let outcome = mutate(&mut doc)?;
    let content = doc.to_string();
    let config = Config::from_toml(path.to_path_buf(), &content)?;
    if let Some(name) = validate_profile {
        if let Some(profile) = config.profiles.get(name) {
            config.backend(profile)?;
        }
    }
    write_atomic(path, original.as_deref(), &content)?;
    Ok((outcome, config))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cfg(label: &str) -> PathBuf {
        let mut r = [0u8; 4];
        let _ = getrandom::fill(&mut r);
        let dir = std::env::temp_dir().join(format!(
            "turnq-cfgstore-{label}-{:08x}",
            u32::from_ne_bytes(r)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir.join("config.toml")
    }

    #[test]
    fn rejected_unknown_field_leaves_original_file_intact() {
        let path = temp_cfg("reject");
        let original = "# keep comment\nschema = 1\ndefault_profile = \"demo\"\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n";
        fs::write(&path, original).unwrap();

        let err = update(&path, Some("demo"), |doc| {
            let profiles = ensure_table(doc, "profiles");
            let mut bad = Table::new();
            bad["provider"] = value("local-openai-compatible");
            bad["endpoint"] = value("http://127.0.0.1:8080/v1"); // invalid field name (must be base_url)
            bad["model"] = value("m");
            profiles.insert("bad", Item::Table(bad));
            Ok(())
        })
        .unwrap_err();

        assert!(err.contains("unknown field `endpoint`"), "got: {err}");
        assert_eq!(fs::read_to_string(&path).unwrap(), original);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn preserves_comments_and_unrelated_profiles_across_updates() {
        let path = temp_cfg("comments");
        let original = "# top comment\nschema = 1\ndefault_profile = \"demo\"\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n";
        fs::write(&path, original).unwrap();

        let (_, cfg) = update(&path, Some("local-mlx"), |doc| {
            let profiles = ensure_table(doc, "profiles");
            let mut prof = Table::new();
            prof["provider"] = value("local-openai-compatible");
            prof["base_url"] = value("http://127.0.0.1:8080/v1");
            prof["model"] = value("mlx-community/Qwen3-14B-4bit");
            profiles.insert("local-mlx", Item::Table(prof));
            Ok(())
        })
        .unwrap();

        assert!(cfg.profiles.contains_key("demo"));
        assert!(cfg.profiles.contains_key("local-mlx"));
        let saved = fs::read_to_string(&path).unwrap();
        assert!(saved.contains("# top comment"));
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
