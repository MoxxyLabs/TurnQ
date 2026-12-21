//! Inspect, delete, and prune locally installed GGUF models, VELM adapters,
//! optional drafters, and orphaned/partial downloads (`turnq models`).

use crate::config::{self, Config, ProviderKind};
use crate::config_store;
use crate::install;
use crate::portal;
use crate::provider::daemon;
use serde::Serialize;
use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use toml_edit::{value, Array, ArrayOfTables, Item};

#[derive(Clone, Debug, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub path: String,
    pub exists: bool,
    pub size_bytes: u64,
    pub managed: bool,
    pub profiles: Vec<String>,
    pub is_default: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct AdapterEntry {
    pub alias: String,
    pub base: String,
    pub path: String,
    pub exists: bool,
    pub size_bytes: u64,
    pub managed: bool,
    pub profiles: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DrafterEntry {
    pub path: String,
    pub exists: bool,
    pub size_bytes: u64,
    pub managed: bool,
    pub profiles: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OrphanFile {
    pub path: String,
    pub size_bytes: u64,
    pub kind: &'static str, // "partial" | "unreferenced_artifact" | "unreferenced_manifest"
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelsListReport {
    pub schema_version: u32,
    pub config_path: String,
    pub config_present: bool,
    pub managed_roots: Vec<String>,
    pub models: Vec<ModelEntry>,
    pub adapters: Vec<AdapterEntry>,
    pub drafters: Vec<DrafterEntry>,
    pub orphans: Vec<OrphanFile>,
    pub total_configured_bytes: u64,
    pub total_orphan_bytes: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct DeletedFile {
    pub path: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RemoveResult {
    pub schema_version: u32,
    pub target: String,
    pub kind: &'static str, // "model" | "adapter"
    pub removed_models: Vec<String>,
    pub removed_adapters: Vec<String>,
    pub removed_profiles: Vec<String>,
    pub new_default_profile: Option<String>,
    pub deleted_files: Vec<DeletedFile>,
    pub kept_files: Vec<String>,
    pub freed_bytes: u64,
    pub stopped_daemon: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PruneResult {
    pub schema_version: u32,
    pub dry_run: bool,
    pub files: Vec<OrphanFile>,
    pub freed_bytes: u64,
    pub removed_dirs: Vec<String>,
}

pub fn managed_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(p) = install::default_models_dir() {
        roots.push(p);
    }
    if let Ok(p) = portal::default_adapters_dir() {
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    roots
}

fn canonical_existing_roots(roots: &[PathBuf]) -> Vec<PathBuf> {
    roots
        .iter()
        .filter_map(|r| crate::paths::canonical(r).ok())
        .collect()
}

/// True only when `path` is a regular (non-symlink) file whose canonical location
/// sits strictly inside one of TurnQ's managed storage roots.
fn is_managed_regular_file(path: &Path, canon_roots: &[PathBuf]) -> bool {
    let Ok(sym) = fs::symlink_metadata(path) else {
        return false;
    };
    if sym.file_type().is_symlink() || !sym.is_file() {
        return false;
    }
    let Ok(canon) = crate::paths::canonical(path) else {
        return false;
    };
    canon_roots
        .iter()
        .any(|root| canon.starts_with(root) && canon != *root)
}

fn canonical_set(paths: &[PathBuf]) -> BTreeSet<PathBuf> {
    let mut set = BTreeSet::new();
    for p in paths {
        if let Ok(c) = crate::paths::canonical(p) {
            set.insert(c);
        }
        set.insert(p.clone());
    }
    set
}

fn load_config_for_inspection(
    explicit_config: Option<PathBuf>,
) -> Result<(PathBuf, Option<Config>), String> {
    let cfg_path = config::resolve_path(explicit_config)?;
    match fs::symlink_metadata(&cfg_path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok((cfg_path, None)),
        Err(e) => Err(format!(
            "Cannot inspect configuration at {} ({e}).",
            cfg_path.display()
        )),
        Ok(_) => {
            let cfg = Config::load(Some(cfg_path.clone()))?;
            Ok((cfg_path, Some(cfg)))
        }
    }
}

fn scan_orphans(roots: &[PathBuf], referenced: &BTreeSet<PathBuf>) -> Vec<OrphanFile> {
    let mut orphans = Vec::new();
    let models_dir = install::default_models_dir()
        .ok()
        .and_then(|p| crate::paths::canonical(p).ok());
    let adapters_dir = portal::default_adapters_dir()
        .ok()
        .and_then(|p| crate::paths::canonical(p).ok());

    for root in roots {
        let Ok(canon_root) = crate::paths::canonical(root) else {
            continue;
        };
        if models_dir.as_ref() == Some(&canon_root) {
            scan_models_dir(&canon_root, referenced, &mut orphans);
        } else if adapters_dir.as_ref() == Some(&canon_root) {
            scan_adapters_dir(&canon_root, referenced, &mut orphans);
        }
    }
    orphans.sort_by(|a, b| a.path.cmp(&b.path));
    orphans
}

fn is_partial_name(name: &str) -> bool {
    name.ends_with(".part") || name.ends_with(".tmp")
}

fn is_weight_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".gguf") || lower.ends_with(".safetensors") || lower.ends_with(".bin")
}

fn scan_models_dir(root: &Path, referenced: &BTreeSet<PathBuf>, out: &mut Vec<OrphanFile>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_partial_name(&name) {
            out.push(OrphanFile {
                path: path.display().to_string(),
                size_bytes: meta.len(),
                kind: "partial",
            });
            continue;
        }
        if is_weight_name(&name) {
            let canon = crate::paths::canonical(&path).unwrap_or_else(|_| path.clone());
            if !referenced.contains(&canon) && !referenced.contains(&path) {
                out.push(OrphanFile {
                    path: path.display().to_string(),
                    size_bytes: meta.len(),
                    kind: "unreferenced_artifact",
                });
            }
        }
    }
}

fn scan_adapters_dir(root: &Path, referenced: &BTreeSet<PathBuf>, out: &mut Vec<OrphanFile>) {
    let Ok(slugs) = fs::read_dir(root) else {
        return;
    };
    for slug_entry in slugs.flatten() {
        let slug_path = slug_entry.path();
        let Ok(slug_meta) = fs::symlink_metadata(&slug_path) else {
            continue;
        };
        if slug_meta.file_type().is_symlink() || !slug_meta.is_dir() {
            continue;
        }
        let Ok(versions) = fs::read_dir(&slug_path) else {
            continue;
        };
        for ver_entry in versions.flatten() {
            let ver_path = ver_entry.path();
            let Ok(ver_meta) = fs::symlink_metadata(&ver_path) else {
                continue;
            };
            if ver_meta.file_type().is_symlink() || !ver_meta.is_dir() {
                continue;
            }
            let Ok(files) = fs::read_dir(&ver_path) else {
                continue;
            };
            let mut dir_has_referenced = false;
            let mut dir_candidates: Vec<(PathBuf, u64, &'static str)> = Vec::new();
            let mut manifest_candidate: Option<(PathBuf, u64)> = None;

            for file_entry in files.flatten() {
                let fpath = file_entry.path();
                let Ok(fmeta) = fs::symlink_metadata(&fpath) else {
                    continue;
                };
                if fmeta.file_type().is_symlink() || !fmeta.is_file() {
                    continue;
                }
                let fname = file_entry.file_name().to_string_lossy().into_owned();
                if is_partial_name(&fname) {
                    dir_candidates.push((fpath, fmeta.len(), "partial"));
                    continue;
                }
                if fname == "manifest.json" {
                    manifest_candidate = Some((fpath, fmeta.len()));
                    continue;
                }
                let canon = crate::paths::canonical(&fpath).unwrap_or_else(|_| fpath.clone());
                if referenced.contains(&canon) || referenced.contains(&fpath) {
                    dir_has_referenced = true;
                } else if is_weight_name(&fname) {
                    dir_candidates.push((fpath, fmeta.len(), "unreferenced_artifact"));
                }
            }

            for (p, sz, kind) in dir_candidates {
                out.push(OrphanFile {
                    path: p.display().to_string(),
                    size_bytes: sz,
                    kind,
                });
            }
            if !dir_has_referenced {
                if let Some((mp, msz)) = manifest_candidate {
                    out.push(OrphanFile {
                        path: mp.display().to_string(),
                        size_bytes: msz,
                        kind: "unreferenced_manifest",
                    });
                }
            }
        }
    }
}

pub fn list(explicit_config: Option<PathBuf>) -> Result<ModelsListReport, String> {
    let (cfg_path, cfg_opt) = load_config_for_inspection(explicit_config)?;
    let roots = managed_roots();
    let canon_roots = canonical_existing_roots(&roots);

    let mut models = Vec::new();
    let mut adapters = Vec::new();
    let mut drafters = Vec::new();
    let mut seen_configured_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut total_configured_bytes = 0u64;

    let referenced = if let Some(cfg) = &cfg_opt {
        let default_prof = cfg.default_profile.as_deref();
        for (id, path) in cfg.registered_models() {
            let profiles: Vec<String> = cfg
                .profiles
                .iter()
                .filter(|(_, p)| p.provider == ProviderKind::Llama && p.model == id)
                .map(|(n, _)| n.clone())
                .collect();
            let is_default = default_prof.is_some_and(|d| profiles.iter().any(|p| p == d));
            let (exists, size_bytes) = file_size(&path);
            let managed = is_managed_regular_file(&path, &canon_roots);
            if exists
                && seen_configured_paths
                    .insert(crate::paths::canonical(&path).unwrap_or_else(|_| path.clone()))
            {
                total_configured_bytes = total_configured_bytes.saturating_add(size_bytes);
            }
            models.push(ModelEntry {
                id,
                path: path.display().to_string(),
                exists,
                size_bytes,
                managed,
                profiles,
                is_default,
            });
        }

        for (alias, base, path) in cfg.registered_adapters_with_base() {
            let profiles: Vec<String> = cfg
                .profiles
                .iter()
                .filter(|(_, p)| p.adapters.iter().any(|a| a == &alias))
                .map(|(n, _)| n.clone())
                .collect();
            let (exists, size_bytes) = file_size(&path);
            let managed = is_managed_regular_file(&path, &canon_roots);
            if exists
                && seen_configured_paths
                    .insert(crate::paths::canonical(&path).unwrap_or_else(|_| path.clone()))
            {
                total_configured_bytes = total_configured_bytes.saturating_add(size_bytes);
            }
            adapters.push(AdapterEntry {
                alias,
                base,
                path: path.display().to_string(),
                exists,
                size_bytes,
                managed,
                profiles,
            });
        }

        let mut drafter_map: std::collections::BTreeMap<PathBuf, Vec<String>> =
            std::collections::BTreeMap::new();
        for (pname, p) in &cfg.profiles {
            if let Some(draft) = &p.spec_draft_model {
                drafter_map
                    .entry(draft.clone())
                    .or_default()
                    .push(pname.clone());
            }
        }
        for (path, profiles) in drafter_map {
            let (exists, size_bytes) = file_size(&path);
            let managed = is_managed_regular_file(&path, &canon_roots);
            if exists
                && seen_configured_paths
                    .insert(crate::paths::canonical(&path).unwrap_or_else(|_| path.clone()))
            {
                total_configured_bytes = total_configured_bytes.saturating_add(size_bytes);
            }
            drafters.push(DrafterEntry {
                path: path.display().to_string(),
                exists,
                size_bytes,
                managed,
                profiles,
            });
        }

        canonical_set(&cfg.referenced_artifact_paths())
    } else {
        BTreeSet::new()
    };

    let orphans = scan_orphans(&roots, &referenced);
    let total_orphan_bytes: u64 = orphans.iter().map(|o| o.size_bytes).sum();

    Ok(ModelsListReport {
        schema_version: 1,
        config_path: cfg_path.display().to_string(),
        config_present: cfg_opt.is_some(),
        managed_roots: roots.into_iter().map(|p| p.display().to_string()).collect(),
        models,
        adapters,
        drafters,
        orphans,
        total_configured_bytes,
        total_orphan_bytes,
    })
}

fn file_size(path: &Path) -> (bool, u64) {
    match fs::metadata(path) {
        Ok(m) if m.is_file() => (true, m.len()),
        _ => (false, 0),
    }
}

pub fn remove(
    explicit_config: Option<PathBuf>,
    target: &str,
    keep_files: bool,
) -> Result<RemoveResult, String> {
    let target = target.trim();
    if target.is_empty() {
        return Err("Specify a model ID, profile name, or adapter alias to remove.".into());
    }

    let cfg_path = config::resolve_path(explicit_config)?;
    let cfg = Config::load(Some(cfg_path.clone()))?;
    let roots = managed_roots();
    let canon_roots = canonical_existing_roots(&roots);

    let registered_models = cfg.registered_models();
    let registered_adapters = cfg.registered_adapters_with_base();

    enum TargetKind {
        Model(String),
        Adapter(String),
    }

    let resolved = if registered_models.iter().any(|(id, _)| id == target) {
        TargetKind::Model(target.to_owned())
    } else if registered_adapters
        .iter()
        .any(|(alias, _, _)| alias == target)
    {
        TargetKind::Adapter(target.to_owned())
    } else if let Some(prof) = cfg.profiles.get(target) {
        if prof.provider == ProviderKind::Llama
            && registered_models.iter().any(|(id, _)| id == &prof.model)
        {
            TargetKind::Model(prof.model.clone())
        } else {
            return Err(format!(
                "Profile {target:?} is not a local managed llama.cpp model profile."
            ));
        }
    } else {
        return Err(format!(
            "No installed model, llama.cpp profile, or adapter named {target:?}. Run `turnq models list` to inspect installed items."
        ));
    };

    let mut removed_models: Vec<String> = Vec::new();
    let mut removed_adapters: Vec<String> = Vec::new();
    let mut removed_profiles: Vec<String> = Vec::new();
    let mut candidate_files: Vec<PathBuf> = Vec::new();

    match &resolved {
        TargetKind::Model(model_id) => {
            removed_models.push(model_id.clone());
            if let Some((_, p)) = registered_models.iter().find(|(id, _)| id == model_id) {
                candidate_files.push(p.clone());
            }
            for (pname, prof) in &cfg.profiles {
                if prof.provider == ProviderKind::Llama && prof.model == *model_id {
                    removed_profiles.push(pname.clone());
                    candidate_files.extend(prof.shard_paths());
                }
            }
            for (alias, base, apath) in &registered_adapters {
                if base == model_id {
                    removed_adapters.push(alias.clone());
                    candidate_files.push(apath.clone());
                }
            }
        }
        TargetKind::Adapter(alias) => {
            removed_adapters.push(alias.clone());
            if let Some((_, _, apath)) = registered_adapters.iter().find(|(a, _, _)| a == alias) {
                candidate_files.push(apath.clone());
            }
        }
    }

    // Stop the resident local daemon if it is currently serving the model being removed
    // or serving the base model of the adapter being removed.
    let mut stopped_daemon = false;
    let st = daemon::status();
    if st.running {
        let daemon_model = st.model.as_deref().unwrap_or("");
        let affects_daemon = match &resolved {
            TargetKind::Model(mid) => daemon_model == mid,
            TargetKind::Adapter(alias) => registered_adapters
                .iter()
                .find(|(a, _, _)| a == alias)
                .is_some_and(|(_, base, _)| base == daemon_model),
        };
        if affects_daemon && daemon::stop().is_ok() {
            stopped_daemon = true;
        }
    }

    // Atomically edit and validate config.toml before touching any file on disk.
    let mut new_default_profile: Option<String> = None;
    let (_, updated_cfg) = config_store::update(&cfg_path, None, |doc| {
        if let Some(models_tbl) = doc.get_mut("models").and_then(Item::as_table_mut) {
            for m in &removed_models {
                models_tbl.remove(m);
            }
        }
        if let Some(adapters_tbl) = doc.get_mut("adapters").and_then(Item::as_table_mut) {
            for a in &removed_adapters {
                adapters_tbl.remove(a);
            }
        }
        if let Some(profiles_tbl) = doc.get_mut("profiles").and_then(Item::as_table_mut) {
            for p in &removed_profiles {
                profiles_tbl.remove(p);
            }
            for (_, item) in profiles_tbl.iter_mut() {
                let Some(ptbl) = item.as_table_mut() else {
                    continue;
                };
                // Prune removed adapters from profile.adapters and lora_routing
                if !removed_adapters.is_empty() {
                    let mut remaining_adapters: Vec<String> = Vec::new();
                    if let Some(arr) = ptbl.get("adapters").and_then(Item::as_array) {
                        let mut filtered = Array::new();
                        for a in arr.iter() {
                            if let Some(alias) = a.as_str() {
                                if !removed_adapters.iter().any(|r| r == alias) {
                                    filtered.push(alias);
                                    remaining_adapters.push(alias.to_owned());
                                }
                            }
                        }
                        if filtered.is_empty() {
                            ptbl.remove("adapters");
                        } else {
                            ptbl["adapters"] = value(filtered);
                        }
                    }
                    if let Some(lr) = ptbl.get_mut("lora_routing").and_then(Item::as_table_mut) {
                        if let Some(def) = lr.get("default").and_then(Item::as_str) {
                            if removed_adapters.iter().any(|r| r == def) {
                                lr.remove("default");
                            }
                        }
                        if let Some(rules) =
                            lr.get_mut("rules").and_then(Item::as_array_of_tables_mut)
                        {
                            let mut kept = ArrayOfTables::new();
                            for rule in rules.iter() {
                                let rule_adapter =
                                    rule.get("adapter").and_then(Item::as_str).unwrap_or("");
                                if !removed_adapters.iter().any(|r| r == rule_adapter) {
                                    kept.push(rule.clone());
                                }
                            }
                            if kept.is_empty() {
                                lr.remove("rules");
                            } else {
                                *rules = kept;
                            }
                        }
                        if remaining_adapters.is_empty() {
                            ptbl.remove("lora_routing");
                        }
                    }
                }
            }
        }

        // Update default_profile if it pointed at a removed profile.
        let cur_default = doc
            .get("default_profile")
            .and_then(Item::as_str)
            .map(ToOwned::to_owned);
        if let Some(def) = &cur_default {
            if removed_profiles.iter().any(|p| p == def) {
                let mut remaining: Vec<String> = doc
                    .get("profiles")
                    .and_then(Item::as_table)
                    .map(|t| t.iter().map(|(k, _)| k.to_owned()).collect())
                    .unwrap_or_default();
                remaining.sort();
                if let Some(next_def) = remaining.into_iter().next() {
                    doc["default_profile"] = value(next_def.clone());
                    new_default_profile = Some(next_def);
                } else {
                    doc.remove("default_profile");
                    new_default_profile = None;
                }
            } else {
                new_default_profile = Some(def.clone());
            }
        }
        Ok(())
    })?;

    // Validate all remaining profiles' backends cleanly (defense in depth).
    let still_referenced = canonical_set(&updated_cfg.referenced_artifact_paths());

    let mut deleted_files = Vec::new();
    let mut kept_files = Vec::new();
    let mut freed_bytes = 0u64;
    let mut seen_candidates: BTreeSet<PathBuf> = BTreeSet::new();
    let adapters_canon = portal::default_adapters_dir()
        .ok()
        .and_then(|p| crate::paths::canonical(p).ok());

    for path in candidate_files {
        let dedup_key = crate::paths::canonical(&path).unwrap_or_else(|_| path.clone());
        if !seen_candidates.insert(dedup_key.clone()) {
            continue;
        }
        if keep_files {
            kept_files.push(format!("{} (--keep-files)", path.display()));
            continue;
        }
        if still_referenced.contains(&dedup_key) || still_referenced.contains(&path) {
            kept_files.push(format!(
                "{} (still referenced by another entry)",
                path.display()
            ));
            continue;
        }
        if !is_managed_regular_file(&path, &canon_roots) {
            if path.exists() || fs::symlink_metadata(&path).is_ok() {
                kept_files.push(format!(
                    "{} (outside TurnQ managed storage; not deleted)",
                    path.display()
                ));
            }
            continue;
        }
        let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if fs::remove_file(&path).is_ok() {
            freed_bytes = freed_bytes.saturating_add(size);
            deleted_files.push(DeletedFile {
                path: path.display().to_string(),
                size_bytes: size,
            });
            if let Some(ad_root) = &adapters_canon {
                let mut ignored = Vec::new();
                cleanup_adapter_version_dir(&dedup_key, ad_root, &still_referenced, &mut ignored);
            }
        }
    }

    Ok(RemoveResult {
        schema_version: 1,
        target: target.to_owned(),
        kind: match resolved {
            TargetKind::Model(_) => "model",
            TargetKind::Adapter(_) => "adapter",
        },
        removed_models,
        removed_adapters,
        removed_profiles,
        new_default_profile,
        deleted_files,
        kept_files,
        freed_bytes,
        stopped_daemon,
    })
}

pub fn prune(explicit_config: Option<PathBuf>, dry_run: bool) -> Result<PruneResult, String> {
    let (_, cfg_opt) = load_config_for_inspection(explicit_config)?;
    let roots = managed_roots();
    let canon_roots = canonical_existing_roots(&roots);
    let referenced = cfg_opt
        .as_ref()
        .map(|c| canonical_set(&c.referenced_artifact_paths()))
        .unwrap_or_default();

    let orphans = scan_orphans(&roots, &referenced);
    if dry_run {
        let freed_bytes = orphans.iter().map(|o| o.size_bytes).sum();
        return Ok(PruneResult {
            schema_version: 1,
            dry_run: true,
            files: orphans,
            freed_bytes,
            removed_dirs: Vec::new(),
        });
    }

    let adapters_canon = portal::default_adapters_dir()
        .ok()
        .and_then(|p| crate::paths::canonical(p).ok());

    let mut deleted = Vec::new();
    let mut freed_bytes = 0u64;
    let mut removed_dirs = Vec::new();
    let mut touched_adapter_dirs: BTreeSet<PathBuf> = BTreeSet::new();

    for orphan in orphans {
        let path = PathBuf::from(&orphan.path);
        if !is_managed_regular_file(&path, &canon_roots) {
            continue;
        }
        let canon = crate::paths::canonical(&path).unwrap_or_else(|_| path.clone());
        if referenced.contains(&canon) || referenced.contains(&path) {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            freed_bytes = freed_bytes.saturating_add(orphan.size_bytes);
            deleted.push(orphan);
            if let Some(ad_root) = &adapters_canon {
                if let Some(parent) = canon.parent() {
                    if parent.starts_with(ad_root) && parent != ad_root {
                        touched_adapter_dirs.insert(parent.to_path_buf());
                    }
                }
            }
        }
    }
    if let Some(ad_root) = &adapters_canon {
        for ver_dir in touched_adapter_dirs {
            if fs::remove_dir(&ver_dir).is_ok() {
                removed_dirs.push(ver_dir.display().to_string());
                if let Some(slug_dir) = ver_dir.parent() {
                    if slug_dir.starts_with(ad_root)
                        && slug_dir != ad_root
                        && fs::remove_dir(slug_dir).is_ok()
                    {
                        removed_dirs.push(slug_dir.display().to_string());
                    }
                }
            }
        }
    }
    removed_dirs.sort();
    removed_dirs.dedup();

    Ok(PruneResult {
        schema_version: 1,
        dry_run: false,
        files: deleted,
        freed_bytes,
        removed_dirs,
    })
}

/// After deleting a file inside `~/.turnq/adapters/<slug>/<version>/`, remove the
/// orphaned `manifest.json` (if no referenced files remain) and prune empty
/// `<version>` / `<slug>` directories strictly inside `adapters_root`.
fn cleanup_adapter_version_dir(
    deleted_canon_file: &Path,
    adapters_root: &Path,
    referenced: &BTreeSet<PathBuf>,
    removed_dirs: &mut Vec<String>,
) {
    let Some(ver_dir) = deleted_canon_file.parent() else {
        return;
    };
    if !ver_dir.starts_with(adapters_root) || ver_dir == adapters_root {
        return;
    }
    // Check if any referenced file still lives inside ver_dir.
    if let Ok(entries) = fs::read_dir(ver_dir) {
        let mut has_other_files = false;
        let mut manifest_path = None;
        for entry in entries.flatten() {
            let p = entry.path();
            if entry.file_name() == "manifest.json" {
                manifest_path = Some(p);
                continue;
            }
            let c = crate::paths::canonical(&p).unwrap_or_else(|_| p.clone());
            if referenced.contains(&c) || referenced.contains(&p) {
                return;
            }
            has_other_files = true;
        }
        if !has_other_files {
            if let Some(mp) = manifest_path {
                let _ = fs::remove_file(mp);
            }
        }
    }
    if fs::remove_dir(ver_dir).is_ok() {
        removed_dirs.push(ver_dir.display().to_string());
        if let Some(slug_dir) = ver_dir.parent() {
            if slug_dir.starts_with(adapters_root)
                && slug_dir != adapters_root
                && fs::remove_dir(slug_dir).is_ok()
            {
                removed_dirs.push(slug_dir.display().to_string());
            }
        }
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

pub fn render_list(report: &ModelsListReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "TurnQ Local Models & Storage (config: {})\n",
        report.config_path
    ));
    if !report.config_present {
        out.push_str(
            "  No config.toml found yet (run `turnq setup` or `turnq install kern@27B`).\n",
        );
    }

    out.push_str("\nInstalled Models:\n");
    if report.models.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for m in &report.models {
            let status = if m.exists {
                format_bytes(m.size_bytes)
            } else {
                "MISSING".into()
            };
            let scope = if m.managed { "managed" } else { "external" };
            let def = if m.is_default { " [default]" } else { "" };
            let profs = if m.profiles.is_empty() {
                "no profiles".into()
            } else {
                format!("profiles: {}", m.profiles.join(", "))
            };
            out.push_str(&format!(
                "  {:<22} {:>10}  ({scope}, {profs}){def}\n    {}\n",
                m.id, status, m.path
            ));
        }
    }

    if !report.adapters.is_empty() {
        out.push_str("\nInstalled VELM Adapters:\n");
        for a in &report.adapters {
            let status = if a.exists {
                format_bytes(a.size_bytes)
            } else {
                "MISSING".into()
            };
            let scope = if a.managed { "managed" } else { "external" };
            out.push_str(&format!(
                "  {:<22} {:>10}  (base: {}, {scope})\n    {}\n",
                a.alias, status, a.base, a.path
            ));
        }
    }

    if !report.drafters.is_empty() {
        out.push_str("\nSpeculative Drafters:\n");
        for d in &report.drafters {
            let status = if d.exists {
                format_bytes(d.size_bytes)
            } else {
                "MISSING".into()
            };
            out.push_str(&format!(
                "  {:<22} {:>10}  (profiles: {})\n",
                d.path,
                status,
                d.profiles.join(", ")
            ));
        }
    }

    out.push_str("\nUnreferenced / Prunable Files:\n");
    if report.orphans.is_empty() {
        out.push_str("  (none — storage is clean)\n");
    } else {
        for o in &report.orphans {
            out.push_str(&format!(
                "  [{}] {:>10}  {}\n",
                o.kind,
                format_bytes(o.size_bytes),
                o.path
            ));
        }
        out.push_str(&format!(
            "  Reclaimable: {} — run `turnq models prune --dry-run` or `turnq models prune --yes`.\n",
            format_bytes(report.total_orphan_bytes)
        ));
    }

    out.push_str(&format!(
        "\nSummary: {} active on disk · {} reclaimable.\n",
        format_bytes(report.total_configured_bytes),
        format_bytes(report.total_orphan_bytes)
    ));
    out
}

pub fn render_remove(res: &RemoveResult) -> String {
    let mut out = String::new();
    out.push_str(&format!("Removed {} '{}'.\n", res.kind, res.target));
    if !res.removed_profiles.is_empty() {
        out.push_str(&format!(
            "  Removed profile(s): {}\n",
            res.removed_profiles.join(", ")
        ));
    }
    if !res.removed_adapters.is_empty() && res.kind == "model" {
        out.push_str(&format!(
            "  Removed dependent adapter(s): {}\n",
            res.removed_adapters.join(", ")
        ));
    }
    if let Some(def) = &res.new_default_profile {
        out.push_str(&format!("  Active default_profile: {def}\n"));
    }
    if res.stopped_daemon {
        out.push_str("  Stopped resident llama-server daemon.\n");
    }
    for f in &res.deleted_files {
        out.push_str(&format!(
            "  Deleted file ({}): {}\n",
            format_bytes(f.size_bytes),
            f.path
        ));
    }
    for k in &res.kept_files {
        out.push_str(&format!("  Kept file: {k}\n"));
    }
    out.push_str(&format!("Freed {}.\n", format_bytes(res.freed_bytes)));
    out
}

pub fn render_prune(res: &PruneResult) -> String {
    let mut out = String::new();
    if res.files.is_empty() {
        out.push_str(
            "Nothing to prune — TurnQ managed storage has no unreferenced or partial files.\n",
        );
        return out;
    }
    let verb = if res.dry_run {
        "Would delete"
    } else {
        "Deleted"
    };
    out.push_str(&format!(
        "{verb} {} file(s) ({}):\n",
        res.files.len(),
        format_bytes(res.freed_bytes)
    ));
    for f in &res.files {
        out.push_str(&format!(
            "  [{}] {:>10}  {}\n",
            f.kind,
            format_bytes(f.size_bytes),
            f.path
        ));
    }
    if !res.removed_dirs.is_empty() {
        out.push_str(&format!(
            "Removed {} empty version director(ies).\n",
            res.removed_dirs.len()
        ));
    }
    if res.dry_run {
        out.push_str("Dry run only. Run `turnq models prune --yes` to free this space.\n");
    }
    out
}
