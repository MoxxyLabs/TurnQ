//! Read-only, offline-by-default environment and configuration diagnostics (`turnq doctor`).

use crate::config::{self, Config};
use crate::hardware::{self, ModelFamily, GIB};
use crate::install;
use crate::portal;
use crate::provider::{daemon, Backend};
use serde::Serialize;
use std::path::PathBuf;
use std::process::{Command, Stdio};

#[derive(Clone, Debug, Serialize)]
pub struct DoctorCheck {
    pub id: String,
    pub status: &'static str, // "ok" | "warn" | "fail"
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DoctorReport {
    pub schema_version: u32,
    pub ok: bool,
    pub config_path: String,
    pub state_dir: Option<String>,
    pub host_ram_gb: Option<u64>,
    pub checks: Vec<DoctorCheck>,
}

fn ok(id: &str, detail: impl Into<String>) -> DoctorCheck {
    DoctorCheck {
        id: id.into(),
        status: "ok",
        detail: detail.into(),
        fix: None,
    }
}

fn warn(id: &str, detail: impl Into<String>, fix: impl Into<String>) -> DoctorCheck {
    DoctorCheck {
        id: id.into(),
        status: "warn",
        detail: detail.into(),
        fix: Some(fix.into()),
    }
}

fn fail(id: &str, detail: impl Into<String>, fix: impl Into<String>) -> DoctorCheck {
    DoctorCheck {
        id: id.into(),
        status: "fail",
        detail: detail.into(),
        fix: Some(fix.into()),
    }
}

pub fn run(explicit_config: Option<PathBuf>, profile_override: Option<&str>) -> DoctorReport {
    let mut checks = Vec::new();
    let host_ram_gb = daemon::host_ram_bytes().map(|b| (b + (GIB / 2)) / GIB);
    // Models are sized by system memory plus a graphics card's own.
    let ram_bytes = daemon::model_memory_bytes();
    let state_dir = daemon::state_dir().map(|p| p.display().to_string());

    let resolved_path = match config::resolve_path(explicit_config) {
        Ok(p) => p,
        Err(e) => {
            checks.push(fail(
                "config",
                format!("Cannot resolve config path: {e}"),
                "Set TURNQ_CONFIG=/path/to/config.toml or pass --config FILE.",
            ));
            return DoctorReport {
                schema_version: 1,
                ok: false,
                config_path: String::new(),
                state_dir,
                host_ram_gb,
                checks,
            };
        }
    };
    let config_path_str = resolved_path.display().to_string();

    // 1. Hardware summary
    let hw_rec = daemon::recommended_hardware();
    match host_ram_gb {
        Some(gb) => {
            let detected = match daemon::memory_summary() {
                Some(summary) if !crate::gpu::dedicated().is_empty() => summary,
                _ => format!("{gb} GB unified RAM"),
            };
            checks.push(ok(
                "hardware",
                format!(
                    "{detected} detected · recommended: {} @ {}K ctx",
                    hw_rec.label,
                    hw_rec.default_context_tokens / 1024
                ),
            ))
        }
        None => checks.push(warn(
            "hardware",
            "Could not detect host RAM; using conservative 32K context fallback.",
            "Set context_tokens explicitly in config.toml if needed.",
        )),
    }

    // The shell the model's commands run in matters on Windows only.
    match crate::shell::current() {
        crate::shell::Shell::Sh => {}
        crate::shell::Shell::GitBash(bash) => checks.push(ok(
            "shell",
            format!("Commands run in Git Bash ({})", bash.display()),
        )),
        crate::shell::Shell::Cmd => checks.push(warn(
            "shell",
            "Git for Windows was not found, so commands run in cmd.exe. Models write POSIX commands and many of them fail there.",
            "Install Git for Windows from https://git-scm.com/download/win, or set TURNQ_SHELL=cmd to keep cmd.exe on purpose.",
        )),
    }

    // 2. Configuration schema & active profile
    let loaded_cfg = match Config::load(Some(resolved_path.clone())) {
        Ok(cfg) => {
            checks.push(ok(
                "config",
                format!(
                    "Valid schema=1 config at {} ({} profile(s), default={:?})",
                    config_path_str,
                    cfg.profiles.len(),
                    cfg.default_profile.as_deref().unwrap_or("(none)")
                ),
            ));
            Some(cfg)
        }
        Err(err) => {
            checks.push(fail(
                "config",
                err,
                "Run `turnq setup` or `turnq install kern@27B` to create a valid configuration.",
            ));
            None
        }
    };

    if let Some(cfg) = loaded_cfg {
        match cfg.initial_profile(profile_override) {
            Ok(pname) => {
                let profile = &cfg.profiles[pname];
                match cfg.backend(profile) {
                    Ok(backend) => {
                        checks.push(ok(
                            "profile_backend",
                            format!(
                                "Profile '{}' ({}, model '{}') validated cleanly.",
                                pname,
                                profile.provider.label(),
                                profile.model
                            ),
                        ));
                        inspect_backend(&mut checks, pname, &profile.model, &backend, ram_bytes);
                    }
                    Err(err) => {
                        checks.push(fail(
                            "profile_backend",
                            format!("Profile '{pname}' failed validation: {err}"),
                            "Fix the profile in config.toml or re-run `turnq install` / `turnq setup`.",
                        ));
                    }
                }
            }
            Err(err) => {
                checks.push(fail(
                    "profile_backend",
                    err,
                    "Pass `--profile NAME` or set `default_profile` in config.toml.",
                ));
            }
        }
        let registered = cfg.registered_adapters();
        if !registered.is_empty() && !checks.iter().any(|c| c.id == "adapters") {
            let missing: Vec<String> = registered
                .iter()
                .filter(|(_, path)| !path.exists())
                .map(|(name, path)| format!("{name} ({})", path.display()))
                .collect();
            if missing.is_empty() {
                checks.push(ok(
                    "adapters",
                    format!(
                        "{} configured LoRA adapter(s) present on disk.",
                        registered.len()
                    ),
                ));
            } else {
                checks.push(fail(
                    "adapters",
                    format!("Missing configured LoRA adapter(s): {}", missing.join(", ")),
                    "Re-pull or re-train the missing adapter(s), or remove stale [adapters.*] entries.",
                ));
            }
        }
    }

    // 3. Daemon status
    let st = daemon::status();
    if st.running {
        checks.push(ok(
            "daemon",
            format!(
                "Resident local engine running (pid {}, port {}, model {}, ctx {}).",
                st.pid.unwrap_or(0),
                st.port.unwrap_or(0),
                st.model.as_deref().unwrap_or("?"),
                st.context_tokens.unwrap_or(0)
            ),
        ));
    } else {
        checks.push(ok(
            "daemon",
            "Local engine daemon stopped (will auto-start and pre-warm on next `turnq` launch).",
        ));
    }

    // 4. MoxxyLabs Portal credentials check (one refresh call when the cached token has expired)
    match portal::whoami() {
        Ok(who) if who.authenticated => {
            let seat = if who.has_dev_seat {
                "dev seat active"
            } else {
                "no dev seat"
            };
            if who.expired {
                checks.push(warn(
                    "auth",
                    format!(
                        "Cached MoxxyLabs token expired ({}, {seat}); offline local inference still works.",
                        who.email.as_deref().unwrap_or("signed-in user")
                    ),
                    "Run `turnq login` before pulling new registry updates.",
                ));
            } else {
                checks.push(ok(
                    "auth",
                    format!(
                        "Authenticated offline token for {} (org={}, {seat}).",
                        who.email.as_deref().unwrap_or("user"),
                        who.org_slug.as_deref().unwrap_or("-")
                    ),
                ));
            }
        }
        _ => {
            checks.push(ok(
                "auth",
                "Not logged in to MoxxyLabs Portal (offline BYO / local models work without login).",
            ));
        }
    }

    let ok_all = checks.iter().all(|c| c.status != "fail");
    DoctorReport {
        schema_version: 1,
        ok: ok_all,
        config_path: config_path_str,
        state_dir,
        host_ram_gb,
        checks,
    }
}

fn inspect_backend(
    checks: &mut Vec<DoctorCheck>,
    profile_name: &str,
    model_name: &str,
    backend: &Backend,
    ram_bytes: Option<u64>,
) {
    let (model_file, context_tokens, adapters, options) = match backend {
        Backend::Strata {
            model_file,
            context_tokens,
            adapters,
            options,
            ..
        } => {
            if crate::embedded_engine::supported_on_this_platform() {
                checks.push(ok("engine", crate::embedded_engine::status_summary()));
            } else {
                checks.push(warn(
                    "engine",
                    "Profile uses `provider = \"strata\"`, which targets Windows and Linux x86_64.",
                    "On macOS Apple Silicon, use `provider = \"llama.cpp\"` with Metal llama-server (`turnq engine install`).",
                ));
            }
            (model_file, context_tokens, adapters, options)
        }
        Backend::Llama {
            engine,
            model_file,
            context_tokens,
            adapters,
            options,
            ..
        } => {
            // Engine binary presence & version probe
            let engine_str = engine.to_string_lossy();
            if install::is_engine_on_path(&engine_str) {
                let ver = Command::new(engine)
                    .arg("--version")
                    .stdin(Stdio::null())
                    .output()
                    .ok()
                    .and_then(|o| {
                        let raw = if !o.stdout.is_empty() {
                            String::from_utf8_lossy(&o.stdout).into_owned()
                        } else {
                            String::from_utf8_lossy(&o.stderr).into_owned()
                        };
                        raw.lines()
                            .find(|l| !l.trim().is_empty())
                            .map(|l| l.trim().to_owned())
                    })
                    .unwrap_or_else(|| "found".into());
                checks.push(ok("engine", format!("{} ({ver})", engine.display())));
                if let Some(record) = crate::engine_install::installed() {
                    if record.server == *engine && !record.is_current() {
                        checks.push(warn(
                            "engine_version",
                            format!(
                                "The engine TurnQ installed is older than llama.cpp {}.",
                                crate::engine_install::LLAMA_VERSION
                            ),
                            "Run `turnq engine install` to update it.",
                        ));
                    }
                }
            } else {
                checks.push(fail(
                    "engine",
                    format!("Managed engine binary not found: {}", engine.display()),
                    format!(
                        "Install llama.cpp (`{}`) or update `engine` in config.toml.",
                        crate::engine_install::install_hint()
                    ),
                ));
            }
            (model_file, context_tokens, adapters, options)
        }
        _ => return,
    };

    // Model file existence, size, hardware context check, and MTP tensor capability
    match model_file.metadata() {
        Ok(meta) if meta.is_file() => {
            let bytes = meta.len();
            let gb = (bytes as f64) / (GIB as f64);
            let hint = format!("{model_name} {}", model_file.display());
            let family = ModelFamily::from_hint(&hint, Some(bytes));
            let has_mtp = hardware::gguf_has_mtp_tensors(model_file);
            checks.push(ok(
                "model_artifact",
                format!(
                    "{} ({gb:.2} GB, mtp_tensors={has_mtp})",
                    model_file.display()
                ),
            ));

            let effective_ram =
                daemon::context_memory_for_backend(backend.is_strata(), family).or(ram_bytes);
            let eff_ctx = hardware::effective_context_tokens(
                *context_tokens,
                effective_ram,
                Some(bytes),
                family,
                options.kv_cache_type.as_deref(),
                options.parallel_sessions,
            );
            if eff_ctx < *context_tokens {
                checks.push(warn(
                    "context_sizing",
                    format!(
                        "Profile '{profile_name}' configures context_tokens={context_tokens}, clamped to {eff_ctx} for host RAM / native model limit."
                    ),
                    "Set context_tokens = \"auto\" in config.toml (or run /context auto) to size it for this machine.".to_owned(),
                ));
            } else {
                checks.push(ok(
                    "context_sizing",
                    format!("context_tokens={context_tokens} fits safely within host RAM and native model limit."),
                ));
            }

            let configured_spec = options.spec_type.as_deref().unwrap_or("off");
            if has_mtp && configured_spec != "draft-mtp" && !configured_spec.starts_with("draft-") {
                checks.push(warn(
                    "speculation",
                    format!(
                        "spec_type={configured_spec}, but GGUF includes built-in MTP tensors (draft-mtp gives ~2.4x faster decode)."
                    ),
                    "Set `spec_type = \"draft-mtp\"` on this profile to enable native MTP drafting.",
                ));
            } else {
                checks.push(ok(
                    "speculation",
                    format!("spec_type={configured_spec} (mtp_tensors={has_mtp})."),
                ));
            }
        }
        _ => {
            checks.push(fail(
                "model_artifact",
                format!(
                    "Configured GGUF model file is missing: {}",
                    model_file.display()
                ),
                "Re-run `turnq install` or point `[models.*].file` to an existing GGUF.",
            ));
        }
    }

    // Adapter files
    if !adapters.is_empty() {
        let missing: Vec<String> = adapters
            .iter()
            .filter(|a| !a.path.is_file())
            .map(|a| format!("{} ({})", a.alias, a.path.display()))
            .collect();
        if missing.is_empty() {
            checks.push(ok(
                "adapters",
                format!("{} VELM LoRA adapter(s) present on disk.", adapters.len()),
            ));
        } else {
            checks.push(fail(
                "adapters",
                format!("Missing LoRA adapter file(s): {}", missing.join(", ")),
                "Re-pull the missing adapter(s) with `turnq install` or `turnq pull`.",
            ));
        }
    }
}

pub fn render(report: &DoctorReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "TurnQ Doctor ({})\n",
        if report.ok { "HEALTHY" } else { "ISSUES FOUND" }
    ));
    out.push_str(&format!("  config: {}\n", report.config_path));
    if let Some(sd) = &report.state_dir {
        out.push_str(&format!("  state:  {sd}\n"));
    }
    out.push('\n');
    for c in &report.checks {
        let badge = match c.status {
            "ok" => "OK  ",
            "warn" => "WARN",
            _ => "FAIL",
        };
        out.push_str(&format!("  [{badge}] {}: {}\n", c.id, c.detail));
        if let Some(fix) = &c.fix {
            out.push_str(&format!("         Fix: {fix}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn doctor_reports_healthy_demo_config_and_fails_missing_config() {
        let mut r = [0u8; 4];
        let _ = getrandom::fill(&mut r);
        let dir = std::env::temp_dir().join(format!("turnq-doctor-{:08x}", u32::from_ne_bytes(r)));
        fs::create_dir_all(&dir).unwrap();

        let missing = run(Some(dir.join("missing.toml")), None);
        assert!(!missing.ok);
        assert!(missing
            .checks
            .iter()
            .any(|c| c.id == "config" && c.status == "fail"));

        let cfg = dir.join("config.toml");
        fs::write(
            &cfg,
            "schema = 1\ndefault_profile = \"demo\"\n\n[profiles.demo]\nprovider = \"demo\"\nmodel = \"offline-demo\"\n",
        )
        .unwrap();
        let healthy = run(Some(cfg), None);
        assert!(healthy.ok, "unexpected failure: {:?}", healthy.checks);
        assert!(healthy
            .checks
            .iter()
            .any(|c| c.id == "profile_backend" && c.status == "ok"));

        // Built-in Strata profile with an existing GGUF model passes config/artifact checks.
        let gguf = dir.join("Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf");
        fs::write(&gguf, b"GGUF doctor strata fixture").unwrap();
        let strata_cfg = dir.join("strata.toml");
        let gguf_escaped = gguf.display().to_string().replace('\\', "\\\\");
        fs::write(
            &strata_cfg,
            format!(
                "schema = 1\ndefault_profile = \"kern\"\n\n[models.kern-qwen4]\nfile = \"{gguf_escaped}\"\n\n[profiles.kern]\nprovider = \"strata\"\nmodel = \"kern-qwen4\"\ncontext_tokens = 32768\nkv_cache_type = \"q4\"\n"
            ),
        )
        .unwrap();
        let strata_report = run(Some(strata_cfg), None);
        assert!(
            strata_report.ok,
            "unexpected failure: {:?}",
            strata_report.checks
        );
        assert!(strata_report
            .checks
            .iter()
            .any(|c| c.id == "profile_backend" && c.status == "ok"));
        assert!(strata_report.checks.iter().any(|c| c.id == "engine"));
        assert!(strata_report
            .checks
            .iter()
            .any(|c| c.id == "model_artifact" && c.status == "ok"));

        let _ = fs::remove_dir_all(&dir);
    }
}
