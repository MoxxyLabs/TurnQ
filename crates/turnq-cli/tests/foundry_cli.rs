use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn turnq_bin() -> &'static str {
    env!("CARGO_BIN_EXE_turnq")
}

struct FoundrySandbox {
    root: PathBuf,
    creds: PathBuf,
    foundry_dir: PathBuf,
    repo_dir: PathBuf,
}

impl FoundrySandbox {
    fn new(tag: &str) -> Self {
        let mut r = [0u8; 4];
        getrandom::fill(&mut r).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-foundry-cli-{tag}-{:08x}",
            u32::from_ne_bytes(r)
        ));
        let creds = root.join("credentials.json");
        let foundry_dir = root.join("foundry");
        let repo_dir = root.join("sample_repo");
        fs::create_dir_all(&repo_dir).unwrap();
        Self {
            root,
            creds,
            foundry_dir,
            repo_dir,
        }
    }

    fn write_credentials(&self, claims: Value, has_foundry_access: bool) {
        let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"EdDSA","typ":"JWT"}"#);
        let payload = URL_SAFE_NO_PAD.encode(claims.to_string());
        let jwt = format!("{header}.{payload}.sig");
        let creds_json = json!({
            "schema_version": 1,
            "portal_url": "https://portal.moxxylabs.com",
            "token_type": "Bearer",
            "entitlement_jwt": jwt,
            "refresh_token": "rt_test",
            "expires_at_unix": 4_102_444_800u64,
            "saved_at_unix": 1_700_000_000u64,
            "org_slug": claims["org_slug"],
            "has_dev_seat": true,
            "has_foundry_access": has_foundry_access,
        });
        fs::write(
            &self.creds,
            serde_json::to_string_pretty(&creds_json).unwrap(),
        )
        .unwrap();
    }

    fn cmd(&self, args: &[&str]) -> Command {
        let mut c = Command::new(turnq_bin());
        c.env("TURNQ_CREDENTIALS_PATH", &self.creds)
            .env("TURNQ_FOUNDRY_DIR", &self.foundry_dir)
            .args(args);
        c
    }
}

impl Drop for FoundrySandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn foundry_is_gated_without_login_and_without_foundry_entitlement() {
    let sb = FoundrySandbox::new("gated");

    // 1. Unauthenticated user cannot install Foundry.
    let out = sb.cmd(&["foundry", "install"]).output().unwrap();
    assert!(!out.status.success(), "expected failure without login");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("turnq login") || stderr.contains("Not signed in"),
        "stderr was: {stderr}"
    );
    assert!(!sb.foundry_dir.join("manifest.json").exists());

    // 2. Signed-in user WITHOUT foundry entitlement cannot install Foundry.
    sb.write_credentials(
        json!({
            "sub": "usr_free",
            "email": "free@example.com",
            "org_slug": "starter",
            "plan_tier": "pro",
            "entitlements": ["registry"],
            "foundry_access": false,
            "exp": 4_102_444_800u64
        }),
        false,
    );

    let denied = sb.cmd(&["foundry", "install"]).output().unwrap();
    assert!(
        !denied.status.success(),
        "expected failure without foundry entitlement"
    );
    let denied_err = String::from_utf8_lossy(&denied.stderr);
    assert!(
        denied_err.contains("Foundry access"),
        "stderr was: {denied_err}"
    );
    assert!(!sb.foundry_dir.join("manifest.json").exists());

    // Status remains readable and reports has_access=false, installed=false, plus disclaimer.
    let status_out = sb.cmd(&["foundry", "status", "--json"]).output().unwrap();
    assert!(status_out.status.success(), "{status_out:?}");
    let status: Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert_eq!(status["has_access"], false);
    assert_eq!(status["installed"], false);
    assert_eq!(status["hardware"]["rag_supported"], true);
    assert!(status["hardware"]["disclaimer"]
        .as_str()
        .unwrap()
        .contains("Foundry Index (RAG)"));
}

#[test]
fn foundry_install_index_search_list_remove_and_uninstall_e2e() {
    let sb = FoundrySandbox::new("e2e");

    // Seed sample code + docs repository.
    fs::create_dir_all(sb.repo_dir.join("src")).unwrap();
    fs::create_dir_all(sb.repo_dir.join("docs")).unwrap();
    fs::write(
        sb.repo_dir.join("src/billing.rs"),
        r#"
/// Computes monthly quota cap for an enterprise workspace.
pub fn resolve_billing_quota(tier: &str, seats: u32) -> u64 {
    match tier {
        "enterprise" => (seats as u64) * 50_000,
        _ => (seats as u64) * 10_000,
    }
}
"#,
    )
    .unwrap();
    fs::write(
        sb.repo_dir.join("docs/policies.md"),
        r#"# Billing & SLA Policy

## Refund Window

Customers may request a full SLA refund within 14 calendar days when uptime drops below 99.9%.
"#,
    )
    .unwrap();

    // Grant Foundry entitlement on the account JWT.
    sb.write_credentials(
        json!({
            "sub": "usr_foundry",
            "email": "founder@moxxylabs.com",
            "org_slug": "moxxy",
            "plan_tier": "foundry",
            "entitlements": ["foundry"],
            "foundry_access": true,
            "exp": 4_102_444_800u64
        }),
        true,
    );

    // 1. Install Foundry.
    let install = sb.cmd(&["foundry", "install", "--json"]).output().unwrap();
    assert!(install.status.success(), "{install:?}");
    let install_json: Value = serde_json::from_slice(&install.stdout).unwrap();
    assert_eq!(install_json["status"], "installed");
    assert_eq!(install_json["manifest"]["email"], "founder@moxxylabs.com");
    assert_eq!(install_json["hardware"]["rag_supported"], true);
    assert!(sb.foundry_dir.join("manifest.json").is_file());

    // 2. Verify status reports installed + manifest.
    let status_out = sb.cmd(&["foundry", "status", "--json"]).output().unwrap();
    assert!(status_out.status.success(), "{status_out:?}");
    let status: Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert_eq!(status["has_access"], true);
    assert_eq!(status["installed"], true);
    assert_eq!(status["manifest"]["org_slug"], "moxxy");

    // 3. Index the sample repository (0 GPU BM25).
    let index_out = sb
        .cmd(&[
            "foundry",
            "index",
            sb.repo_dir.to_str().unwrap(),
            "--name",
            "demo-repo",
            "--no-git",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(index_out.status.success(), "{index_out:?}");
    let summary: Value = serde_json::from_slice(&index_out.stdout).unwrap();
    assert_eq!(summary["name"], "demo-repo");
    assert_eq!(summary["files_count"], 2);
    assert!(summary["chunks_count"].as_u64().unwrap() >= 2);

    // 4. List indexes.
    let list_out = sb.cmd(&["foundry", "list", "--json"]).output().unwrap();
    assert!(list_out.status.success(), "{list_out:?}");
    let list: Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["name"], "demo-repo");

    // 5. Search code symbol.
    let code_search = sb
        .cmd(&[
            "foundry",
            "search",
            "resolve_billing_quota enterprise seats",
            "--index",
            "demo-repo",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(code_search.status.success(), "{code_search:?}");
    let hits: Value = serde_json::from_slice(&code_search.stdout).unwrap();
    let arr = hits.as_array().unwrap();
    assert!(!arr.is_empty(), "expected hits for resolve_billing_quota");
    assert_eq!(arr[0]["path"], "src/billing.rs");
    assert_eq!(arr[0]["symbol"], "resolve_billing_quota");

    // 6. Search documentation section.
    let doc_search = sb
        .cmd(&[
            "foundry",
            "search",
            "SLA refund 14 calendar days",
            "--index",
            "demo-repo",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(doc_search.status.success(), "{doc_search:?}");
    let doc_hits: Value = serde_json::from_slice(&doc_search.stdout).unwrap();
    let doc_arr = doc_hits.as_array().unwrap();
    assert!(!doc_arr.is_empty(), "expected hits for SLA refund policy");
    assert_eq!(doc_arr[0]["path"], "docs/policies.md");

    // 7. Remove index.
    let rm = sb
        .cmd(&["foundry", "remove", "demo-repo"])
        .output()
        .unwrap();
    assert!(rm.status.success(), "{rm:?}");
    let list_after = sb.cmd(&["foundry", "list", "--json"]).output().unwrap();
    let list_after_json: Value = serde_json::from_slice(&list_after.stdout).unwrap();
    assert!(list_after_json.as_array().unwrap().is_empty());

    // 8. Uninstall Foundry cleanly.
    let uninstall = sb
        .cmd(&["foundry", "uninstall", "--purge"])
        .output()
        .unwrap();
    assert!(uninstall.status.success(), "{uninstall:?}");
    assert!(!sb.foundry_dir.join("manifest.json").exists());
}

#[test]
fn foundry_doc_packs_list_and_search_work_offline_from_installed_cache() {
    let sb = FoundrySandbox::new("docpacks");

    // 1. A clean sandbox embeds 0 built-in packs and prints the signed-registry migration hint.
    let empty_json = sb.cmd(&["foundry", "packs", "--json"]).output().unwrap();
    assert!(empty_json.status.success(), "{empty_json:?}");
    let empty_packs: Value = serde_json::from_slice(&empty_json.stdout).unwrap();
    assert!(
        empty_packs.as_array().unwrap().is_empty(),
        "expected 0 embedded packs in clean sandbox, got {empty_packs}"
    );
    let empty_txt = sb.cmd(&["foundry", "packs"]).output().unwrap();
    assert!(empty_txt.status.success(), "{empty_txt:?}");
    let empty_stdout = String::from_utf8_lossy(&empty_txt.stdout);
    assert!(empty_stdout.contains("turnq pack sync"), "{empty_stdout}");

    // 2. Once packs are installed into TURNQ_FOUNDRY_DIR/packs/ (as `turnq pull` / `pack pull` does),
    //    listing and BM25 search work 100% offline without login or GPU.
    let pdir = sb.foundry_dir.join("packs");
    fs::create_dir_all(&pdir).unwrap();
    fs::write(
        pdir.join("threejs.json"),
        serde_json::to_string_pretty(&json!({
            "name": "threejs",
            "title": "Three.js r170+",
            "version": "0.170+",
            "ecosystem": "npm",
            "semver_range": ">=0.165.0",
            "packages": ["three"],
            "files": [],
            "chunks": [{
                "path": "packs/threejs/card-a.md",
                "kind": "doc",
                "symbol": "WebGPURenderer init TSL MeshStandardNodeMaterial",
                "start_line": 0,
                "end_line": 0,
                "content": "Import WebGPURenderer from three/webgpu and await renderer.init() before rendering."
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(pdir.join("threejs.sig.json"), "{}\n").unwrap();

    let list_out = sb.cmd(&["foundry", "packs", "--json"]).output().unwrap();
    assert!(list_out.status.success(), "{list_out:?}");
    let packs: Value = serde_json::from_slice(&list_out.stdout).unwrap();
    let arr = packs.as_array().unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["name"], "threejs");
    assert_eq!(arr[0]["source"], "registry");

    let search_out = sb
        .cmd(&[
            "foundry",
            "packs",
            "search",
            "WebGPURenderer init TSL MeshStandardNodeMaterial",
            "--pack",
            "threejs",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(search_out.status.success(), "{search_out:?}");
    let hits: Value = serde_json::from_slice(&search_out.stdout).unwrap();
    let hit_arr = hits.as_array().unwrap();
    assert!(!hit_arr.is_empty(), "expected threejs doc pack hit");
    assert_eq!(hit_arr[0]["index"], "threejs");
    assert!(hit_arr[0]["symbol"]
        .as_str()
        .unwrap()
        .contains("WebGPURenderer"));
    assert!(hit_arr[0]["matched_terms"].as_u64().unwrap() >= 2);
}

#[test]
fn turnq_pack_cli_list_search_and_bundle_metadata_work() {
    let sb = FoundrySandbox::new("pack-cli");

    let help = sb.cmd(&["pack", "--help"]).output().unwrap();
    assert!(help.status.success(), "{help:?}");
    let help_str = String::from_utf8_lossy(&help.stdout);
    assert!(help_str.contains("turnq pack pull"), "{help_str}");
    assert!(help_str.contains("turnq pack sync"), "{help_str}");

    let pdir = sb.foundry_dir.join("packs");
    fs::create_dir_all(&pdir).unwrap();
    fs::write(
        pdir.join("nextjs16.json"),
        serde_json::to_string_pretty(&json!({
            "name": "nextjs16",
            "title": "Next.js 16.x",
            "version": "16.x",
            "ecosystem": "npm",
            "semver_range": ">=16.0.0 <17.0.0",
            "packages": ["next"],
            "files": ["next.config.*"],
            "recommended_lora": {
                "slug": "mod-nextjs16-jsts-qwen4",
                "version": "0.2.0",
                "scale": 1.0,
                "when_thinking_off_only": false
            },
            "chunks": [{
                "path": "packs/nextjs16/card-a.md",
                "kind": "doc",
                "symbol": "proxy.ts replaces middleware.ts",
                "start_line": 0,
                "end_line": 0,
                "content": "Next.js 16 uses proxy.ts instead of middleware.ts."
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        pdir.join("zod4.json"),
        serde_json::to_string_pretty(&json!({
            "name": "zod4",
            "title": "Zod 4.x",
            "version": "4.x",
            "ecosystem": "npm",
            "semver_range": ">=4.0.0 <5.0.0",
            "packages": ["zod"],
            "files": [],
            "chunks": [{
                "path": "packs/zod4/card-a.md",
                "kind": "doc",
                "symbol": "z.treeifyError z.flattenError",
                "start_line": 0,
                "end_line": 0,
                "content": "Use z.treeifyError(err) and z.flattenError(err) in Zod 4."
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    let list = sb.cmd(&["pack", "list", "--json"]).output().unwrap();
    assert!(list.status.success(), "{list:?}");
    let packs: Value = serde_json::from_slice(&list.stdout).unwrap();
    let next = packs
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "nextjs16")
        .expect("missing nextjs16 pack");
    assert_eq!(next["ecosystem"], "npm");
    assert_eq!(next["semver_range"], ">=16.0.0 <17.0.0");
    assert_eq!(next["recommended_lora"]["slug"], "mod-nextjs16-jsts-qwen4");
    assert_eq!(next["recommended_lora"]["version"], "0.2.0");

    let search = sb
        .cmd(&[
            "pack",
            "search",
            "z.treeifyError z.flattenError",
            "--pack",
            "zod4",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(search.status.success(), "{search:?}");
    let hits: Value = serde_json::from_slice(&search.stdout).unwrap();
    let arr = hits.as_array().unwrap();
    assert!(!arr.is_empty());
    assert_eq!(arr[0]["index"], "zod4");
    assert!(arr[0]["symbol"].as_str().unwrap().contains("treeifyError"));
}
