use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn turnq_bin() -> &'static str {
    env!("CARGO_BIN_EXE_turnq")
}

struct Sandbox {
    root: PathBuf,
    home: PathBuf,
    xdg_data: PathBuf,
    cfg: PathBuf,
}

impl Sandbox {
    fn new(tag: &str) -> Self {
        let mut r = [0u8; 4];
        getrandom::fill(&mut r).unwrap();
        let root =
            std::env::temp_dir().join(format!("turnq-models-{tag}-{:08x}", u32::from_ne_bytes(r)));
        let home = root.join("home");
        let xdg_data = root.join("xdg_data");
        let cfg = root.join("config.toml");
        fs::create_dir_all(home.join(".turnq").join("adapters")).unwrap();
        fs::create_dir_all(xdg_data.join("turnq").join("models")).unwrap();
        Self {
            root,
            home,
            xdg_data,
            cfg,
        }
    }

    fn adapters_dir(&self) -> PathBuf {
        self.home.join(".turnq").join("adapters")
    }

    fn models_dir(&self) -> PathBuf {
        self.xdg_data.join("turnq").join("models")
    }

    fn cmd(&self, args: &[&str]) -> Command {
        let mut c = Command::new(turnq_bin());
        c.env("HOME", &self.home)
            .env("USERPROFILE", &self.home)
            .env("XDG_DATA_HOME", &self.xdg_data)
            .env("LOCALAPPDATA", &self.xdg_data)
            .arg("--config")
            .arg(&self.cfg)
            .args(args);
        c
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn write_bytes(path: &Path, size: usize) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    fs::write(path, vec![b'G'; size]).unwrap();
}

#[test]
fn models_list_prune_and_rm_manage_storage_safely_and_keep_config_valid() {
    let sb = Sandbox::new("e2e");

    // Active managed base model (v2) inside ~/.turnq/adapters
    let active_base = sb
        .adapters_dir()
        .join("kern-27b-q3/2.0.0/KERN-27B-Q3_K_M.gguf");
    let active_base_manifest = active_base.parent().unwrap().join("manifest.json");
    write_bytes(&active_base, 2048);
    fs::write(&active_base_manifest, r#"{"slug":"kern-27b-q3"}"#).unwrap();

    // Old unused version (v1) inside ~/.turnq/adapters -> should be pruned!
    let old_base = sb
        .adapters_dir()
        .join("kern-27b-q4/1.0.0/KERN-27B-Q4_K_M.gguf");
    let old_base_manifest = old_base.parent().unwrap().join("manifest.json");
    write_bytes(&old_base, 4096);
    fs::write(&old_base_manifest, r#"{"slug":"kern-27b-q4"}"#).unwrap();

    // Active VELM adapter inside ~/.turnq/adapters
    let active_adapter = sb
        .adapters_dir()
        .join("kern-27b-nextjs16/1.0.0/mod-nextjs16.gguf");
    let active_adapter_manifest = active_adapter.parent().unwrap().join("manifest.json");
    write_bytes(&active_adapter, 512);
    fs::write(&active_adapter_manifest, r#"{"slug":"kern-27b-nextjs16"}"#).unwrap();

    // Active drafter & orphaned files in ~/.local/share/turnq/models
    let active_draft = sb.models_dir().join("Qwen3.8-27B-DFlash2-Q4_K_M.gguf");
    let orphan_gguf = sb.models_dir().join("old-hf-model.gguf");
    let partial_dl = sb.models_dir().join("aborted.gguf.part");
    write_bytes(&active_draft, 1024);
    write_bytes(&orphan_gguf, 3000);
    write_bytes(&partial_dl, 777);

    // External BYO model outside managed roots -> must NEVER be deleted by rm or prune
    let external_byo = sb.root.join("user_byo_weights.gguf");
    write_bytes(&external_byo, 1500);

    let toml = format!(
        r#"schema = 1
default_profile = "kern-27b"

[models.kern-27b-q3]
file = '{}'

[models.byo-14b]
file = '{}'

[adapters.nextjs16]
file = '{}'
base = "kern-27b-q3"

[profiles.kern-27b]
provider = "llama.cpp"
engine = "llama-server"
model = "kern-27b-q3"
context_tokens = 32768
tools = true
adapters = ["nextjs16"]
spec_type = "draft-dflash2"
spec_draft_model = '{}'

[profiles.kern-27b.lora_routing]
default = "nextjs16"
model_select = true

[[profiles.kern-27b.lora_routing.rules]]
adapter = "nextjs16"
files = ["next.config.*"]

[profiles.byo]
provider = "llama.cpp"
engine = "llama-server"
model = "byo-14b"
context_tokens = 16384

[profiles.demo]
provider = "demo"
model = "offline-demo"
"#,
        active_base.display(),
        external_byo.display(),
        active_adapter.display(),
        active_draft.display(),
    );
    fs::write(&sb.cfg, toml).unwrap();

    // 1. `models list --json` reports configured + orphan items accurately
    let list_out = sb.cmd(&["models", "list", "--json"]).output().unwrap();
    assert!(list_out.status.success(), "{list_out:?}");
    let list_json: Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(list_json["models"].as_array().unwrap().len(), 2);
    assert_eq!(list_json["adapters"].as_array().unwrap().len(), 1);
    assert_eq!(list_json["drafters"].as_array().unwrap().len(), 1);
    // Orphans: old_base (4096) + old_base_manifest + orphan_gguf (3000) + partial_dl (777)
    assert_eq!(
        list_json["orphans"].as_array().unwrap().len(),
        4,
        "{list_json}"
    );

    // 2. Non-interactive `models prune` without `--yes` refuses safely (exit 2)
    let refused = sb.cmd(&["models", "prune"]).output().unwrap();
    assert_eq!(refused.status.code(), Some(2));
    assert!(old_base.exists());
    assert!(orphan_gguf.exists());
    assert!(partial_dl.exists());

    // 3. `models prune --dry-run --json` previews without deleting
    let dry = sb
        .cmd(&["models", "prune", "--dry-run", "--json"])
        .output()
        .unwrap();
    assert!(dry.status.success(), "{dry:?}");
    let dry_json: Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(dry_json["dry_run"], true);
    assert_eq!(dry_json["files"].as_array().unwrap().len(), 4);
    assert!(old_base.exists() && orphan_gguf.exists() && partial_dl.exists());

    // 4. `models prune --yes --json` deletes ONLY unreferenced/partial files & empty dirs
    let pruned = sb
        .cmd(&["models", "prune", "--yes", "--json"])
        .output()
        .unwrap();
    assert!(pruned.status.success(), "{pruned:?}");
    let pruned_json: Value = serde_json::from_slice(&pruned.stdout).unwrap();
    assert_eq!(pruned_json["dry_run"], false);
    assert_eq!(pruned_json["files"].as_array().unwrap().len(), 4);
    assert!(!old_base.exists());
    assert!(!old_base_manifest.exists());
    assert!(!old_base.parent().unwrap().exists());
    assert!(!orphan_gguf.exists());
    assert!(!partial_dl.exists());
    // Active items + external BYO stay completely untouched
    assert!(active_base.exists() && active_base_manifest.exists());
    assert!(active_adapter.exists() && active_adapter_manifest.exists());
    assert!(active_draft.exists());
    assert!(external_byo.exists());

    // 5. `models rm nextjs16 --json` removes adapter + cleans lora_routing + deletes managed file
    let rm_ad = sb
        .cmd(&["models", "rm", "nextjs16", "--json"])
        .output()
        .unwrap();
    assert!(rm_ad.status.success(), "{rm_ad:?}");
    let rm_ad_json: Value = serde_json::from_slice(&rm_ad.stdout).unwrap();
    assert_eq!(rm_ad_json["kind"], "adapter");
    assert_eq!(rm_ad_json["freed_bytes"], 512);
    assert!(!active_adapter.exists());
    assert!(!active_adapter_manifest.exists());
    // Config must remain completely valid (`turnq doctor` config check passes)
    let doc1 = sb.cmd(&["doctor", "--json"]).output().unwrap();
    let doc1_json: Value = serde_json::from_slice(&doc1.stdout).unwrap();
    let status_of = |j: &Value, id: &str| {
        j["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"] == id)
            .and_then(|c| c["status"].as_str())
            .map(ToOwned::to_owned)
    };
    assert_eq!(
        status_of(&doc1_json, "config").as_deref(),
        Some("ok"),
        "{doc1_json}"
    );
    assert_eq!(
        status_of(&doc1_json, "profile_backend").as_deref(),
        Some("ok"),
        "{doc1_json}"
    );

    // 6. `models rm kern-27b` (by profile name!) deletes base model and updates default_profile
    let rm_mod = sb
        .cmd(&["models", "rm", "kern-27b", "--json"])
        .output()
        .unwrap();
    assert!(rm_mod.status.success(), "{rm_mod:?}");
    let rm_mod_json: Value = serde_json::from_slice(&rm_mod.stdout).unwrap();
    assert_eq!(rm_mod_json["kind"], "model");
    assert_eq!(rm_mod_json["freed_bytes"], 2048);
    assert_eq!(rm_mod_json["new_default_profile"], "byo");
    assert!(!active_base.exists());

    // Now the formerly referenced DFlash drafter is unreferenced -> prune frees it!
    let pruned2 = sb
        .cmd(&["models", "prune", "--yes", "--json"])
        .output()
        .unwrap();
    assert!(pruned2.status.success(), "{pruned2:?}");
    let pruned2_json: Value = serde_json::from_slice(&pruned2.stdout).unwrap();
    assert_eq!(pruned2_json["freed_bytes"], 1024);
    assert!(!active_draft.exists());

    // 7. `models delete byo-14b --json` removes config entry but NEVER deletes external BYO file!
    let rm_ext = sb
        .cmd(&["models", "delete", "byo-14b", "--json"])
        .output()
        .unwrap();
    assert!(rm_ext.status.success(), "{rm_ext:?}");
    let rm_ext_json: Value = serde_json::from_slice(&rm_ext.stdout).unwrap();
    assert_eq!(rm_ext_json["freed_bytes"], 0);
    assert_eq!(rm_ext_json["new_default_profile"], "demo");
    assert_eq!(rm_ext_json["kept_files"].as_array().unwrap().len(), 1);
    assert!(external_byo.exists());

    let doc2 = sb.cmd(&["doctor", "--json"]).output().unwrap();
    assert!(doc2.status.success(), "{doc2:?}");
}

#[test]
fn models_prune_refuses_corrupt_config_without_deleting_weights() {
    let sb = Sandbox::new("corrupt");
    let precious = sb.models_dir().join("precious-27b.gguf");
    write_bytes(&precious, 4096);
    fs::write(&sb.cfg, "schema = 1\nnot valid toml === [\n").unwrap();

    let res = sb.cmd(&["models", "prune", "--yes"]).output().unwrap();
    assert!(!res.status.success());
    assert!(
        precious.exists(),
        "prune must never delete files when config.toml is invalid"
    );
}

#[test]
fn a_split_model_keeps_its_second_shard_until_the_model_is_removed() {
    let sb = Sandbox::new("shards");
    let core = sb
        .adapters_dir()
        .join("kern-qwen4-iq4xs-core/0.1.0/adapter.gguf");
    let engram = sb
        .adapters_dir()
        .join("kern-qwen4-iq4xs-engram/0.1.0/adapter.gguf");
    write_bytes(&core, 2048);
    write_bytes(&engram, 1024);
    for shard in [&core, &engram] {
        fs::write(shard.with_file_name("manifest.json"), "{}").unwrap();
    }
    let toml = format!(
        r#"schema = 1
default_profile = "kern-qwen4"

[models.kern-qwen4]
file = '{}'

[profiles.kern-qwen4]
provider = "llama.cpp"
engine = "llama-server"
model = "kern-qwen4"
context_tokens = 24576
extra_args = ["--ple", '{}', "-ot", "per_layer_token_embd=CPU"]
"#,
        core.display(),
        engram.display()
    );
    fs::write(&sb.cfg, toml).unwrap();

    // Only the profile's engine arguments name the second shard.
    let pruned = sb
        .cmd(&["models", "prune", "--yes", "--json"])
        .output()
        .unwrap();
    assert!(pruned.status.success(), "{pruned:?}");
    let pruned: Value = serde_json::from_slice(&pruned.stdout).unwrap();
    assert_eq!(pruned["freed_bytes"], 0);
    assert!(core.exists() && engram.exists());

    let removed = sb
        .cmd(&["models", "rm", "kern-qwen4", "--json"])
        .output()
        .unwrap();
    assert!(removed.status.success(), "{removed:?}");
    let removed: Value = serde_json::from_slice(&removed.stdout).unwrap();
    assert_eq!(removed["freed_bytes"], 2048 + 1024);
    assert!(!core.exists() && !engram.exists());
}
