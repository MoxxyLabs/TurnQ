use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn turnq_bin() -> &'static str {
    env!("CARGO_BIN_EXE_turnq")
}

fn plugin_source_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("plugins")
        .join("kern-foundry")
}

#[test]
fn foundry_end_to_end_init_install_train_gate_promote_and_sglang_backend() {
    let tmp = std::env::temp_dir().join(format!(
        "turnq-foundry-e2e-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let plugin_home = tmp.join("installed-plugin");
    let run_dir = tmp.join("run-01");
    let out_dir = run_dir.join("out");
    let cfg_path = tmp.join("turnq.toml");

    // 1. Register SGLang-MLX inference backend cleanly into turnq.toml
    let reg = Command::new(turnq_bin())
        .args([
            "foundry",
            "register-backend",
            "--backend",
            "sglang-mlx",
            "--config",
            cfg_path.to_str().unwrap(),
            "--profile",
            "kern-sglang-mlx",
        ])
        .output()
        .unwrap();
    assert!(
        reg.status.success(),
        "register-backend failed: {}",
        String::from_utf8_lossy(&reg.stderr)
    );
    let reg_json: Value = serde_json::from_slice(&reg.stdout).unwrap();
    assert_eq!(reg_json["endpoint"], "http://127.0.0.1:30000/v1");
    assert_eq!(reg_json["provider"], "local-openai-compatible");

    // 2. Install isolated kern-foundry plugin from repo dir into isolated home
    let inst = Command::new(turnq_bin())
        .args([
            "foundry",
            "install",
            "--from-dir",
            plugin_source_dir().to_str().unwrap(),
            "--dir",
            plugin_home.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        inst.status.success(),
        "foundry install failed: {}",
        String::from_utf8_lossy(&inst.stderr)
    );
    assert!(plugin_home.join("pyproject.toml").is_file());

    // 3. Scaffold foundry.yaml
    let init = Command::new(turnq_bin())
        .args([
            "foundry",
            "init",
            "--dir",
            run_dir.to_str().unwrap(),
            "--backend",
            "mock",
            "--model",
            "Qwen/Qwen3.8-27B",
            "--rank",
            "32",
        ])
        .output()
        .unwrap();
    assert!(init.status.success());
    let recipe_path = run_dir.join("foundry.yaml");
    assert!(recipe_path.is_file());

    // 4. Write verified traces.jsonl and invoke Rust -> isolated Python plugin train
    let traces_path = run_dir.join("traces.jsonl");
    fs::write(
        &traces_path,
        concat!(
            r#"{"id":"t1","messages":[{"role":"user","content":"Fix cache"},{"role":"assistant","content":"```diff\n+fix\n```"}]}"#,
            "\n",
            r#"{"id":"t2","messages":[{"role":"user","content":"Fix router"},{"role":"assistant","content":"```diff\n+fix2\n```"}]}"#,
            "\n"
        ),
    )
    .unwrap();

    let train = Command::new(turnq_bin())
        .env("TURNQ_FOUNDRY_HOME", &plugin_home)
        .args([
            "foundry",
            "train",
            "--recipe",
            recipe_path.to_str().unwrap(),
            "--traces",
            traces_path.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--backend",
            "mock",
        ])
        .output()
        .unwrap();
    assert!(
        train.status.success(),
        "foundry train failed: {}",
        String::from_utf8_lossy(&train.stderr)
    );
    let train_json: Value = serde_json::from_slice(&train.stdout).unwrap();
    assert_eq!(train_json["rust_sha256_verified"], true);
    assert!(out_dir.join("adapter_manifest.json").is_file());

    // 5. Promotion gate: MUST REJECT when eval report shows regression vs baseline
    let base_eval = tmp.join("base_eval.json");
    let bad_eval = tmp.join("bad_eval.json");
    let good_eval = tmp.join("good_eval.json");
    fs::write(
        &base_eval,
        r#"{"schema_version":1,"timestamp_unix":1,"suite":"s.jsonl","profile":"p","model":"m","k":1,"total":2,"passed":1,"pass_rate_pct":50.0,"wilson_ci_95":{"lower_pct":9.5,"upper_pct":90.5},"tasks":[{"id":"t1","passed":true,"survivors":1,"unique_survivors":1,"winner_id":1,"elapsed_ms":10},{"id":"t2","passed":false,"survivors":0,"unique_survivors":0,"winner_id":null,"elapsed_ms":10}]}"#,
    )
    .unwrap();
    fs::write(
        &bad_eval,
        r#"{"schema_version":1,"timestamp_unix":2,"suite":"s.jsonl","profile":"p","model":"m","k":1,"total":2,"passed":1,"pass_rate_pct":50.0,"wilson_ci_95":{"lower_pct":9.5,"upper_pct":90.5},"tasks":[{"id":"t1","passed":false,"survivors":0,"unique_survivors":0,"winner_id":null,"elapsed_ms":10},{"id":"t2","passed":true,"survivors":1,"unique_survivors":1,"winner_id":1,"elapsed_ms":10}]}"#,
    )
    .unwrap();
    fs::write(
        &good_eval,
        r#"{"schema_version":1,"timestamp_unix":3,"suite":"s.jsonl","profile":"p","model":"m","k":1,"total":2,"passed":2,"pass_rate_pct":100.0,"wilson_ci_95":{"lower_pct":34.2,"upper_pct":100.0},"tasks":[{"id":"t1","passed":true,"survivors":1,"unique_survivors":1,"winner_id":1,"elapsed_ms":10},{"id":"t2","passed":true,"survivors":1,"unique_survivors":1,"winner_id":1,"elapsed_ms":10}]}"#,
    )
    .unwrap();

    let reject = Command::new(turnq_bin())
        .args([
            "foundry",
            "promote",
            "--run-dir",
            out_dir.to_str().unwrap(),
            "--eval-report",
            bad_eval.to_str().unwrap(),
            "--baseline",
            base_eval.to_str().unwrap(),
            "--no-regressions",
            "--config",
            cfg_path.to_str().unwrap(),
            "--profile",
            "kern-sglang-mlx",
            "--adapter-name",
            "mod-client-a",
        ])
        .output()
        .unwrap();
    assert!(
        !reject.status.success(),
        "promote must fail when a baseline task regresses"
    );

    // 6. Promotion gate: MUST PASS and register adapter + routing rule in turnq.toml
    let promote = Command::new(turnq_bin())
        .args([
            "foundry",
            "promote",
            "--run-dir",
            out_dir.to_str().unwrap(),
            "--eval-report",
            good_eval.to_str().unwrap(),
            "--baseline",
            base_eval.to_str().unwrap(),
            "--min-net",
            "1",
            "--no-regressions",
            "--config",
            cfg_path.to_str().unwrap(),
            "--profile",
            "kern-sglang-mlx",
            "--adapter-name",
            "mod-client-a",
            "--workspace-file",
            "next.config.*",
        ])
        .output()
        .unwrap();
    assert!(
        promote.status.success(),
        "foundry promote failed: {}",
        String::from_utf8_lossy(&promote.stderr)
    );
    let prom_json: Value = serde_json::from_slice(&promote.stdout).unwrap();
    assert_eq!(prom_json["promoted"], true);
    assert_eq!(prom_json["paired_vs_baseline"]["net_delta"], 1);
    let toml_text = fs::read_to_string(&cfg_path).unwrap();
    assert!(toml_text.contains("[adapters.mod-client-a]"));
    assert!(toml_text.contains("next.config.*"));

    // 7. Foundry status reports the installed plugin and completed run
    let status = Command::new(turnq_bin())
        .env("TURNQ_FOUNDRY_HOME", &plugin_home)
        .args(["foundry", "status", "--dir", run_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(status.status.success());
    let st_json: Value = serde_json::from_slice(&status.stdout).unwrap();
    assert!(st_json["installed_plugin_dir"].as_str().is_some());
    assert_eq!(st_json["uv_manages_python"], true);
    assert_eq!(st_json["managed_python_version"], "3.12");

    let _ = fs::remove_dir_all(&tmp);
}
