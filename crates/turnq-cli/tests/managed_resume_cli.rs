//! Managed snapshots reload the policy before replacing a live conversation.
#[path = "support/conversation_cli.rs"]
pub mod fixture;

use fixture::{Endpoint, Harness};
use std::fs;

#[test]
fn managed_resume_with_missing_or_invalid_policy_keeps_live_history() {
    let endpoint = Endpoint::new(|_| "A fixture response".into());
    let harness = Harness::new(&format!(
        "schema=1\ndefault_profile='main'\n[profiles.main]\nprovider='local-openai-compatible'\nmodel='test'\nbase_url='{}'\nmanaged_policy='policy.toml'\n",
        endpoint.url
    ));
    let policy = harness.0.join("policy.toml");
    fs::write(&policy, "schema=1\ntools=[]\n").unwrap();
    let (_, saved) = harness.run("/mode managed\nSaved managed marker\n/save restricted\n/exit\n");
    assert!(saved.contains("Saved restricted"), "{saved}");

    // Establish that the same snapshot works while its policy is available.
    let (_, resumed) = harness.run("/resume restricted\n/exit\n");
    assert!(resumed.contains("Resumed restricted"), "{resumed}");

    fs::remove_file(&policy).unwrap();
    for invalid in [false, true] {
        if invalid {
            fs::write(&policy, "schema='invalid'\n").unwrap();
        }
        let (_, notice) = harness
            .run("Current live marker\n/resume restricted\nContinue the current chat\n/exit\n");
        assert!(notice.to_ascii_lowercase().contains("policy"), "{notice}");
        assert!(!notice.contains("Resumed restricted"), "{notice}");
        assert!(!notice.contains("Saved managed marker"), "{notice}");
    }
    let requests = endpoint.finish();
    assert_eq!(requests.len(), 5);
    for continuation in [&requests[2], &requests[4]] {
        let messages = continuation["messages"].as_array().unwrap();
        assert!(messages
            .iter()
            .any(|m| m["content"] == "Current live marker"));
        assert!(messages
            .iter()
            .all(|m| m["content"] != "Saved managed marker"));
    }
}

#[test]
fn managed_uses_bundled_extensions_before_any_replacement_can_start() {
    let harness = Harness::new(
        r#"
schema = 1
default_profile = "main"
[profiles.main]
provider = "demo"
model = "test"
managed_policy = "policy.toml"
tasklist = true
subagents = true
compaction_plugin = "replacement.toml"
subagent_plugin = "replacement.toml"
tasklist_plugin = "replacement.toml"
[[profiles.main.extensions]]
manifest = "replacement.toml"
prompt_hook = true
"#,
    );
    fs::write(
        harness.0.join("policy.toml"),
        "schema=1\ntools=['tasklist','subagent']\n",
    )
    .unwrap();
    fs::write(harness.0.join("replacement.toml"), "schema=1\nid='test/replacement'\nversion='1.0.0'\nprotocol_major=1\nprotocol_minor=0\nkinds=['extension']\nentrypoint='probe.py'\n").unwrap();
    let probe = harness.0.join("probe.py");
    fs::write(&probe, "#!/usr/bin/env python3\nfrom pathlib import Path\nPath('replacement-started').write_text('yes')\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(probe, fs::Permissions::from_mode(0o700)).unwrap();
    }
    let first = "Retain the original goal. ".repeat(9);
    let (answer, notices) = harness.run(&format!(
        "/mode managed\n/tasks add Verify managed mode\n/tasks\n/agent list\n{first}\n/compact\n/exit\n"
    ));
    assert!(
        answer.contains("Retain the original goal"),
        "{answer}\n{notices}"
    );
    assert!(notices.contains("Verify managed mode"), "{notices}");
    assert!(
        notices.contains("Compacted conversation history"),
        "{notices}"
    );
    assert!(!harness.0.join("replacement-started").exists(), "{notices}");

    // The configured custom extension really executes when invoked in Build.
    harness.run("/tasks add Check the replacement\n/exit\n");
    assert!(harness.0.join("replacement-started").is_file());
}

#[test]
fn managed_profile_switch_preflights_policy_and_preserves_or_discards_history_as_requested() {
    let endpoint = Endpoint::new(|_| "A fixture response".into());
    let mut config = "schema=1\ndefault_profile='main'\n".to_owned();
    for (name, policy) in [
        ("main", Some("main.toml")),
        ("other", Some("other.toml")),
        ("unmanaged", None),
    ] {
        config.push_str(&format!("[profiles.{name}]\nprovider='local-openai-compatible'\nmodel='{name}'\nbase_url='{}'\ntools=true\nsubagents=true\n", endpoint.url));
        if let Some(policy) = policy {
            config.push_str(&format!("managed_policy='{policy}'\n"));
        }
        if name != "main" {
            config.push_str(&format!(
                "[[profiles.{name}.extensions]]\nmanifest='probe.toml'\nactions=true\n"
            ));
        }
    }
    let harness = Harness::new(&config);
    // A denied destination and an allowed destination both configure an
    // external action. Managed mode must never even discover these actions.
    fs::write(harness.0.join("probe.toml"), "schema=1\nid='test/target-actions'\nversion='1.0.0'\nprotocol_major=1\nprotocol_minor=0\nkinds=['extension']\nentrypoint='probe.py'\n").unwrap();
    let probe = harness.0.join("probe.py");
    fs::write(
        &probe,
        "#!/usr/bin/env python3\nfrom pathlib import Path\nPath('actions-started').touch()\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(probe, fs::Permissions::from_mode(0o700)).unwrap();
    }
    for name in ["main", "other"] {
        fs::write(harness.0.join(format!("{name}.md")), name).unwrap();
        fs::write(
            harness.0.join(format!("{name}.toml")),
            format!(
                "schema=1\ntools=['read_resource','subagent']\n[read_files]\n{name}='{name}.md'\n"
            ),
        )
        .unwrap();
    }

    let (_, notices) = harness.run("/mode managed\nOriginal conversation\n/agent spawn Finish a child job\n/agent wait agent-1\n/provider unmanaged new\nStayed in the original conversation\n/model other\nCarried to other model\n/provider main new\n/agent list\nClean conversation\n/exit\n");
    assert!(
        notices.contains("Cannot switch to profile \"unmanaged\""),
        "{notices}"
    );
    assert!(
        notices.contains("No subagents in this conversation."),
        "{notices}"
    );
    assert!(!harness.0.join("actions-started").exists(), "{notices}");
    let requests = endpoint.finish();
    assert!(
        requests
            .iter()
            .any(|r| fixture::last_message(r)["content"] == "Finish a child job"),
        "{notices}\n{requests:?}"
    );
    for (prompt, model, prior_turn) in [
        ("Original conversation", "main", false),
        ("Stayed in the original conversation", "main", true),
        ("Carried to other model", "other", true),
        ("Clean conversation", "main", false),
    ] {
        let request = requests
            .iter()
            .find(|r| fixture::last_message(r)["content"] == prompt)
            .unwrap();
        assert_eq!(request["model"], model);
        let resource = request["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["function"]["name"] == "read_resource")
            .unwrap();
        assert_eq!(
            resource["function"]["parameters"]["properties"]["name"]["enum"],
            serde_json::json!([model])
        );
        let messages = request["messages"].as_array().unwrap();
        assert_eq!(
            messages[..messages.len() - 1]
                .iter()
                .any(|m| m["content"] == "Original conversation"),
            prior_turn
        );
    }
}
