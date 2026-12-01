use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

const ORIGINAL: &str =
    "schema = 1\n# Keep this setup comment.\n[profiles.demo]\nprovider = 'demo'\nmodel = 'demo'\n";

struct ConfigFixture(PathBuf);

impl ConfigFixture {
    fn new(suffix: &str) -> Self {
        let mut random = [0; 8];
        getrandom::fill(&mut random).unwrap();
        let directory = std::env::temp_dir().join(format!(
            "turnq-statusline-{:016x}",
            u64::from_ne_bytes(random),
        ));
        fs::create_dir(&directory).unwrap();
        let fixture = Self(directory);
        fs::write(fixture.config(), format!("{ORIGINAL}{suffix}")).unwrap();
        fixture
    }

    fn config(&self) -> PathBuf {
        self.0.join("config.toml")
    }

    fn chat(&self, commands: &str) -> String {
        let mut child = Command::new(env!("CARGO_BIN_EXE_turnq"))
            .args(["--profile", "demo", "--config"])
            .arg(self.config())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(commands.as_bytes())
            .unwrap();
        let Output {
            status,
            stdout,
            stderr,
        } = child.wait_with_output().unwrap();
        assert!(status.success(), "{}", String::from_utf8_lossy(&stderr));
        assert!(stdout.is_empty());
        String::from_utf8(stderr).unwrap()
    }

    fn preferences(&self) -> toml::Value {
        toml::from_str::<toml::Value>(&fs::read_to_string(self.config()).unwrap()).unwrap()
            ["statusline"]
            .clone()
    }
}

impl Drop for ConfigFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn footer_mode_persists_without_losing_statusline_fields_or_toml_comments() {
    let fixture = ConfigFixture::new("");
    let fresh = fixture.chat("/statusline\n/exit\n");
    assert!(fresh.contains("Keybindings [Active]"), "{fresh}");
    assert!(fresh.contains("Model  [On"), "{fresh}");

    let updated = fixture.chat("/statusline model off\n/statusline duration on\n/exit\n");
    assert!(updated.contains("Statusline Model: off."), "{updated}");
    assert!(
        updated.contains("Statusline Duration: on. Footer: statusline."),
        "{updated}"
    );
    assert!(fixture.preferences()["enabled"].as_bool().unwrap());
    assert_eq!(fixture.preferences()["model"].as_bool(), Some(false));
    assert_eq!(fixture.preferences()["duration"].as_bool(), Some(true));
    assert!(fixture
        .chat("/statusline\n/exit\n")
        .contains("Statusline [Active]"));

    let off = fixture.chat("/statusline off\n/exit\n");
    assert!(off.contains("Footer: keybindings."), "{off}");
    let reopened = fixture.chat("/statusline\n/exit\n");
    assert!(reopened.contains("Keybindings [Active]"), "{reopened}");
    assert!(reopened.contains("Model  [Off"), "{reopened}");
    assert!(reopened.contains("Duration  [On"), "{reopened}");

    let on = fixture.chat("/statusline on\n/exit\n");
    assert!(on.contains("Footer: statusline."), "{on}");
    assert!(fixture
        .chat("/statusline\n/exit\n")
        .contains("Statusline [Active]"));
    let preferences = fixture.preferences();
    assert_eq!(preferences["enabled"].as_bool(), Some(true));
    assert_eq!(preferences["model"].as_bool(), Some(false));
    assert_eq!(preferences["duration"].as_bool(), Some(true));
    assert!(fs::read_to_string(fixture.config())
        .unwrap()
        .contains("# Keep this setup comment."));
}

#[test]
fn removing_the_last_field_restores_keybindings_and_respects_the_empty_selection() {
    let fixture = ConfigFixture::new("");
    let output = fixture.chat(
        "/statusline on\n/statusline model off\n/statusline adapter off\n/statusline on\n/exit\n",
    );
    assert!(
        output.contains("No statusline fields remain. Showing keybindings."),
        "{output}"
    );
    assert!(
        output.contains("Enable a statusline field first. Showing keybindings."),
        "{output}"
    );
    let settings = fixture.preferences();
    for field in [
        "enabled", "model", "provider", "adapter", "context", "duration",
    ] {
        assert_eq!(settings[field].as_bool(), Some(false), "{field}");
    }
    assert!(fixture
        .chat("/statusline\n/exit\n")
        .contains("Keybindings [Active]"));

    fixture.chat("/statusline context on\n/exit\n");
    assert_eq!(fixture.preferences()["enabled"].as_bool(), Some(true));
    assert_eq!(fixture.preferences()["context"].as_bool(), Some(true));
    assert_eq!(fixture.preferences()["model"].as_bool(), Some(false));
}

#[test]
fn persisting_an_explicit_mode_preserves_intent_from_older_configurations() {
    for (suffix, active) in [
        ("\n[statusline]\n", "Keybindings [Active]"),
        (
            "\n[statusline]\nmodel = false\nduration = true\n",
            "Statusline [Active]",
        ),
        (
            "\n[statusline]\nenabled = false\nduration = true\n",
            "Keybindings [Active]",
        ),
        (
            "\n[statusline]\nenabled = true\nmodel = false\nadapter = false\n",
            "Keybindings [Active]",
        ),
    ] {
        let fixture = ConfigFixture::new(suffix);
        let reopened = fixture.chat("/statusline\n/exit\n");
        assert!(reopened.contains(active), "{suffix:?}: {reopened}");
        assert_eq!(
            fs::read_to_string(fixture.config()).unwrap(),
            format!("{ORIGINAL}{suffix}")
        );
    }
}

#[test]
fn edits_custom_segments_preserving_order_and_rejects_bad_variables() {
    let fixture = ConfigFixture::new("");
    let output = fixture.chat("/statusline set On {branch}\n/statusline add PR #{pr}\n/statusline add Build {rail.Build status}\n/statusline add Bad {env.HOME}\n/exit\n");
    assert!(output.contains("Unknown statusline variable"), "{output}");
    let prefs = fixture.preferences();
    let templates = prefs["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        templates,
        ["On {branch}", "PR #{pr}", "Build {rail.Build status}"]
    );
    assert_eq!(prefs["model"].as_bool(), Some(false));
    let menu = fixture.chat("/statusline\n/statusline remove On {branch}\n/exit\n");
    assert!(menu.contains("PR #{pr}"), "{menu}");
    assert_eq!(
        fixture.preferences()["segments"].as_array().unwrap().len(),
        2
    );
}
