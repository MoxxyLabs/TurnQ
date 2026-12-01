use std::process::{Command, Output};

fn turnq(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_turnq"))
        .args(args)
        .output()
        .expect("start the turnq binary")
}

#[test]
fn version_matches_the_package() {
    let result = turnq(&["--version"]);
    assert!(result.status.success());
    assert_eq!(
        String::from_utf8_lossy(&result.stdout).trim(),
        format!("turnq {}", env!("CARGO_PKG_VERSION"))
    );
    assert!(result.stderr.is_empty());
}

#[test]
fn startup_help_and_unsupported_commands_are_explicit() {
    let start = turnq(&[]);
    assert!(start.status.success());
    assert!(String::from_utf8_lossy(&start.stdout).contains("starter"));

    let help = turnq(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("Usage: turnq"));

    for args in [&["run", "hello"][..], &["--unknown"], &["--help", "extra"]] {
        let result = turnq(args);
        assert_eq!(result.status.code(), Some(2));
        assert!(result.stdout.is_empty());
        assert!(!result.stderr.is_empty());
    }
}
