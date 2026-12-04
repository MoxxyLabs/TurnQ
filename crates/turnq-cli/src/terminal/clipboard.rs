//! Puts text selected in the chat on the clipboard.

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use std::env;
use std::io::{self, Write};
use std::process::{Command, Stdio};

/// Asks the terminal to take the text, which also works over SSH, and hands it to
/// the system's own clipboard tool for terminals that ignore the request.
pub(super) fn copy(text: &str) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    stdout.write_all(&terminal_request(text))?;
    stdout.flush()?;
    let remote = env::var_os("SSH_CONNECTION").is_some() || env::var_os("SSH_TTY").is_some();
    if !remote {
        for (program, arguments) in tools() {
            if pipe(program, arguments, text).is_ok() {
                break;
            }
        }
    }
    Ok(())
}

/// The OSC 52 sequence that sets the terminal's clipboard.
fn terminal_request(text: &str) -> Vec<u8> {
    format!("\x1b]52;c;{}\x07", STANDARD.encode(text)).into_bytes()
}

fn tools() -> Vec<(&'static str, &'static [&'static str])> {
    if cfg!(target_os = "macos") {
        vec![("/usr/bin/pbcopy", &[])]
    } else if cfg!(windows) {
        Vec::new()
    } else if env::var_os("WAYLAND_DISPLAY").is_some() {
        vec![("wl-copy", &[])]
    } else {
        vec![
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
        ]
    }
}

fn pipe(program: &str, arguments: &[&str], text: &str) -> io::Result<()> {
    let mut child = Command::new(program)
        .args(arguments)
        // pbcopy reads its input in the encoding of the locale and garbles
        // UTF-8 under any other one.
        .env("LC_ALL", "en_US.UTF-8")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let written = child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(text.as_bytes());
    let status = child.wait()?;
    written?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other("The clipboard tool failed."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_terminal_request_carries_the_text_as_base64() {
        assert_eq!(
            terminal_request("zażółć\nline"),
            b"\x1b]52;c;emHFvMOzxYLEhwpsaW5l\x07"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_clipboard_tool_gets_the_text_and_its_failure_is_reported() {
        assert!(pipe("cat", &[], "zażółć").is_ok());
        assert!(pipe("false", &[], "text").is_err());
        assert!(pipe("turnq-no-such-clipboard-tool", &[], "text").is_err());
    }
}
