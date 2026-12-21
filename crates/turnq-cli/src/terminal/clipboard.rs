//! Reads and writes text and images on the system clipboard.

#[cfg(unix)]
use crate::images;
use crate::images::ImageAttachment;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use std::env;
use std::io::{self, Write};
#[cfg(target_os = "macos")]
use std::path::Path;
use std::process::{Command, Stdio};

/// Asks the terminal to take the text, which also works over SSH, and hands it to
/// the system's own clipboard tool for terminals that ignore the request.
pub(super) fn copy(text: &str) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    stdout.write_all(&terminal_request(text))?;
    stdout.flush()?;
    if !is_remote() {
        for (program, arguments) in copy_tools() {
            if pipe(program, arguments, text).is_ok() {
                break;
            }
        }
    }
    Ok(())
}

/// Read plain text from the system clipboard, when available locally.
pub(super) fn read_text() -> Option<String> {
    if is_remote() {
        return None;
    }
    for (program, arguments) in paste_text_tools() {
        let Ok(output) = Command::new(program)
            .args(arguments)
            .env("LC_ALL", "en_US.UTF-8")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
        else {
            continue;
        };
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout).into_owned();
            // PowerShell ends what it prints with a line break of its own.
            let text = if cfg!(windows) {
                text.strip_suffix("\r\n").unwrap_or(&text).to_owned()
            } else {
                text
            };
            if !text.is_empty() {
                return Some(text);
            }
        }
    }
    None
}

/// Read one or more images from the system clipboard (raw image data or copied image files).
/// Returns `Ok(Vec::new())` when the clipboard does not hold an image.
pub(super) fn read_images() -> Result<Vec<ImageAttachment>, String> {
    if is_remote() {
        return Ok(Vec::new());
    }
    #[cfg(target_os = "macos")]
    {
        read_images_macos()
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        read_images_linux()
    }
    #[cfg(windows)]
    {
        read_images_windows()
    }
    #[cfg(not(any(unix, windows)))]
    {
        Ok(Vec::new())
    }
}

fn is_remote() -> bool {
    env::var_os("SSH_CONNECTION").is_some() || env::var_os("SSH_TTY").is_some()
}

/// The OSC 52 sequence that sets the terminal's clipboard.
fn terminal_request(text: &str) -> Vec<u8> {
    format!("\x1b]52;c;{}\x07", STANDARD.encode(text)).into_bytes()
}

fn copy_tools() -> Vec<(&'static str, &'static [&'static str])> {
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

fn paste_text_tools() -> Vec<(&'static str, &'static [&'static str])> {
    if cfg!(target_os = "macos") {
        vec![("/usr/bin/pbpaste", &[])]
    } else if cfg!(windows) {
        // Without the encoding, PowerShell 5.1 prints in the console code page
        // and anything outside it arrives as question marks.
        vec![(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-Clipboard -Raw",
            ],
        )]
    } else if env::var_os("WAYLAND_DISPLAY").is_some() {
        vec![("wl-paste", &["--no-newline"])]
    } else {
        vec![
            ("xclip", &["-selection", "clipboard", "-o"]),
            ("xsel", &["--clipboard", "--output"]),
        ]
    }
}

#[cfg(target_os = "macos")]
fn read_images_macos() -> Result<Vec<ImageAttachment>, String> {
    const SCRIPT: &str = r#"
ObjC.import("AppKit");
ObjC.import("Foundation");
function read() {
  const pb = $.NSPasteboard.generalPasteboard;
  const items = pb.pasteboardItems;
  if (items && !items.isNil()) {
    const urls = [];
    const count = items.count;
    for (let i = 0; i < count; i++) {
      const u = items.objectAtIndex(i).stringForType($("public.file-url"));
      if (u && !u.isNil()) {
        const nsurl = $.NSURL.URLWithString(u);
        if (nsurl && !nsurl.isNil()) {
          const p = nsurl.path;
          if (p && !p.isNil()) urls.push(ObjC.unwrap(p));
        }
      }
    }
    if (urls.length > 0) {
      return JSON.stringify({ kind: "files", paths: urls });
    }
  }
  const files = pb.propertyListForType($("NSFilenamesPboardType"));
  if (files && !files.isNil()) {
    const arr = ObjC.unwrap(files);
    if (Array.isArray(arr) && arr.length > 0) {
      return JSON.stringify({ kind: "files", paths: arr.map(p => ObjC.unwrap(p)) });
    }
  }
  const direct = [
    ["public.png", "image/png"],
    ["public.jpeg", "image/jpeg"],
    ["org.webmproject.webp", "image/webp"],
    ["com.compuserve.gif", "image/gif"]
  ];
  for (let i = 0; i < direct.length; i++) {
    const data = pb.dataForType($(direct[i][0]));
    if (data && !data.isNil() && Number(data.length) > 0) {
      return JSON.stringify({
        kind: "data",
        mime: direct[i][1],
        b64: ObjC.unwrap(data.base64EncodedStringWithOptions(0))
      });
    }
  }
  const tiff = pb.dataForType($("public.tiff"));
  if (tiff && !tiff.isNil() && Number(tiff.length) > 0) {
    const rep = $.NSBitmapImageRep.imageRepWithData(tiff);
    if (rep && !rep.isNil()) {
      const png = rep.representationUsingTypeProperties($.NSBitmapImageFileTypePNG, $({}));
      if (png && !png.isNil() && Number(png.length) > 0) {
        return JSON.stringify({
          kind: "data",
          mime: "image/png",
          b64: ObjC.unwrap(png.base64EncodedStringWithOptions(0))
        });
      }
    }
  }
  return JSON.stringify({ kind: "none" });
}
read();
"#;
    let output = Command::new("/usr/bin/osascript")
        .args(["-l", "JavaScript", "-e", SCRIPT])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("Cannot read macOS clipboard: {e}."))?;
    if !output.status.success() {
        return Ok(Vec::new());
    }
    let payload: serde_json::Value =
        serde_json::from_slice(&output.stdout).unwrap_or(serde_json::Value::Null);
    match payload.get("kind").and_then(serde_json::Value::as_str) {
        Some("files") => {
            let paths = payload
                .get("paths")
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(serde_json::Value::as_str)
                .map(Path::new)
                .filter(|path| images::is_image_extension(path) && path.is_file())
                .collect::<Vec<_>>();
            if paths.is_empty() {
                return Ok(Vec::new());
            }
            let mut loaded = Vec::with_capacity(paths.len());
            for path in paths {
                loaded.push(images::load_file(path)?);
            }
            Ok(loaded)
        }
        Some("data") => {
            let mime = payload
                .get("mime")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("image/png");
            let b64 = payload
                .get("b64")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            if b64.is_empty() {
                return Ok(Vec::new());
            }
            let bytes = STANDARD
                .decode(b64)
                .map_err(|_| "Clipboard image data could not be decoded.".to_owned())?;
            let detected = images::sniff_mime(&bytes).unwrap_or(mime);
            Ok(vec![ImageAttachment::new(detected, bytes)?])
        }
        _ => Ok(Vec::new()),
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn read_images_linux() -> Result<Vec<ImageAttachment>, String> {
    const MIMES: &[&str] = &["image/png", "image/jpeg", "image/webp", "image/gif"];
    let wayland = env::var_os("WAYLAND_DISPLAY").is_some();
    let targets = if wayland {
        Command::new("wl-paste")
            .arg("--list-types")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
    } else {
        Command::new("xclip")
            .args(["-selection", "clipboard", "-t", "TARGETS", "-o"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
    };
    let Some(targets) = targets.filter(|o| o.status.success()) else {
        return Ok(Vec::new());
    };
    let listed = String::from_utf8_lossy(&targets.stdout);
    let Some(&mime) = MIMES
        .iter()
        .find(|&&m| listed.lines().any(|line| line.trim() == m))
    else {
        return Ok(Vec::new());
    };
    let data = if wayland {
        Command::new("wl-paste")
            .args(["--type", mime])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
    } else {
        Command::new("xclip")
            .args(["-selection", "clipboard", "-t", mime, "-o"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
    }
    .map_err(|e| format!("Cannot read clipboard image: {e}."))?;
    if !data.status.success() || data.stdout.is_empty() {
        return Ok(Vec::new());
    }
    let detected = images::sniff_mime(&data.stdout).unwrap_or(mime);
    Ok(vec![ImageAttachment::new(detected, data.stdout)?])
}

#[cfg(windows)]
fn read_images_windows() -> Result<Vec<ImageAttachment>, String> {
    const SCRIPT: &str = r#"
Add-Type -AssemblyName System.Windows.Forms
$img = [System.Windows.Forms.Clipboard]::GetImage()
if ($null -ne $img) {
  $ms = New-Object System.IO.MemoryStream
  $img.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
  [Convert]::ToBase64String($ms.ToArray())
}
"#;
    let output = Command::new("powershell")
        .args(["-NoProfile", "-Command", SCRIPT])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("Cannot read Windows clipboard: {e}."))?;
    if !output.status.success() {
        return Ok(Vec::new());
    }
    let b64 = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if b64.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = STANDARD
        .decode(&b64)
        .map_err(|_| "Clipboard image data could not be decoded.".to_owned())?;
    Ok(vec![ImageAttachment::new("image/png", bytes)?])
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
