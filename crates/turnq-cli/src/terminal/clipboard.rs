//! Image-only clipboard reads happen on an explicit paste in the full-screen composer.
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024;
type Image = (&'static str, Vec<u8>);

fn read_bounded(input: impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    input.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Clipboard data is too large (image limit: 5 MiB).",
        ));
    }
    Ok(bytes)
}

fn image(bytes: Vec<u8>) -> Result<Image, String> {
    let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "image/jpeg"
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        "image/gif"
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        "image/webp"
    } else {
        return Err("Paste a PNG, JPEG, GIF, or WebP image.".into());
    };
    Ok((mime, bytes))
}

// Some terminals turn a native image paste into the path of a temporary file.
// Only a single, absolute path delivered in a bracketed paste is eligible.
pub(super) fn pasted_image_file(text: &str) -> Option<Result<Image, String>> {
    let text = text.trim();
    let text = text
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| text.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(text);
    let unescaped = if cfg!(unix) {
        text.replace("\\ ", " ")
    } else {
        text.to_owned()
    };
    let path = Path::new(&unescaped);
    if !path.is_absolute() || text.contains(['\n', '\r']) {
        return None;
    }
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    if !matches!(extension.as_str(), "png" | "jpg" | "jpeg" | "gif" | "webp") || !path.is_file() {
        return None;
    }
    Some(
        File::open(path)
            .and_then(|file| read_bounded(file, MAX_IMAGE_BYTES))
            .map_err(|error| error.to_string())
            .and_then(image),
    )
}

fn command(program: &str, args: &[&str], limit: usize) -> io::Result<Vec<u8>> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
    let stdout = child.stdout.take().expect("piped stdout");
    thread::scope(|scope| {
        let reader = scope.spawn(|| read_bounded(stdout, limit));
        let deadline = Instant::now() + Duration::from_secs(3);
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
                other => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(other.err().unwrap_or_else(|| {
                        io::Error::new(io::ErrorKind::TimedOut, "Clipboard read timed out.")
                    }));
                }
            }
        };
        let bytes = reader
            .join()
            .map_err(|_| io::Error::other("Clipboard reader stopped."))??;
        if !status.success() {
            return Err(io::Error::other("The clipboard has no readable image."));
        }
        Ok(bytes)
    })
}

pub(super) fn read_image() -> Result<Image, String> {
    clipboard_bytes()
        .map_err(|e| format!("Image paste: {e}"))
        .and_then(image)
}

#[cfg(target_os = "macos")]
fn clipboard_bytes() -> io::Result<Vec<u8>> {
    // JXA uses AppKit's pasteboard directly, including TIFF screenshots.
    const SCRIPT: &str = r#"
        ObjC.import('AppKit')
        const pb = $.NSPasteboard.generalPasteboard
        let data = pb.dataForType('public.png')
        if (data.isNil()) data = pb.dataForType('public.jpeg')
        if (data.isNil()) {
            const tiff = pb.dataForType('public.tiff')
            if (tiff.isNil()) throw Error('No image')
            data = $.NSBitmapImageRep.imageRepWithData(tiff).representationUsingTypeProperties($.NSBitmapImageFileTypePNG, $({}))
        }
        if (data.isNil()) throw Error('No image')
        $.NSFileHandle.fileHandleWithStandardOutput.writeData(data)
    "#;
    command(
        "/usr/bin/osascript",
        &["-l", "JavaScript", "-e", SCRIPT],
        MAX_IMAGE_BYTES,
    )
}

#[cfg(windows)]
fn clipboard_bytes() -> io::Result<Vec<u8>> {
    const SCRIPT: &str = r#"
        $ErrorActionPreference = 'Stop'
        Add-Type -AssemblyName System.Windows.Forms
        $img = [Windows.Forms.Clipboard]::GetImage()
        if ($null -eq $img) { exit 1 }
        $buf = New-Object IO.MemoryStream
        $img.Save($buf, [Drawing.Imaging.ImageFormat]::Png)
        $buf.Position = 0
        $buf.CopyTo([Console]::OpenStandardOutput())
    "#;
    command(
        "powershell.exe",
        &["-NoProfile", "-NonInteractive", "-STA", "-Command", SCRIPT],
        MAX_IMAGE_BYTES,
    )
}

#[cfg(all(unix, not(target_os = "macos")))]
fn clipboard_bytes() -> io::Result<Vec<u8>> {
    let (program, list, mut get) = if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        (
            "wl-paste",
            vec!["--list-types"],
            vec!["--no-newline", "--type"],
        )
    } else {
        (
            "xclip",
            vec!["-selection", "clipboard", "-o", "-t", "TARGETS"],
            vec!["-selection", "clipboard", "-o", "-t"],
        )
    };
    let types = command(program, &list, 64 * 1024).map_err(|error| {
        if error.kind() == io::ErrorKind::NotFound {
            io::Error::other(format!("Install {program} to read images from this clipboard, or paste an absolute image path."))
        } else { error }
    })?;
    let types = String::from_utf8_lossy(&types);
    let mime = ["image/png", "image/jpeg", "image/webp", "image/gif"]
        .into_iter()
        .find(|mime| types.split_whitespace().any(|entry| entry == *mime))
        .ok_or_else(|| io::Error::other("The clipboard contains no supported image."))?;
    get.push(mime);
    command(program, &get, MAX_IMAGE_BYTES)
}
