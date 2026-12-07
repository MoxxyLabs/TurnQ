//! Live non-intrusive visual border overlay for macOS Computer Control.
//!
//! Renders a click-through, non-activating `NSWindow` frame around the target
//! application window so the user can always see when TurnQ is controlling the
//! computer and which window/action is active.
//!
//! Key properties:
//! - `setSharingType(NSWindowSharingNone)` excludes the overlay from `screencapture`
//!   so model screenshots remain 100% clean and unoccluded.
//! - `setIgnoresMouseEvents(true)` + `NSApplicationActivationPolicyAccessory`
//!   prevents stealing focus, blocking clicks, or appearing in the Dock.
//! - Auto-exits immediately if the parent TurnQ process exits (`getppid() != parentPid`).

use super::tree::Rect;

#[cfg(target_os = "macos")]
mod imp {
    use super::Rect;
    use serde_json::json;
    use std::fs;
    use std::path::PathBuf;
    use std::process::{Child, Command, Stdio};

    const OVERLAY_SCRIPT: &str = r#"
ObjC.import("AppKit");
ObjC.import("QuartzCore");
ObjC.import("unistd");

const env = $.NSProcessInfo.processInfo.environment;
const statePath = ObjC.unwrap(env.objectForKey("TURNQ_OVERLAY_STATE"));
const parentPid = parseInt(ObjC.unwrap(env.objectForKey("TURNQ_OVERLAY_PPID")), 10);

const app = $.NSApplication.sharedApplication;
app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);

const win = $.NSWindow.alloc.initWithContentRectStyleMaskBackingDefer(
  $.NSMakeRect(0, 0, 200, 120),
  $.NSWindowStyleMaskBorderless,
  $.NSBackingStoreBuffered,
  false
);
win.setOpaque(false);
win.setBackgroundColor($.NSColor.clearColor);
win.setHasShadow(false);
win.setIgnoresMouseEvents(true);
win.setLevel($.NSStatusWindowLevel);
win.setSharingType($.NSWindowSharingNone);
win.setCollectionBehavior((1 << 0) | (1 << 4) | (1 << 8));

const root = $.NSView.alloc.initWithFrame($.NSMakeRect(0, 0, 200, 120));
root.setWantsLayer(true);
root.layer.borderWidth = 4.0;
root.layer.cornerRadius = 12.0;
win.setContentView(root);

const pill = $.NSTextField.labelWithString("◆ TurnQ");
pill.setTextColor($.NSColor.whiteColor);
pill.setBackgroundColor($.NSColor.colorWithSRGBRedGreenBlueAlpha(0.05, 0.12, 0.22, 0.92));
pill.setDrawsBackground(true);
pill.setFont($.NSFont.boldSystemFontOfSize(12));
pill.setWantsLayer(true);
pill.layer.cornerRadius = 6.0;
pill.layer.masksToBounds = true;
root.addSubview(pill);

function primaryHeight() {
  const screens = $.NSScreen.screens;
  return screens.count > 0 ? screens.objectAtIndex(0).frame.size.height : 900;
}

const fm = $.NSFileManager.defaultManager;
let lastRaw = "";

while (true) {
  if ($.getppid() !== parentPid) break;
  if (!fm.fileExistsAtPath(statePath)) break;
  const rawNs = $.NSString.stringWithContentsOfFileEncodingError(statePath, $.NSUTF8StringEncoding, null);
  if (rawNs) {
    const raw = ObjC.unwrap(rawNs);
    if (raw !== lastRaw) {
      lastRaw = raw;
      try {
        const msg = JSON.parse(raw);
        if (msg.quit) break;
        if (!msg.visible) {
          win.orderOut(null);
        } else {
          const h = primaryHeight();
          const pad = 4;
          const x = msg.x - pad;
          const w = Math.max(40, msg.w + pad * 2);
          const bh = Math.max(40, msg.h + pad * 2);
          const y = h - (msg.y + msg.h) - pad;
          win.setFrameDisplay($.NSMakeRect(x, y, w, bh), true);
          root.setFrame($.NSMakeRect(0, 0, w, bh));
          root.layer.borderColor = msg.active
            ? $.NSColor.colorWithSRGBRedGreenBlueAlpha(0.98, 0.57, 0.24, 0.98).CGColor
            : $.NSColor.colorWithSRGBRedGreenBlueAlpha(0.22, 0.74, 0.97, 0.92).CGColor;
          pill.setStringValue("  " + (msg.label || "◆ TurnQ") + "  ");
          pill.sizeToFit();
          const pf = pill.frame;
          const pw = Math.min(w - 16, pf.size.width + 8);
          const ph = pf.size.height + 6;
          pill.setFrame($.NSMakeRect(10, bh - ph - 8, pw, ph));
          win.orderFrontRegardless();
        }
      } catch (e) {}
    }
  }
  $.NSRunLoop.currentRunLoop.runUntilDate($.NSDate.dateWithTimeIntervalSinceNow(0.05));
}
win.orderOut(null);
"#;

    #[derive(Default)]
    pub(crate) struct ControlOverlay {
        child: Option<Child>,
        state_path: Option<PathBuf>,
        visible: bool,
    }

    impl ControlOverlay {
        fn disabled() -> bool {
            cfg!(test) || std::env::var_os("TURNQ_NO_OVERLAY").is_some_and(|v| v == "1")
        }

        fn ensure_started(&mut self) -> Option<&PathBuf> {
            if Self::disabled() {
                return None;
            }
            if let Some(child) = self.child.as_mut() {
                if child.try_wait().ok().flatten().is_some() {
                    self.child = None;
                }
            }
            let path = self.state_path.get_or_insert_with(|| {
                let mut rand = [0u8; 4];
                let _ = getrandom::fill(&mut rand);
                std::env::temp_dir().join(format!(
                    "turnq-overlay-{}-{}.json",
                    std::process::id(),
                    crate::hex::encode(&rand)
                ))
            });
            let path = path.as_path();
            if !path.exists() {
                let _ = fs::write(path, r#"{"visible":false}"#);
            }
            if self.child.is_none() {
                if let Ok(child) = Command::new("/usr/bin/osascript")
                    .args(["-l", "JavaScript", "-e", OVERLAY_SCRIPT])
                    .env("TURNQ_OVERLAY_STATE", path)
                    .env("TURNQ_OVERLAY_PPID", std::process::id().to_string())
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    self.child = Some(child);
                } else {
                    return None;
                }
            }
            self.state_path.as_ref()
        }

        fn write_state(&self, payload: &serde_json::Value) {
            let Some(path) = &self.state_path else {
                return;
            };
            let tmp = path.with_extension("json.tmp");
            if fs::write(&tmp, payload.to_string()).is_ok() {
                let _ = fs::rename(&tmp, path);
            }
        }

        pub(crate) fn show(&mut self, bounds: Rect, label: &str, active: bool) {
            if bounds.width < 20.0 || bounds.height < 20.0 {
                return;
            }
            if self.ensure_started().is_none() {
                return;
            }
            self.visible = true;
            self.write_state(&json!({
                "visible": true,
                "x": bounds.x,
                "y": bounds.y,
                "w": bounds.width,
                "h": bounds.height,
                "label": label,
                "active": active,
            }));
        }

        pub(crate) fn hide(&mut self) {
            if !self.visible {
                return;
            }
            self.visible = false;
            self.write_state(&json!({"visible": false}));
        }
    }

    impl Drop for ControlOverlay {
        fn drop(&mut self) {
            if self.state_path.is_some() {
                self.write_state(&json!({"visible": false, "quit": true}));
            }
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            if let Some(path) = self.state_path.take() {
                let _ = fs::remove_file(&path);
                let _ = fs::remove_file(path.with_extension("json.tmp"));
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::Rect;

    #[derive(Default)]
    pub(crate) struct ControlOverlay;

    impl ControlOverlay {
        pub(crate) fn show(&mut self, _bounds: Rect, _label: &str, _active: bool) {}
        pub(crate) fn hide(&mut self) {}
    }
}

pub(crate) use imp::ControlOverlay;
