//! Shared cross-platform backend types and OS dispatch for native computer control.

use super::keys::KeyCombo;
use super::tree::{AppTree, IndexRegistry, Rect};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AppRecord {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) path: Option<String>,
    pub(crate) running: bool,
}

#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
impl AppRecord {
    pub(crate) fn bundle_name(&self) -> Option<&str> {
        let path = self.path.as_deref()?;
        let file = std::path::Path::new(path).file_name()?.to_str()?;
        Some(file.strip_suffix(".app").unwrap_or(file))
    }
}

#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Resolution {
    Resolved(AppRecord),
    Ambiguous(Vec<AppRecord>),
    NotFound,
}

#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
pub(crate) fn page_apps(
    apps: &[AppRecord],
    query: Option<&str>,
    limit: usize,
) -> (Vec<AppRecord>, bool) {
    let needle = query.unwrap_or("").trim().to_ascii_lowercase();
    let matching: Vec<AppRecord> = if needle.is_empty() {
        apps.to_vec()
    } else {
        apps.iter()
            .filter(|app| {
                let hay = format!(
                    "{} {} {}",
                    app.name,
                    app.id,
                    app.bundle_name().unwrap_or("")
                )
                .to_ascii_lowercase();
                hay.contains(&needle)
            })
            .cloned()
            .collect()
    };
    let truncated = matching.len() > limit;
    (matching.into_iter().take(limit).collect(), truncated)
}

#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
pub(crate) fn resolve_in_catalog(request: &str, apps: &[AppRecord]) -> Resolution {
    let wanted = request.trim().to_ascii_lowercase();
    if let Some(by_id) = apps.iter().find(|a| a.id.to_ascii_lowercase() == wanted) {
        return Resolution::Resolved(by_id.clone());
    }
    let name = if !wanted.starts_with('/') {
        wanted.strip_suffix(".app").unwrap_or(&wanted)
    } else {
        wanted.as_str()
    };
    let by_name: Vec<AppRecord> = apps
        .iter()
        .filter(|a| {
            a.name.to_ascii_lowercase() == name
                || a.bundle_name()
                    .is_some_and(|bn| bn.to_ascii_lowercase() == name)
        })
        .cloned()
        .collect();
    if by_name.len() == 1 {
        return Resolution::Resolved(by_name.into_iter().next().expect("checked len == 1"));
    }
    if by_name.len() > 1 {
        return Resolution::Ambiguous(by_name);
    }
    if let Some(by_path) = apps.iter().find(|a| {
        a.path
            .as_deref()
            .is_some_and(|p| p.to_ascii_lowercase() == wanted)
    }) {
        return Resolution::Resolved(by_path.clone());
    }
    Resolution::NotFound
}

#[derive(Clone, Debug)]
pub(crate) struct PermissionsStatus {
    pub(crate) accessibility: bool,
    pub(crate) screen_recording: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct StatusReport {
    pub(crate) platform: &'static str,
    pub(crate) ready: bool,
    pub(crate) permissions: PermissionsStatus,
    pub(crate) limitations: Vec<String>,
    pub(crate) settings_opened: Option<bool>,
}

/// Vision token/resolution budget sized for Qwen4 / KERN-35B vision tiles
/// (28px tiles, up to 2048px edge / 2400 tiles so Retina UI text stays crisp).
#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
pub(crate) struct ImageBudget;

#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
impl ImageBudget {
    const PX_PER_TILE: u32 = 28;
    const MAX_EDGE: u32 = 2048;
    const MAX_TILES: u32 = 2400;

    fn tiles(width: u32, height: u32) -> u32 {
        let tx = width.div_ceil(Self::PX_PER_TILE);
        let ty = height.div_ceil(Self::PX_PER_TILE);
        tx.saturating_mul(ty)
    }

    fn fits(width: u32, height: u32) -> bool {
        width <= Self::MAX_EDGE
            && height <= Self::MAX_EDGE
            && Self::tiles(width, height) <= Self::MAX_TILES
    }

    pub(crate) fn fit(width: u32, height: u32) -> (u32, u32) {
        let width = width.max(1);
        let height = height.max(1);
        if Self::fits(width, height) {
            return (width, height);
        }
        if height > width {
            let (h, w) = Self::fit(height, width);
            return (w, h);
        }
        let aspect = f64::from(width) / f64::from(height);
        let height_for = |w: u32| -> u32 { ((f64::from(w) / aspect).round() as u32).max(1) };
        let mut low = 1u32;
        let mut high = width;
        while high - low > 1 {
            let mid = (low + high) / 2;
            if Self::fits(mid, height_for(mid)) {
                low = mid;
            } else {
                high = mid;
            }
        }
        (low, height_for(low))
    }
}

/// Maps screenshot pixel coordinates back into global OS screen points.
#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CoordinateFrame {
    pub(crate) window: Rect,
    pub(crate) image_width: u32,
    pub(crate) image_height: u32,
}

#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
impl CoordinateFrame {
    pub(crate) fn screen_point(self, x: f64, y: f64) -> Option<(f64, f64)> {
        if self.image_width == 0
            || self.image_height == 0
            || self.window.width <= 0.0
            || self.window.height <= 0.0
        {
            return None;
        }
        let scale_x = f64::from(self.image_width) / self.window.width;
        let scale_y = f64::from(self.image_height) / self.window.height;
        Some((self.window.x + x / scale_x, self.window.y + y / scale_y))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CapturedImage {
    pub(crate) media_type: &'static str,
    pub(crate) bytes: Vec<u8>,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// Full-resolution native capture kept in memory so `computer_zoom` crops
/// crisp Retina pixels instead of upscaling a downscaled/compressed image.
#[derive(Clone, Debug)]
pub(crate) struct RawCapture {
    pub(crate) png_bytes: Vec<u8>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) width: u32,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScrollDirection {
    Up,
    Down,
    Left,
    Right,
}

#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
#[derive(Clone, Debug)]
pub(crate) enum Target {
    Element(usize),
    Point { x: f64, y: f64 },
    Focused,
}

#[cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]
#[derive(Clone, Debug)]
pub(crate) enum ComputerAction {
    Click {
        target: Target,
        button: MouseButton,
        click_count: u32,
        modifiers: Vec<super::keys::Modifier>,
    },
    TypeText {
        element_index: Option<usize>,
        text: String,
    },
    PressKey {
        combo: KeyCombo,
        repeat: u32,
        hold_ms: Option<u64>,
    },
    Scroll {
        target: Target,
        direction: ScrollDirection,
        pages: f64,
    },
    Drag {
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
    },
    SetValue {
        element_index: usize,
        value: String,
    },
    PerformSecondaryAction {
        element_index: usize,
        action: String,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct ActionOutcome {
    pub(crate) status: &'static str,
    pub(crate) method: String,
    pub(crate) detail: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct ComputerError {
    pub(crate) code: &'static str,
    pub(crate) message: String,
}

impl ComputerError {
    pub(crate) fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Platform-specific live handle bag attached to an observation (e.g. retained `AXUIElement`s on macOS).
#[cfg(target_os = "macos")]
pub(crate) type LiveHandles = super::macos::MacHandles;

#[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
pub(crate) type LiveHandles = super::linux::LinuxHandles;

#[cfg(not(any(
    target_os = "macos",
    all(target_os = "linux", feature = "linux-computer-control")
)))]
#[derive(Default)]
pub(crate) struct LiveHandles;

pub(crate) struct Observation {
    pub(crate) tree: AppTree,
    pub(crate) screenshot: Option<CapturedImage>,
    #[cfg_attr(
        not(any(
            target_os = "macos",
            all(target_os = "linux", feature = "linux-computer-control")
        )),
        allow(dead_code)
    )]
    pub(crate) raw_capture: Option<RawCapture>,
    pub(crate) screenshot_unavailable: Option<String>,
    pub(crate) frame: Option<CoordinateFrame>,
    pub(crate) file_panel: bool,
    #[cfg_attr(
        not(any(
            target_os = "macos",
            all(target_os = "linux", feature = "linux-computer-control")
        )),
        allow(dead_code)
    )]
    pub(crate) handles: LiveHandles,
}

pub(crate) fn status(open_settings: Option<&str>) -> StatusReport {
    #[cfg(target_os = "macos")]
    {
        super::macos::status(open_settings)
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::status(open_settings)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        let _ = open_settings;
        let platform = if cfg!(target_os = "windows") {
            "win32"
        } else {
            "linux"
        };
        StatusReport {
            platform,
            ready: false,
            permissions: PermissionsStatus {
                accessibility: false,
                screen_recording: false,
            },
            limitations: vec![
                "Native computer control is built in on macOS and optional on Linux (build with --features linux-computer-control); the Windows backend is not built yet."
                    .to_owned(),
            ],
            settings_opened: None,
        }
    }
}

pub(crate) fn request_missing_permissions() -> (bool, bool) {
    #[cfg(target_os = "macos")]
    {
        super::macos::request_missing_permissions()
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::request_missing_permissions()
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        (false, false)
    }
}

pub(crate) fn list_apps(query: Option<&str>, limit: usize) -> (Vec<AppRecord>, bool) {
    #[cfg(target_os = "macos")]
    {
        let apps = super::macos::scan_apps();
        page_apps(&apps, query, limit)
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::list_apps(query, limit)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        let _ = (query, limit);
        (Vec::new(), false)
    }
}

pub(crate) fn resolve_apps(names: &[String]) -> Vec<(String, Resolution)> {
    #[cfg(target_os = "macos")]
    {
        let apps = super::macos::scan_apps();
        names
            .iter()
            .map(|req| (req.clone(), resolve_in_catalog(req, &apps)))
            .collect()
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::resolve_apps(names)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        names
            .iter()
            .map(|req| (req.clone(), Resolution::NotFound))
            .collect()
    }
}

pub(crate) fn observe(
    app_id: &str,
    app_name: &str,
    capture_screenshot: bool,
    registry: &mut IndexRegistry,
) -> Result<Observation, ComputerError> {
    #[cfg(target_os = "macos")]
    {
        super::macos::observe(app_id, app_name, capture_screenshot, registry)
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::observe(app_id, app_name, capture_screenshot, registry)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        let _ = (app_id, app_name, capture_screenshot, registry);
        Err(ComputerError::new(
            "platform_unsupported",
            "Native computer control needs macOS, or a Linux build with the linux-computer-control feature.",
        ))
    }
}

pub(crate) fn perform_action(
    app_id: &str,
    app_name: &str,
    action: &ComputerAction,
    previous: Option<&Observation>,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<ActionOutcome, ComputerError> {
    #[cfg(target_os = "macos")]
    {
        super::macos::perform_action(app_id, app_name, action, previous, cancel)
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::perform_action(app_id, app_name, action, previous, cancel)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        let _ = (app_id, app_name, action, previous, cancel);
        Err(ComputerError::new(
            "platform_unsupported",
            "Native computer control needs macOS, or a Linux build with the linux-computer-control feature.",
        ))
    }
}

pub(crate) fn zoom_region(
    previous: &Observation,
    region: [u32; 4],
) -> Result<CapturedImage, ComputerError> {
    #[cfg(target_os = "macos")]
    {
        super::macos::zoom_region(previous, region)
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::zoom_region(previous, region)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        let _ = (previous, region);
        Err(ComputerError::new(
            "platform_unsupported",
            "Native computer control needs macOS, or a Linux build with the linux-computer-control feature.",
        ))
    }
}

pub(crate) fn capture_screenshot(
    app: Option<&str>,
    display: Option<u32>,
    region: Option<[i64; 4]>,
) -> Result<(CapturedImage, RawCapture, String), ComputerError> {
    #[cfg(target_os = "macos")]
    {
        super::macos::capture_screenshot(app, display, region)
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::capture_screenshot(app, display, region)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        let _ = (app, display, region);
        Err(ComputerError::new(
            "platform_unsupported",
            "Native screenshots need macOS, or a Linux build with the linux-computer-control feature.",
        ))
    }
}

pub(crate) fn sample_window_luma_thumb(app_id: &str) -> Option<Vec<u8>> {
    #[cfg(target_os = "macos")]
    {
        super::macos::sample_window_luma_thumb(app_id)
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::sample_window_luma_thumb(app_id)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        let _ = app_id;
        None
    }
}

pub(crate) fn capture_app_checkpoint(app_id: &str) -> Result<CapturedImage, ComputerError> {
    #[cfg(target_os = "macos")]
    {
        super::macos::capture_app_checkpoint(app_id)
    }
    #[cfg(all(target_os = "linux", feature = "linux-computer-control"))]
    {
        super::linux::capture_app_checkpoint(app_id)
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )))]
    {
        let _ = app_id;
        Err(ComputerError::new(
            "platform_unsupported",
            "Native screenshots need macOS, or a Linux build with the linux-computer-control feature.",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_budget_fits_large_retina_window_preserving_aspect() {
        let (w, h) = ImageBudget::fit(3024, 1964);
        assert!(w <= 2048 && h <= 2048);
        assert!(ImageBudget::tiles(w, h) <= 2400);
        assert!(
            w >= 1650,
            "Retina window should keep readable UI resolution: {w}x{h}"
        );
        let orig = 3024.0 / 1964.0;
        let fitted = f64::from(w) / f64::from(h);
        assert!((orig - fitted).abs() < 0.02);
    }

    #[test]
    fn resolves_apps_by_id_name_and_bundle_name() {
        let apps = vec![
            AppRecord {
                id: "com.apple.calculator".into(),
                name: "Kalkulator".into(),
                path: Some("/System/Applications/Calculator.app".into()),
                running: true,
            },
            AppRecord {
                id: "com.apple.Safari".into(),
                name: "Safari".into(),
                path: Some("/Applications/Safari.app".into()),
                running: false,
            },
        ];
        assert!(matches!(
            resolve_in_catalog("Calculator", &apps),
            Resolution::Resolved(r) if r.id == "com.apple.calculator"
        ));
        assert!(matches!(
            resolve_in_catalog("Kalkulator", &apps),
            Resolution::Resolved(r) if r.id == "com.apple.calculator"
        ));
        assert!(matches!(
            resolve_in_catalog("com.apple.safari", &apps),
            Resolution::Resolved(r) if r.name == "Safari"
        ));
        assert_eq!(
            resolve_in_catalog("UnknownApp", &apps),
            Resolution::NotFound
        );
    }
}
