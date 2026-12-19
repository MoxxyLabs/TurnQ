//! Linux desktop backend. AT-SPI supplies the accessible tree; XCap captures
//! windows and monitors; Enigo injects input through X11 or the desktop portal.

use super::keys::{KeyCombo, Modifier};
use super::platform::{
    ActionOutcome, AppRecord, CapturedImage, ComputerAction, ComputerError, CoordinateFrame,
    ImageBudget, Observation, PermissionsStatus, RawCapture, Resolution, ScrollDirection,
    StatusReport, Target,
};
use super::tree::{build_tree, AppTree, IndexRegistry, NodeSnapshot, Rect};
use atspi::connection::AccessibilityConnection;
use atspi::proxy::accessible::ObjectRefExt;
use atspi::proxy::proxy_ext::ProxyExt;
use atspi::{CoordType, ObjectRefOwned, Role, State};
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::Duration;
use xcap::image::codecs::png::PngEncoder;
use xcap::image::{imageops, ExtendedColorType, ImageEncoder, RgbaImage};
use xcap::{Monitor, Window};

const AX_TREE_LIMIT: usize = 1800;
const AX_DEPTH_LIMIT: usize = 48;
const AX_NODE_LIMIT: usize = 5000;

fn block_on_async<F: std::future::Future>(future: F) -> F::Output {
    static RUNTIME: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    let runtime = RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("create Tokio runtime for AT-SPI")
    });
    runtime.block_on(future)
}

pub(crate) struct LinuxHandles {
    connection: AccessibilityConnection,
    elements: Vec<ObjectRefOwned>,
}

fn desktop_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = std::env::var_os("XDG_DATA_HOME") {
        dirs.push(PathBuf::from(home).join("applications"));
    } else if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".local/share/applications"));
    }
    let data_dirs = std::env::var_os("XDG_DATA_DIRS")
        .map(|v| v.to_string_lossy().into_owned())
        .unwrap_or_else(|| "/usr/local/share:/usr/share".to_owned());
    dirs.extend(std::env::split_paths(&data_dirs).map(|path| path.join("applications")));
    dirs
}

fn desktop_entry(path: &Path, root: &Path) -> Option<(AppRecord, String)> {
    let contents = fs::read_to_string(path).ok()?;
    let mut in_entry = false;
    let mut is_application = false;
    let mut hidden = false;
    let mut no_display = false;
    let mut name = None;
    let mut exec = None;
    for line in contents.lines().map(str::trim) {
        if line.starts_with('[') && line.ends_with(']') {
            in_entry = line == "[Desktop Entry]";
            continue;
        }
        if !in_entry || line.starts_with('#') {
            continue;
        }
        if let Some((key, value)) = line.split_once('=') {
            match key {
                "Type" => is_application = value == "Application",
                "Hidden" => hidden = value.eq_ignore_ascii_case("true"),
                "NoDisplay" => no_display = value.eq_ignore_ascii_case("true"),
                "Name" => name = Some(value.to_owned()),
                "Exec" => exec = Some(value.to_owned()),
                _ => {}
            }
        }
    }
    if !is_application || hidden || no_display {
        return None;
    }
    let relative = path.strip_prefix(root).ok()?;
    let id = relative
        .to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "-")
        .strip_suffix(".desktop")?
        .to_owned();
    let name = name
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| id.clone());
    let exec = exec.unwrap_or_default();
    Some((
        AppRecord {
            id,
            name,
            path: Some(path.to_string_lossy().into_owned()),
            running: false,
        },
        exec,
    ))
}

fn scan_desktop_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    apps: &mut BTreeMap<String, (AppRecord, String)>,
) {
    if depth > 8 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_desktop_dir(root, &path, depth + 1, apps);
        } else if path.extension().is_some_and(|ext| ext == "desktop") {
            if let Some((app, exec)) = desktop_entry(&path, root) {
                apps.entry(app.id.clone()).or_insert((app, exec));
            }
        }
    }
}

fn exec_basename(exec: &str) -> Option<String> {
    let token = exec.split_whitespace().next()?.trim_matches('"');
    let basename = Path::new(token).file_name()?.to_str()?;
    Some(basename.to_ascii_lowercase())
}

fn normalize_app_name(value: &str) -> String {
    value
        .trim()
        .trim_end_matches(".desktop")
        .to_ascii_lowercase()
}

fn app_matches_window(app: &AppRecord, exec: &str, window: &Window) -> bool {
    let app_name = window.app_name().unwrap_or_default();
    let title = window.title().unwrap_or_default();
    let app_key = normalize_app_name(&app.id);
    let app_display = normalize_app_name(&app.name);
    let window_key = normalize_app_name(&app_name);
    exec_basename(exec).is_some_and(|binary| binary == window_key)
        || (!window_key.is_empty() && (window_key == app_key || window_key == app_display))
        || (!app_display.is_empty() && title.to_ascii_lowercase().starts_with(&app_display))
}

fn scan_apps() -> Vec<AppRecord> {
    let mut catalog = BTreeMap::new();
    for root in desktop_dirs() {
        scan_desktop_dir(&root, &root, 0, &mut catalog);
    }
    if let Ok(windows) = Window::all() {
        for window in windows {
            let matched = catalog
                .values_mut()
                .find(|(app, exec)| app_matches_window(app, exec, &window));
            if let Some((app, _)) = matched {
                app.running = true;
                continue;
            }
            let app_name = window.app_name().unwrap_or_default();
            if app_name.trim().is_empty() {
                continue;
            }
            let id = normalize_app_name(&app_name);
            let path = window
                .pid()
                .ok()
                .and_then(|pid| fs::read_link(format!("/proc/{pid}/exe")).ok())
                .map(|path| path.to_string_lossy().into_owned());
            catalog.entry(id.clone()).or_insert((
                AppRecord {
                    id,
                    name: app_name,
                    path,
                    running: true,
                },
                String::new(),
            ));
        }
    }
    catalog.into_values().map(|(app, _)| app).collect()
}

pub(crate) fn list_apps(query: Option<&str>, limit: usize) -> (Vec<AppRecord>, bool) {
    super::platform::page_apps(&scan_apps(), query, limit)
}

pub(crate) fn resolve_apps(names: &[String]) -> Vec<(String, Resolution)> {
    let apps = scan_apps();
    names
        .iter()
        .map(|name| {
            (
                name.clone(),
                super::platform::resolve_in_catalog(name, &apps),
            )
        })
        .collect()
}

fn is_wayland_session() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
        && std::env::var("XDG_SESSION_TYPE")
            .map(|kind| kind.eq_ignore_ascii_case("wayland"))
            .unwrap_or(true)
}

pub(crate) fn status(open_settings: Option<&str>) -> StatusReport {
    let wayland = is_wayland_session();
    let display_available =
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some();
    let accessibility = block_on_async(AccessibilityConnection::new()).is_ok();
    let mut limitations = Vec::new();
    if !accessibility {
        limitations.push(
            "The AT-SPI accessibility bus is unavailable. Enable desktop accessibility services and retry."
                .to_owned(),
        );
    }
    if !display_available {
        limitations.push("No X11 or Wayland display is available.".to_owned());
    }
    if wayland {
        limitations.push(
            "Wayland screen capture and input are authorized by the desktop portal when first used; permission is session-controlled."
                .to_owned(),
        );
    }
    if open_settings.is_some() {
        limitations.push(
            "Linux accessibility and screen-capture settings are managed by the desktop environment and were not opened automatically."
                .to_owned(),
        );
    }
    StatusReport {
        platform: "linux",
        ready: accessibility && display_available,
        permissions: PermissionsStatus {
            accessibility,
            screen_recording: display_available && !wayland,
        },
        limitations,
        settings_opened: open_settings.map(|_| false),
    }
}

pub(crate) fn request_missing_permissions() -> (bool, bool) {
    (false, false)
}

fn xcap_error(error: impl std::fmt::Display) -> ComputerError {
    ComputerError::new("screenshot_failed", error.to_string())
}

fn encode_png(image: &RgbaImage) -> Result<Vec<u8>, ComputerError> {
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes)
        .write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            ExtendedColorType::Rgba8,
        )
        .map_err(xcap_error)?;
    Ok(bytes)
}

fn captured_image(image: &RgbaImage) -> Result<(CapturedImage, RawCapture), ComputerError> {
    if image.width() == 0 || image.height() == 0 {
        return Err(ComputerError::new(
            "screenshot_failed",
            "The desktop returned an empty image.",
        ));
    }
    let raw = RawCapture {
        png_bytes: encode_png(image)?,
        width: image.width(),
        height: image.height(),
    };
    let (width, height) = ImageBudget::fit(image.width(), image.height());
    let visible = if width == image.width() && height == image.height() {
        image.clone()
    } else {
        imageops::resize(image, width, height, imageops::FilterType::Lanczos3)
    };
    Ok((
        CapturedImage {
            media_type: "image/png",
            bytes: encode_png(&visible)?,
            width,
            height,
        },
        raw,
    ))
}

fn image_frame(
    image: &RgbaImage,
    window: Rect,
) -> Result<(CapturedImage, RawCapture, CoordinateFrame), ComputerError> {
    let (captured, raw) = captured_image(image)?;
    let frame = CoordinateFrame {
        window,
        image_width: captured.width,
        image_height: captured.height,
    };
    Ok((captured, raw, frame))
}

fn window_bounds(window: &Window) -> Result<Rect, ComputerError> {
    Ok(Rect {
        x: f64::from(window.x().map_err(xcap_error)?),
        y: f64::from(window.y().map_err(xcap_error)?),
        width: f64::from(window.width().map_err(xcap_error)?),
        height: f64::from(window.height().map_err(xcap_error)?),
    })
}

fn matching_window(app: &AppRecord) -> Result<Window, ComputerError> {
    let record = scan_apps()
        .into_iter()
        .find(|candidate| candidate.id.eq_ignore_ascii_case(&app.id))
        .unwrap_or_else(|| app.clone());
    let exec = record
        .path
        .as_deref()
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("Exec=").map(str::to_owned))
        })
        .unwrap_or_default();
    matching_windows(&record, &exec)?
        .into_iter()
        .next()
        .ok_or_else(|| {
            ComputerError::new(
                "no_window",
                format!("Could not find a visible window for {}.", app.name),
            )
        })
}

fn matching_windows(app: &AppRecord, exec: &str) -> Result<Vec<Window>, ComputerError> {
    Ok(Window::all()
        .map_err(xcap_error)?
        .into_iter()
        .filter(|window| app_matches_window(app, exec, window))
        .collect())
}

fn matching_window_for_title(
    app: &AppRecord,
    title: Option<&str>,
) -> Result<Option<Window>, ComputerError> {
    let exec = app
        .path
        .as_deref()
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("Exec=").map(str::to_owned))
        })
        .unwrap_or_default();
    let candidates = matching_windows(app, &exec)?;
    let exact = title
        .map(|title| {
            candidates
                .iter()
                .filter(|window| {
                    window
                        .title()
                        .ok()
                        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(title))
                })
                .count()
        })
        .unwrap_or(0);
    if exact == 1 {
        return Ok(title.and_then(|title| {
            candidates.into_iter().find(|window| {
                window
                    .title()
                    .ok()
                    .is_some_and(|candidate| candidate.eq_ignore_ascii_case(title))
            })
        }));
    }
    if candidates.len() == 1 {
        return Ok(candidates.into_iter().next());
    }
    Ok(None)
}

fn target_window(
    app_id: &str,
    app_name: &str,
    previous: Option<&Observation>,
) -> Result<Window, ComputerError> {
    let app = scan_apps()
        .into_iter()
        .find(|app| app.id.eq_ignore_ascii_case(app_id))
        .unwrap_or_else(|| AppRecord {
            id: app_id.to_owned(),
            name: app_name.to_owned(),
            path: None,
            running: false,
        });
    let candidates = Window::all().map_err(xcap_error)?;
    let exec = app
        .path
        .as_deref()
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("Exec=").map(str::to_owned))
        })
        .unwrap_or_default();
    let expected = previous.and_then(|observation| observation.tree.window_id.as_deref());
    candidates
        .into_iter()
        .find(|window| {
            app_matches_window(&app, &exec, window)
                && expected.is_none_or(|id| window.id().ok().is_some_and(|wid| id == wid.to_string()))
        })
        .ok_or_else(|| {
            if expected.is_some() {
                ComputerError::new(
                    "stale_element",
                    "The observed application window is no longer available. Refresh app state before acting.",
                )
            } else {
                ComputerError::new(
                    "no_window",
                    format!("Could not find a visible window for {}.", app.name),
                )
            }
        })
}

fn capture_window(
    window: &Window,
) -> Result<(CapturedImage, RawCapture, CoordinateFrame), ComputerError> {
    let image = window.capture_image().map_err(xcap_error)?;
    image_frame(&image, window_bounds(window)?)
}

fn decode_png(bytes: &[u8]) -> Result<RgbaImage, ComputerError> {
    xcap::image::load_from_memory(bytes)
        .map(|image| image.to_rgba8())
        .map_err(|error| ComputerError::new("screenshot_failed", error.to_string()))
}

fn crop_image(
    image: &RgbaImage,
    x: i64,
    y: i64,
    width: i64,
    height: i64,
) -> Result<RgbaImage, ComputerError> {
    if width <= 0 || height <= 0 {
        return Err(ComputerError::new(
            "invalid_arguments",
            "Region width and height must be positive.",
        ));
    }
    let right = x.saturating_add(width);
    let bottom = y.saturating_add(height);
    if x < 0 || y < 0 || right > i64::from(image.width()) || bottom > i64::from(image.height()) {
        return Err(ComputerError::new(
            "invalid_region",
            "The requested region extends beyond the selected display.",
        ));
    }
    let x0 = x as u32;
    let y0 = y as u32;
    let x1 = right as u32;
    let y1 = bottom as u32;
    Ok(imageops::crop_imm(image, x0, y0, x1 - x0, y1 - y0).to_image())
}

fn selected_monitor(display: Option<u32>) -> Result<Monitor, ComputerError> {
    let monitors = Monitor::all().map_err(xcap_error)?;
    if monitors.is_empty() {
        return Err(ComputerError::new(
            "screenshot_failed",
            "No desktop monitors are available.",
        ));
    }
    match display {
        Some(id) => monitors
            .iter()
            .find(|monitor| monitor.id().ok() == Some(id))
            .or_else(|| monitors.get(id as usize))
            .cloned()
            .ok_or_else(|| {
                ComputerError::new("invalid_arguments", format!("Display {id} was not found."))
            }),
        None => Ok(monitors
            .iter()
            .find(|monitor| monitor.is_primary().unwrap_or(false))
            .unwrap_or(&monitors[0])
            .clone()),
    }
}

pub(crate) fn capture_screenshot(
    app: Option<&str>,
    display: Option<u32>,
    region: Option<[i64; 4]>,
) -> Result<(CapturedImage, RawCapture, String), ComputerError> {
    if let Some(app_name) = app.map(str::trim).filter(|name| !name.is_empty()) {
        let record = match super::platform::resolve_in_catalog(app_name, &scan_apps()) {
            Resolution::Resolved(app) => app,
            Resolution::Ambiguous(candidates) => {
                let names = candidates
                    .into_iter()
                    .take(6)
                    .map(|candidate| candidate.name)
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(ComputerError::new(
                    "ambiguous_app",
                    format!("App name {app_name:?} is ambiguous ({names})."),
                ));
            }
            Resolution::NotFound => {
                return Err(ComputerError::new(
                    "app_not_found",
                    format!("No application matching {app_name:?}."),
                ));
            }
        };
        let window = matching_window(&record).map_err(|error| {
            ComputerError::new(
                "app_not_running",
                format!("{} is not running: {}", record.name, error.message),
            )
        })?;
        let (image, raw, _) = capture_window(&window)?;
        return Ok((image, raw, format!("window: {}", record.name)));
    }

    let monitor = selected_monitor(display)?;
    let image = monitor.capture_image().map_err(xcap_error)?;
    let ((captured, raw), target) = if let Some([x, y, width, height]) = region {
        let local_x = x - i64::from(monitor.x().map_err(xcap_error)?);
        let local_y = y - i64::from(monitor.y().map_err(xcap_error)?);
        let cropped = crop_image(&image, local_x, local_y, width, height)?;
        (
            captured_image(&cropped)?,
            format!("region [{x}, {y}, {width}, {height}]"),
        )
    } else {
        let display_name = monitor.name().unwrap_or_else(|_| "display".to_owned());
        (captured_image(&image)?, display_name)
    };
    Ok((captured, raw, target))
}

pub(crate) fn capture_app_checkpoint(app_id: &str) -> Result<CapturedImage, ComputerError> {
    let record = scan_apps()
        .into_iter()
        .find(|app| app.id.eq_ignore_ascii_case(app_id))
        .ok_or_else(|| {
            ComputerError::new(
                "app_not_found",
                format!("Application {app_id:?} was not found."),
            )
        })?;
    let (image, _, _) = capture_window(&matching_window(&record)?)?;
    Ok(image)
}

pub(crate) fn sample_window_luma_thumb(app_id: &str) -> Option<Vec<u8>> {
    let record = scan_apps()
        .into_iter()
        .find(|app| app.id.eq_ignore_ascii_case(app_id))?;
    let window = matching_window(&record).ok()?;
    let image = window.capture_image().ok()?;
    let thumb = imageops::resize(&image, 64, 64, imageops::FilterType::Triangle);
    Some(
        thumb
            .pixels()
            .map(|pixel| {
                ((u16::from(pixel[0]) * 77 + u16::from(pixel[1]) * 150 + u16::from(pixel[2]) * 29)
                    >> 8) as u8
            })
            .collect(),
    )
}

fn app_name_matches(wanted_id: &str, wanted_name: &str, candidate: &str) -> bool {
    let wanted_id = normalize_app_name(wanted_id);
    let wanted_name = normalize_app_name(wanted_name);
    let candidate = normalize_app_name(candidate);
    candidate == wanted_id
        || candidate == wanted_name
        || (!wanted_id.is_empty() && candidate.starts_with(&wanted_id))
        || (!wanted_name.is_empty() && candidate.starts_with(&wanted_name))
}

fn matching_app<'a>(
    connection: &'a AccessibilityConnection,
    app_id: &'a str,
    app_name: &'a str,
) -> impl std::future::Future<Output = Result<(ObjectRefOwned, String), ComputerError>> + 'a {
    async move {
        let registry = connection
            .root_accessible_on_registry()
            .await
            .map_err(|error| ComputerError::new("accessibility_unavailable", error.to_string()))?;
        let apps = registry
            .get_children()
            .await
            .map_err(|error| ComputerError::new("accessibility_unavailable", error.to_string()))?;
        for object in apps {
            if object.is_null() {
                continue;
            }
            let Ok(proxy) = object.as_accessible_proxy(connection.connection()).await else {
                continue;
            };
            let observed_name = proxy.name().await.unwrap_or_default();
            if app_name_matches(app_id, app_name, &observed_name) {
                return Ok((object, observed_name));
            }
        }
        Err(ComputerError::new(
            "app_not_found",
            format!("No AT-SPI application matching {app_name:?} was found."),
        ))
    }
}

fn ax_role(role: Role) -> String {
    match role {
        Role::Application => "AXApplication".to_owned(),
        Role::Window | Role::Frame | Role::Dialog => "AXWindow".to_owned(),
        Role::Button => "AXButton".to_owned(),
        Role::CheckBox => "AXCheckBox".to_owned(),
        Role::RadioButton => "AXRadioButton".to_owned(),
        Role::ComboBox => "AXComboBox".to_owned(),
        Role::Entry => "AXTextField".to_owned(),
        Role::PasswordText => "AXTextField".to_owned(),
        Role::Text => "AXTextArea".to_owned(),
        Role::Label | Role::Static => "AXStaticText".to_owned(),
        Role::Link => "AXLink".to_owned(),
        Role::ScrollPane => "AXScrollArea".to_owned(),
        Role::Panel | Role::Filler | Role::RootPane => "AXGroup".to_owned(),
        Role::List => "AXList".to_owned(),
        Role::ListItem => "AXRow".to_owned(),
        Role::Table => "AXTable".to_owned(),
        Role::Tree => "AXOutline".to_owned(),
        Role::Menu => "AXMenu".to_owned(),
        Role::MenuItem => "AXMenuItem".to_owned(),
        Role::MenuBar => "AXMenuBar".to_owned(),
        Role::Slider => "AXSlider".to_owned(),
        Role::Image => "AXImage".to_owned(),
        Role::ProgressBar => "AXProgressIndicator".to_owned(),
        Role::ScrollBar => "AXScrollBar".to_owned(),
        Role::FileChooser => "AXFileChooser".to_owned(),
        _ => {
            let name = role
                .name()
                .split_whitespace()
                .map(|word| {
                    let mut chars = word.chars();
                    chars
                        .next()
                        .map(|first| first.to_ascii_uppercase().to_string() + chars.as_str())
                        .unwrap_or_default()
                })
                .collect::<String>();
            format!("AX{name}")
        }
    }
}

#[async_recursion::async_recursion]
async fn accessible_node(
    connection: &AccessibilityConnection,
    object: ObjectRefOwned,
    elements: &mut Vec<ObjectRefOwned>,
    depth: usize,
    count: &mut usize,
) -> Result<NodeSnapshot, ComputerError> {
    if depth > AX_DEPTH_LIMIT || *count >= AX_NODE_LIMIT {
        return Ok(NodeSnapshot {
            role: "AXUnknown".to_owned(),
            role_description: None,
            title: None,
            description: None,
            placeholder: None,
            identifier: None,
            value: None,
            secure: false,
            enabled: false,
            focused: false,
            selected: false,
            expanded: None,
            actions: Vec::new(),
            handle: 0,
            children: Vec::new(),
            frame: None,
        });
    }
    *count += 1;
    let handle = elements.len();
    elements.push(object.clone());
    let proxy = object
        .as_accessible_proxy(connection.connection())
        .await
        .map_err(|error| ComputerError::new("stale_element", error.to_string()))?;
    let role = proxy.get_role().await.unwrap_or(Role::Unknown);
    let states = proxy.get_state().await.unwrap_or_default();
    let secure = role == Role::PasswordText;
    let interfaces = proxy.proxies().await.ok();
    let attributes = proxy.get_attributes().await.unwrap_or_default();
    let frame = if let Some(interfaces) = &interfaces {
        if let Ok(component) = interfaces.component().await {
            component
                .get_extents(CoordType::Screen)
                .await
                .ok()
                .and_then(|(x, y, width, height)| {
                    (width > 0 && height > 0).then_some(Rect {
                        x: f64::from(x),
                        y: f64::from(y),
                        width: f64::from(width),
                        height: f64::from(height),
                    })
                })
        } else {
            None
        }
    } else {
        None
    };
    let mut value = None;
    if !secure {
        if let Some(interfaces) = &interfaces {
            if let Ok(text) = interfaces.text().await {
                value = text
                    .get_text(0, 300)
                    .await
                    .ok()
                    .filter(|text| !text.is_empty());
            } else if let Ok(value_proxy) = interfaces.value().await {
                value = value_proxy
                    .current_value()
                    .await
                    .ok()
                    .map(|value| value.to_string());
            }
        }
    }
    let mut actions = Vec::new();
    if let Some(interfaces) = &interfaces {
        if let Ok(action) = interfaces.action().await {
            let count = action.n_actions().await.unwrap_or(0).clamp(0, 16);
            for index in 0..count {
                if let Ok(name) = action.get_name(index).await {
                    if matches!(
                        name.to_ascii_lowercase().as_str(),
                        "click" | "press" | "activate"
                    ) {
                        actions.push("AXPress".to_owned());
                    } else {
                        actions.push(format!("Name:{name}"));
                    }
                }
            }
        }
    }
    let mut children = Vec::new();
    if depth < AX_DEPTH_LIMIT && *count < AX_NODE_LIMIT {
        if let Ok(child_refs) = proxy.get_children().await {
            for child in child_refs
                .into_iter()
                .take(AX_NODE_LIMIT.saturating_sub(*count))
            {
                if child.is_null() {
                    continue;
                }
                if let Ok(node) =
                    accessible_node(connection, child, elements, depth + 1, count).await
                {
                    children.push(node);
                }
            }
        }
    }
    Ok(NodeSnapshot {
        role: ax_role(role),
        role_description: proxy.get_role_name().await.ok(),
        title: proxy.name().await.ok().filter(|name| !name.is_empty()),
        description: proxy
            .description()
            .await
            .ok()
            .filter(|desc| !desc.is_empty()),
        placeholder: attributes.get("placeholder-text").cloned(),
        identifier: proxy.accessible_id().await.ok().filter(|id| !id.is_empty()),
        value,
        secure,
        enabled: states.contains(State::Enabled) || states.contains(State::Sensitive),
        focused: states.contains(State::Focused),
        selected: states.contains(State::Selected),
        expanded: states
            .contains(State::Expandable)
            .then_some(states.contains(State::Expanded)),
        actions,
        handle,
        children,
        frame,
    })
}

fn window_ref<'a>(
    connection: &'a AccessibilityConnection,
    app: &'a ObjectRefOwned,
) -> impl std::future::Future<Output = Result<Option<ObjectRefOwned>, ComputerError>> + 'a {
    async move {
        let proxy = app
            .as_accessible_proxy(connection.connection())
            .await
            .map_err(|error| ComputerError::new("accessibility_unavailable", error.to_string()))?;
        let children = proxy
            .get_children()
            .await
            .map_err(|error| ComputerError::new("accessibility_unavailable", error.to_string()))?;
        let mut fallback = None;
        for child in children {
            if child.is_null() {
                continue;
            }
            let Ok(child_proxy) = child.as_accessible_proxy(connection.connection()).await else {
                continue;
            };
            let states = child_proxy.get_state().await.unwrap_or_default();
            if states.contains(State::Active) {
                return Ok(Some(child));
            }
            if fallback.is_none() {
                fallback = Some(child);
            }
        }
        Ok(fallback)
    }
}

pub(crate) fn observe(
    app_id: &str,
    app_name: &str,
    capture_screenshot: bool,
    registry: &mut IndexRegistry,
) -> Result<Observation, ComputerError> {
    let connection = block_on_async(AccessibilityConnection::new()).map_err(|error| {
        ComputerError::new(
            "permission_denied",
            format!("The AT-SPI accessibility bus is unavailable: {error}"),
        )
    })?;
    let (app, _) = block_on_async(matching_app(&connection, app_id, app_name))?;
    let window = block_on_async(window_ref(&connection, &app))?;
    let mut elements = Vec::new();
    let mut count = 0;
    let (root, window_title, window_frame) = if let Some(window_ref) = window {
        let node = block_on_async(accessible_node(
            &connection,
            window_ref.clone(),
            &mut elements,
            0,
            &mut count,
        ))?;
        let title = node.title.clone();
        let frame = node.frame;
        (node, title, frame)
    } else {
        let mut node = block_on_async(accessible_node(
            &connection,
            app.clone(),
            &mut elements,
            0,
            &mut count,
        ))?;
        node.description = Some("Application has no open window.".to_owned());
        (node, None, None)
    };
    let target_window = scan_apps()
        .into_iter()
        .find(|record| record.id.eq_ignore_ascii_case(app_id))
        .and_then(|record| matching_window_for_title(&record, window_title.as_deref()).ok())
        .flatten();
    let window_id = target_window
        .as_ref()
        .and_then(|window| window.id().ok())
        .map(|id| id.to_string());
    let tree: AppTree = build_tree(
        app_name.to_owned(),
        window_title,
        window_id,
        &root,
        AX_TREE_LIMIT,
        registry,
    );
    let (screenshot, raw_capture, screenshot_unavailable, frame) = if !capture_screenshot {
        (None, None, None, None)
    } else if let Some(window) = target_window {
        match capture_window(&window) {
            Ok((image, raw, frame)) => (Some(image), Some(raw), None, Some(frame)),
            Err(error) => (None, None, Some(error.message), None),
        }
    } else {
        let reason = if window_frame.is_some() {
            "No X11/Wayland window was available for screenshot capture."
        } else {
            "No visible window bounds are available."
        };
        (None, None, Some(reason.to_owned()), None)
    };
    let file_panel = root.role == "AXFileChooser"
        || root.title.as_deref().is_some_and(|title| {
            let title = title.to_ascii_lowercase();
            title.contains("open file") || title.contains("save file")
        });
    Ok(Observation {
        tree,
        screenshot,
        raw_capture,
        screenshot_unavailable,
        frame,
        file_panel,
        handles: LinuxHandles {
            connection,
            elements,
        },
    })
}

fn image_for_zoom(previous: &Observation) -> Result<RgbaImage, ComputerError> {
    let raw = previous.raw_capture.as_ref().ok_or_else(|| {
        ComputerError::new(
            "no_screenshot",
            "No full-resolution screenshot is available.",
        )
    })?;
    decode_png(&raw.png_bytes)
}

pub(crate) fn zoom_region(
    previous: &Observation,
    region: [u32; 4],
) -> Result<CapturedImage, ComputerError> {
    let screenshot = previous.screenshot.as_ref().ok_or_else(|| {
        ComputerError::new(
            "no_screenshot",
            "No screenshot is available for this app. Call computer_get_app_state first.",
        )
    })?;
    let [x0, y0, x1, y1] = region;
    if x1 <= x0 || y1 <= y0 || x1 > screenshot.width || y1 > screenshot.height {
        return Err(ComputerError::new(
            "invalid_region",
            format!(
                "Region [{x0}, {y0}, {x1}, {y1}] must lie inside the latest screenshot ({}x{}).",
                screenshot.width, screenshot.height
            ),
        ));
    }
    let source = image_for_zoom(previous)?;
    let scale_x = f64::from(source.width()) / f64::from(screenshot.width);
    let scale_y = f64::from(source.height()) / f64::from(screenshot.height);
    let left = (f64::from(x0) * scale_x).floor() as u32;
    let top = (f64::from(y0) * scale_y).floor() as u32;
    let right = (f64::from(x1) * scale_x)
        .ceil()
        .min(f64::from(source.width())) as u32;
    let bottom = (f64::from(y1) * scale_y)
        .ceil()
        .min(f64::from(source.height())) as u32;
    let crop = imageops::crop_imm(&source, left, top, right - left, bottom - top).to_image();
    let (width, height) = ImageBudget::fit(crop.width(), crop.height());
    let resized = if width == crop.width() && height == crop.height() {
        crop
    } else {
        imageops::resize(&crop, width, height, imageops::FilterType::Lanczos3)
    };
    Ok(CapturedImage {
        media_type: "image/png",
        bytes: encode_png(&resized)?,
        width: resized.width(),
        height: resized.height(),
    })
}

fn accessible_element<'a>(
    previous: &'a Observation,
    index: usize,
) -> Result<(&'a super::tree::AppElement, &'a ObjectRefOwned), ComputerError> {
    let element = previous
        .tree
        .elements
        .iter()
        .find(|element| element.index == index)
        .ok_or_else(|| {
            ComputerError::new(
                "stale_element",
                format!("Element [{index}] is not in the latest accessibility tree."),
            )
        })?;
    let object = previous
        .handles
        .elements
        .get(element.handle)
        .ok_or_else(|| ComputerError::new("stale_element", "The accessibility handle expired."))?;
    Ok((element, object))
}

fn element_point(
    previous: Option<&Observation>,
    index: usize,
) -> Result<(f64, f64), ComputerError> {
    let element = previous
        .and_then(|observation| observation.tree.elements.iter().find(|e| e.index == index))
        .ok_or_else(|| {
            ComputerError::new(
                "stale_element",
                format!("Element [{index}] is not in the latest accessibility tree."),
            )
        })?;
    let frame = element.screen_frame.ok_or_else(|| {
        ComputerError::new(
            "unsupported",
            format!("Element [{index}] has no screen bounds."),
        )
    })?;
    Ok(frame.center())
}

fn point_in_frame(
    previous: Option<&Observation>,
    x: f64,
    y: f64,
) -> Result<(f64, f64), ComputerError> {
    let observation = previous.ok_or_else(|| {
        ComputerError::new(
            "no_screenshot",
            "Screen coordinates require a recent screenshot. Call computer_get_app_state first.",
        )
    })?;
    let frame = observation.frame.ok_or_else(|| {
        ComputerError::new(
            "no_screenshot",
            "Screen coordinates require a recent screenshot. Call computer_get_app_state first.",
        )
    })?;
    if x < 0.0 || y < 0.0 || x >= f64::from(frame.image_width) || y >= f64::from(frame.image_height)
    {
        return Err(ComputerError::new(
            "invalid_target",
            "The requested point is outside the latest application screenshot.",
        ));
    }
    frame.screen_point(x, y).ok_or_else(|| {
        ComputerError::new(
            "invalid_target",
            "The screenshot coordinate frame is invalid.",
        )
    })
}

fn input_error(error: impl std::fmt::Display) -> ComputerError {
    ComputerError::new("input_failed", error.to_string())
}

fn new_input() -> Result<Enigo, ComputerError> {
    Enigo::new(&Settings::default()).map_err(input_error)
}

fn move_to(input: &mut Enigo, x: f64, y: f64) -> Result<(), ComputerError> {
    input
        .move_mouse(x.round() as i32, y.round() as i32, Coordinate::Abs)
        .map_err(input_error)
}

fn enigo_key(name: &str) -> Option<Key> {
    Some(match name {
        "enter" => Key::Return,
        "tab" => Key::Tab,
        "escape" => Key::Escape,
        "backspace" => Key::Backspace,
        "forward_delete" => Key::Delete,
        "space" => Key::Space,
        "up" => Key::UpArrow,
        "down" => Key::DownArrow,
        "left" => Key::LeftArrow,
        "right" => Key::RightArrow,
        "home" => Key::Home,
        "end" => Key::End,
        "page_up" => Key::PageUp,
        "page_down" => Key::PageDown,
        "insert" => Key::Insert,
        "caps_lock" => Key::CapsLock,
        "help" => Key::Help,
        "f1" => Key::F1,
        "f2" => Key::F2,
        "f3" => Key::F3,
        "f4" => Key::F4,
        "f5" => Key::F5,
        "f6" => Key::F6,
        "f7" => Key::F7,
        "f8" => Key::F8,
        "f9" => Key::F9,
        "f10" => Key::F10,
        "f11" => Key::F11,
        "f12" => Key::F12,
        "f13" => Key::F13,
        "f14" => Key::F14,
        "f15" => Key::F15,
        "f16" => Key::F16,
        "f17" => Key::F17,
        "f18" => Key::F18,
        "f19" => Key::F19,
        "f20" => Key::F20,
        "f21" => Key::F21,
        "f22" => Key::F22,
        "f23" => Key::F23,
        "f24" => Key::F24,
        _ => {
            let mut chars = name.chars();
            Key::Unicode(chars.next().filter(|_| chars.next().is_none())?)
        }
    })
}

fn modifier_key(modifier: Modifier) -> Key {
    match modifier {
        Modifier::Ctrl => Key::Control,
        Modifier::Alt => Key::Alt,
        Modifier::Shift => Key::Shift,
        Modifier::Meta => Key::Meta,
    }
}

fn press_combo(
    input: &mut Enigo,
    combo: &KeyCombo,
    repeat: u32,
    hold_ms: Option<u64>,
    cancel: &AtomicBool,
) -> Result<(), ComputerError> {
    for _ in 0..repeat {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(ComputerError::new("cancelled", "Key press was cancelled."));
        }
        let keys = combo
            .keys
            .iter()
            .map(|name| enigo_key(name))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                ComputerError::new(
                    "unsupported",
                    "This key is not supported by the Linux input backend.",
                )
            })?;
        let mut held = Vec::new();
        for key in combo
            .modifiers
            .iter()
            .copied()
            .map(modifier_key)
            .chain(keys)
        {
            if let Err(error) = input.key(key, Direction::Press) {
                for held_key in held.into_iter().rev() {
                    let _ = input.key(held_key, Direction::Release);
                }
                return Err(input_error(error));
            }
            held.push(key);
        }
        if let Some(duration) = hold_ms {
            let until = std::time::Instant::now() + Duration::from_millis(duration);
            while std::time::Instant::now() < until {
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                thread::sleep(
                    Duration::from_millis(10)
                        .min(until.saturating_duration_since(std::time::Instant::now())),
                );
            }
        }
        let cancelled = cancel.load(std::sync::atomic::Ordering::Relaxed);
        let mut release_error = None;
        for key in held.into_iter().rev() {
            if let Err(error) = input.key(key, Direction::Release) {
                release_error.get_or_insert_with(|| input_error(error));
            }
        }
        if let Some(error) = release_error {
            return Err(error);
        }
        if cancelled {
            return Err(ComputerError::new("cancelled", "Key press was cancelled."));
        }
    }
    Ok(())
}

fn ensure_focused(
    app_id: &str,
    app_name: &str,
    previous: Option<&Observation>,
) -> Result<(), ComputerError> {
    let record = scan_apps()
        .into_iter()
        .find(|app| app.id.eq_ignore_ascii_case(app_id))
        .unwrap_or_else(|| AppRecord {
            id: app_id.to_owned(),
            name: app_name.to_owned(),
            path: None,
            running: false,
        });
    let exec = record
        .path
        .as_deref()
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("Exec=").map(str::to_owned))
        })
        .unwrap_or_default();
    let expected = previous.and_then(|observation| observation.tree.window_id.as_deref());
    let windows = Window::all().map_err(input_error)?;
    if windows.iter().any(|window| {
        app_matches_window(&record, &exec, window)
            && window.is_focused().unwrap_or(false)
            && expected.is_none_or(|id| window.id().ok().is_some_and(|wid| id == wid.to_string()))
    }) {
        Ok(())
    } else {
        Err(ComputerError::new(
            "app_not_focused",
            format!(
                "{} is not the focused window. Focus it before sending keyboard input.",
                app_name
            ),
        ))
    }
}

fn validate_target_point(
    app_id: &str,
    app_name: &str,
    previous: Option<&Observation>,
    x: f64,
    y: f64,
) -> Result<(), ComputerError> {
    let window = target_window(app_id, app_name, previous)?;
    let bounds = window_bounds(&window)?;
    if x < bounds.x || y < bounds.y || x >= bounds.x + bounds.width || y >= bounds.y + bounds.height
    {
        return Err(ComputerError::new(
            "invalid_target",
            "The requested screen point is outside the approved application window.",
        ));
    }
    Ok(())
}

fn click_at(
    input: &mut Enigo,
    x: f64,
    y: f64,
    button: super::platform::MouseButton,
    count: u32,
    modifiers: &[Modifier],
) -> Result<(), ComputerError> {
    move_to(input, x, y)?;
    let mut held = Vec::new();
    for modifier in modifiers {
        let key = modifier_key(*modifier);
        if let Err(error) = input.key(key, Direction::Press) {
            for held_key in held.into_iter().rev() {
                let _ = input.key(held_key, Direction::Release);
            }
            return Err(input_error(error));
        }
        held.push(key);
    }
    let button = match button {
        super::platform::MouseButton::Left => Button::Left,
        super::platform::MouseButton::Right => Button::Right,
        super::platform::MouseButton::Middle => Button::Middle,
    };
    let click_result = (|| {
        for _ in 0..count {
            input
                .button(button, Direction::Click)
                .map_err(input_error)?;
        }
        Ok(())
    })();
    let mut release_error = None;
    for key in held.into_iter().rev() {
        if let Err(error) = input.key(key, Direction::Release) {
            release_error.get_or_insert_with(|| input_error(error));
        }
    }
    click_result?;
    if let Some(error) = release_error {
        return Err(error);
    }
    Ok(())
}

fn perform_atspi_action(
    previous: &Observation,
    index: usize,
    wanted: &str,
) -> Result<ActionOutcome, ComputerError> {
    let (_, object) = accessible_element(previous, index)?;
    block_on_async(async {
        let proxy = object
            .as_accessible_proxy(previous.handles.connection.connection())
            .await
            .map_err(|error| ComputerError::new("stale_element", error.to_string()))?;
        let interfaces = proxy
            .proxies()
            .await
            .map_err(|error| ComputerError::new("unsupported", error.to_string()))?;
        let actions = interfaces
            .action()
            .await
            .map_err(|error| ComputerError::new("unsupported", error.to_string()))?;
        let count = actions.n_actions().await.map_err(input_error)?.clamp(0, 64);
        for index in 0..count {
            let name = actions.get_name(index).await.map_err(input_error)?;
            let localized = actions.get_localized_name(index).await.unwrap_or_default();
            if name.eq_ignore_ascii_case(wanted) || localized.eq_ignore_ascii_case(wanted) {
                if actions.do_action(index).await.map_err(input_error)? {
                    return Ok(ActionOutcome {
                        status: "delivered",
                        method: "atspi_action".to_owned(),
                        detail: Some(name),
                    });
                }
                return Err(ComputerError::new(
                    "ineffective",
                    format!("The accessibility action {wanted:?} was rejected."),
                ));
            }
        }
        Err(ComputerError::new(
            "unsupported",
            format!("Element [{index}] does not expose action {wanted:?}."),
        ))
    })
}

fn set_accessible_value(
    previous: &Observation,
    index: usize,
    value: &str,
) -> Result<ActionOutcome, ComputerError> {
    let (_, object) = accessible_element(previous, index)?;
    block_on_async(async {
        let proxy = object
            .as_accessible_proxy(previous.handles.connection.connection())
            .await
            .map_err(|error| ComputerError::new("stale_element", error.to_string()))?;
        let interfaces = proxy
            .proxies()
            .await
            .map_err(|error| ComputerError::new("unsupported", error.to_string()))?;
        let editable = interfaces.editable_text().await.map_err(|_| {
            ComputerError::new(
                "unsupported",
                format!("Element [{index}] does not support direct text editing."),
            )
        })?;
        if editable
            .set_text_contents(value)
            .await
            .map_err(input_error)?
        {
            Ok(ActionOutcome {
                status: "delivered",
                method: "atspi_set_text".to_owned(),
                detail: None,
            })
        } else {
            Err(ComputerError::new(
                "ineffective",
                format!("AT-SPI rejected the value for element [{index}]."),
            ))
        }
    })
}

pub(crate) fn perform_action(
    app_id: &str,
    app_name: &str,
    action: &ComputerAction,
    previous: Option<&Observation>,
    cancel: &AtomicBool,
) -> Result<ActionOutcome, ComputerError> {
    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(ComputerError::new("cancelled", "Action was cancelled."));
    }
    match action {
        ComputerAction::SetValue {
            element_index,
            value,
        } => set_accessible_value(
            previous.ok_or_else(|| {
                ComputerError::new(
                    "stale_element",
                    "Call computer_get_app_state before setting a value.",
                )
            })?,
            *element_index,
            value,
        ),
        ComputerAction::PerformSecondaryAction {
            element_index,
            action,
        } => perform_atspi_action(
            previous.ok_or_else(|| {
                ComputerError::new(
                    "stale_element",
                    "Call computer_get_app_state before using an element action.",
                )
            })?,
            *element_index,
            action,
        ),
        ComputerAction::PressKey {
            combo,
            repeat,
            hold_ms,
        } => {
            ensure_focused(app_id, app_name, previous)?;
            let mut input = new_input()?;
            press_combo(&mut input, combo, *repeat, *hold_ms, cancel)?;
            Ok(ActionOutcome {
                status: "delivered",
                method: "key_event".to_owned(),
                detail: hold_ms.map(|duration| format!("held {duration}ms")),
            })
        }
        ComputerAction::TypeText {
            element_index,
            text,
        } => {
            let mut input = new_input()?;
            if let Some(index) = element_index {
                let (x, y) = element_point(previous, *index)?;
                validate_target_point(app_id, app_name, previous, x, y)?;
                click_at(&mut input, x, y, super::platform::MouseButton::Left, 1, &[])?;
            } else {
                ensure_focused(app_id, app_name, previous)?;
            }
            input.text(text).map_err(input_error)?;
            Ok(ActionOutcome {
                status: "delivered",
                method: "unicode_keyboard".to_owned(),
                detail: None,
            })
        }
        ComputerAction::Click {
            target,
            button,
            click_count,
            modifiers,
        } => {
            let (x, y) = match target {
                Target::Element(index) => element_point(previous, *index)?,
                Target::Point { x, y } => point_in_frame(previous, *x, *y)?,
                Target::Focused => {
                    return Err(ComputerError::new(
                        "invalid_target",
                        "Click requires an element index or x and y.",
                    ));
                }
            };
            validate_target_point(app_id, app_name, previous, x, y)?;
            click_at(&mut new_input()?, x, y, *button, *click_count, modifiers)?;
            Ok(ActionOutcome {
                status: "delivered",
                method: "mouse_click".to_owned(),
                detail: None,
            })
        }
        ComputerAction::Scroll {
            target,
            direction,
            pages,
        } => {
            let (x, y) = match target {
                Target::Element(index) => element_point(previous, *index)?,
                Target::Point { x, y } => point_in_frame(previous, *x, *y)?,
                Target::Focused => {
                    return Err(ComputerError::new(
                        "invalid_target",
                        "Scroll requires an element index or x and y.",
                    ));
                }
            };
            validate_target_point(app_id, app_name, previous, x, y)?;
            let mut input = new_input()?;
            move_to(&mut input, x, y)?;
            let (axis, sign) = match direction {
                ScrollDirection::Up => (Axis::Vertical, -1.0),
                ScrollDirection::Down => (Axis::Vertical, 1.0),
                ScrollDirection::Left => (Axis::Horizontal, -1.0),
                ScrollDirection::Right => (Axis::Horizontal, 1.0),
            };
            let amount = (pages * 3.0 * sign).round().clamp(-100.0, 100.0) as i32;
            input.scroll(amount, axis).map_err(input_error)?;
            Ok(ActionOutcome {
                status: "delivered",
                method: "scroll_wheel".to_owned(),
                detail: None,
            })
        }
        ComputerAction::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
        } => {
            let (x0, y0) = point_in_frame(previous, *from_x, *from_y)?;
            let (x1, y1) = point_in_frame(previous, *to_x, *to_y)?;
            validate_target_point(app_id, app_name, previous, x0, y0)?;
            validate_target_point(app_id, app_name, previous, x1, y1)?;
            let mut input = new_input()?;
            move_to(&mut input, x0, y0)?;
            input
                .button(Button::Left, Direction::Press)
                .map_err(input_error)?;
            let movement = move_to(&mut input, x1, y1);
            let released = input
                .button(Button::Left, Direction::Release)
                .map_err(input_error);
            movement?;
            released?;
            Ok(ActionOutcome {
                status: "delivered",
                method: "mouse_drag".to_owned(),
                detail: None,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xcap::image::Rgba;

    #[test]
    fn desktop_entry_reads_application_metadata_and_ignores_hidden_entries() {
        let root = std::env::temp_dir().join(format!(
            "turnq-linux-desktop-entry-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("sample.desktop");
        fs::write(
            &path,
            "[Desktop Entry]\nType=Application\nName=Sample App\nExec=/usr/bin/sample %U\n",
        )
        .unwrap();

        let (app, exec) = desktop_entry(&path, &root).unwrap();
        assert_eq!(app.id, "sample");
        assert_eq!(app.name, "Sample App");
        assert_eq!(exec, "/usr/bin/sample %U");

        fs::write(
            &path,
            "[Desktop Entry]\nType=Application\nName=Sample App\nHidden=true\n",
        )
        .unwrap();
        assert!(desktop_entry(&path, &root).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn crop_image_allows_edge_pixels_and_rejects_out_of_bounds_regions() {
        let image = RgbaImage::from_pixel(4, 4, Rgba([12, 34, 56, 255]));
        let crop = crop_image(&image, 3, 3, 1, 1).unwrap();
        assert_eq!((crop.width(), crop.height()), (1, 1));
        assert_eq!(crop.get_pixel(0, 0), &Rgba([12, 34, 56, 255]));
        assert!(crop_image(&image, 3, 3, 2, 1).is_err());
    }
}
