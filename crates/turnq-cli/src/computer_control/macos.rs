//! Native macOS backend for TurnQ Computer Control.
//!
//! Uses direct FFI to CoreFoundation, ApplicationServices (AXUIElement), CoreGraphics
//! (CGEvent, CGWindowList, CGBitmapContext), and ImageIO (CGImageSource/Destination)
//! so `turnq` ships as a single self-contained Rust binary with zero external helpers.

#![cfg(target_os = "macos")]

use super::keys::{KeyCombo, Modifier};
use super::platform::{
    ActionOutcome, AppRecord, CapturedImage, ComputerAction, ComputerError, CoordinateFrame,
    ImageBudget, MouseButton, Observation, PermissionsStatus, RawCapture, ScrollDirection,
    StatusReport, Target,
};
use super::tree::{build_tree, match_action_name, IndexRegistry, NodeSnapshot, Rect};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::ptr;
use std::thread;
use std::time::{Duration, Instant};

// ============================================================================
// CoreFoundation / ApplicationServices / CoreGraphics / ImageIO FFI bindings
// ============================================================================

type CFTypeRef = *const c_void;
type CFAllocatorRef = *const c_void;
type CFStringRef = *const c_void;
type CFArrayRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFDataRef = *const c_void;
type CFMutableDataRef = *mut c_void;
type CFBooleanRef = *const c_void;
type CFNumberRef = *const c_void;
type CFIndex = isize;
type CFTypeID = usize;

type AXUIElementRef = *const c_void;
type AXValueRef = *const c_void;
type AXError = i32;

type CGImageRef = *const c_void;
type CGColorSpaceRef = *const c_void;
type CGContextRef = *mut c_void;
type CGEventRef = *mut c_void;
type CGEventSourceRef = *const c_void;
type CGImageSourceRef = *const c_void;
type CGImageDestinationRef = *mut c_void;
type CGKeyCode = u16;
type CGEventFlags = u64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const K_CF_NUMBER_SINT32_TYPE: i32 = 3;
const K_CF_NUMBER_SINT64_TYPE: i32 = 4;
const K_CF_NUMBER_FLOAT64_TYPE: i32 = 6;

const K_AX_ERROR_SUCCESS: AXError = 0;
const K_AX_VALUE_TYPE_CG_POINT: u32 = 1;
const K_AX_VALUE_TYPE_CG_SIZE: u32 = 2;
const K_AX_VALUE_TYPE_AX_ERROR: u32 = 5;

const K_CG_WINDOW_LIST_OPTION_ALL: u32 = 0;
const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;
const MAX_LOSSLESS_PNG_BYTES: usize = 850 * 1024;

const K_CG_EVENT_LEFT_MOUSE_DOWN: u32 = 1;
const K_CG_EVENT_LEFT_MOUSE_UP: u32 = 2;
const K_CG_EVENT_RIGHT_MOUSE_DOWN: u32 = 3;
const K_CG_EVENT_RIGHT_MOUSE_UP: u32 = 4;
const K_CG_EVENT_MOUSE_MOVED: u32 = 5;
const K_CG_EVENT_LEFT_MOUSE_DRAGGED: u32 = 6;
const K_CG_EVENT_OTHER_MOUSE_DOWN: u32 = 25;
const K_CG_EVENT_OTHER_MOUSE_UP: u32 = 26;

const K_CG_MOUSE_BUTTON_LEFT: u32 = 0;
const K_CG_MOUSE_BUTTON_RIGHT: u32 = 1;
const K_CG_MOUSE_BUTTON_CENTER: u32 = 2;
const K_CG_MOUSE_EVENT_CLICK_STATE: u32 = 1;

const K_CG_EVENT_FLAG_MASK_SHIFT: CGEventFlags = 0x0002_0000;
const K_CG_EVENT_FLAG_MASK_CONTROL: CGEventFlags = 0x0004_0000;
const K_CG_EVENT_FLAG_MASK_ALTERNATE: CGEventFlags = 0x0008_0000;
const K_CG_EVENT_FLAG_MASK_COMMAND: CGEventFlags = 0x0010_0000;

const K_CG_HID_EVENT_TAP: u32 = 0;
const K_CG_SCROLL_EVENT_UNIT_PIXEL: u32 = 0;

const K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST: u32 = 1;
const K_CG_INTERPOLATION_HIGH: i32 = 3;

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    static kCFBooleanTrue: CFBooleanRef;
    static kCFTypeArrayCallBacks: c_void;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;

    fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    fn CFRelease(cf: CFTypeRef);
    fn CFEqual(cf1: CFTypeRef, cf2: CFTypeRef) -> u8;
    fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
    fn CFNullGetTypeID() -> CFTypeID;

    fn CFStringGetTypeID() -> CFTypeID;
    fn CFStringCreateWithBytes(
        alloc: CFAllocatorRef,
        bytes: *const u8,
        num_bytes: CFIndex,
        encoding: u32,
        is_external_representation: u8,
    ) -> CFStringRef;
    fn CFStringGetLength(the_string: CFStringRef) -> CFIndex;
    fn CFStringGetMaximumSizeForEncoding(length: CFIndex, encoding: u32) -> CFIndex;
    fn CFStringGetCString(
        the_string: CFStringRef,
        buffer: *mut c_char,
        buffer_size: CFIndex,
        encoding: u32,
    ) -> u8;

    fn CFArrayGetTypeID() -> CFTypeID;
    fn CFArrayCreate(
        allocator: CFAllocatorRef,
        values: *const *const c_void,
        num_values: CFIndex,
        callbacks: *const c_void,
    ) -> CFArrayRef;
    fn CFArrayGetCount(the_array: CFArrayRef) -> CFIndex;
    fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: CFIndex) -> CFTypeRef;

    fn CFBooleanGetTypeID() -> CFTypeID;
    fn CFBooleanGetValue(boolean: CFBooleanRef) -> u8;

    fn CFNumberGetTypeID() -> CFTypeID;
    fn CFNumberCreate(
        allocator: CFAllocatorRef,
        the_type: i32,
        value_ptr: *const c_void,
    ) -> CFNumberRef;
    fn CFNumberGetValue(number: CFNumberRef, the_type: i32, value_ptr: *mut c_void) -> u8;

    fn CFDictionaryGetTypeID() -> CFTypeID;
    fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef;
    fn CFDictionaryCreate(
        allocator: CFAllocatorRef,
        keys: *const CFTypeRef,
        values: *const CFTypeRef,
        num_values: CFIndex,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFDictionaryRef;

    fn CFDataCreate(allocator: CFAllocatorRef, bytes: *const u8, length: CFIndex) -> CFDataRef;
    fn CFDataCreateMutable(allocator: CFAllocatorRef, capacity: CFIndex) -> CFMutableDataRef;
    fn CFDataGetBytePtr(the_data: CFDataRef) -> *const u8;
    fn CFDataGetLength(the_data: CFDataRef) -> CFIndex;

    fn CFPropertyListCreateWithData(
        allocator: CFAllocatorRef,
        data: CFDataRef,
        options: usize,
        format: *mut usize,
        error: *mut CFTypeRef,
    ) -> CFTypeRef;
}

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> u8;
    fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> u8;
    fn AXUIElementCreateApplication(pid: i32) -> AXUIElementRef;
    fn AXUIElementSetMessagingTimeout(element: AXUIElementRef, timeout_in_seconds: f32) -> AXError;
    fn AXUIElementCopyAttributeValue(
        element: AXUIElementRef,
        attribute: CFStringRef,
        value: *mut CFTypeRef,
    ) -> AXError;
    fn AXUIElementCopyMultipleAttributeValues(
        element: AXUIElementRef,
        attributes: CFArrayRef,
        options: u32,
        values: *mut CFArrayRef,
    ) -> AXError;
    fn AXUIElementSetAttributeValue(
        element: AXUIElementRef,
        attribute: CFStringRef,
        value: CFTypeRef,
    ) -> AXError;
    fn AXUIElementIsAttributeSettable(
        element: AXUIElementRef,
        attribute: CFStringRef,
        settable: *mut u8,
    ) -> AXError;
    fn AXUIElementCopyActionNames(element: AXUIElementRef, names: *mut CFArrayRef) -> AXError;
    fn AXUIElementPerformAction(element: AXUIElementRef, action: CFStringRef) -> AXError;
    fn AXValueGetTypeID() -> CFTypeID;
    fn AXValueGetType(value: AXValueRef) -> u32;
    fn AXValueGetValue(value: AXValueRef, the_type: u32, value_ptr: *mut c_void) -> u8;
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGPreflightScreenCaptureAccess() -> u8;
    fn CGRequestScreenCaptureAccess() -> u8;
    fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> CFArrayRef;

    fn CGEventSourceCreate(state_id: i32) -> CGEventSourceRef;
    fn CGEventCreateMouseEvent(
        source: CGEventSourceRef,
        mouse_type: u32,
        mouse_cursor_position: CGPoint,
        mouse_button: u32,
    ) -> CGEventRef;
    fn CGEventCreateKeyboardEvent(
        source: CGEventSourceRef,
        virtual_key: CGKeyCode,
        key_down: bool,
    ) -> CGEventRef;
    fn CGEventCreateScrollWheelEvent2(
        source: CGEventSourceRef,
        units: u32,
        wheel_count: u32,
        wheel1: i32,
        wheel2: i32,
        wheel3: i32,
    ) -> CGEventRef;
    fn CGEventSetFlags(event: CGEventRef, flags: CGEventFlags);
    fn CGEventSetIntegerValueField(event: CGEventRef, field: u32, value: i64);
    fn CGEventKeyboardSetUnicodeString(
        event: CGEventRef,
        string_length: usize,
        unicode_string: *const u16,
    );
    fn CGEventPost(tap: u32, event: CGEventRef);

    fn CGImageGetWidth(image: CGImageRef) -> usize;
    fn CGImageGetHeight(image: CGImageRef) -> usize;
    fn CGImageCreateWithImageInRect(image: CGImageRef, rect: CGRect) -> CGImageRef;
    fn CGColorSpaceCreateDeviceRGB() -> CGColorSpaceRef;
    fn CGBitmapContextCreate(
        data: *mut c_void,
        width: usize,
        height: usize,
        bits_per_component: usize,
        bytes_per_row: usize,
        space: CGColorSpaceRef,
        bitmap_info: u32,
    ) -> CGContextRef;
    fn CGContextSetInterpolationQuality(c: CGContextRef, quality: i32);
    fn CGContextDrawImage(c: CGContextRef, rect: CGRect, image: CGImageRef);
    fn CGBitmapContextCreateImage(context: CGContextRef) -> CGImageRef;
}

#[link(name = "ImageIO", kind = "framework")]
extern "C" {
    fn CGImageSourceCreateWithData(data: CFDataRef, options: CFDictionaryRef) -> CGImageSourceRef;
    fn CGImageSourceCreateImageAtIndex(
        isrc: CGImageSourceRef,
        index: usize,
        options: CFDictionaryRef,
    ) -> CGImageRef;
    fn CGImageDestinationCreateWithData(
        data: CFMutableDataRef,
        type_: CFStringRef,
        count: usize,
        options: CFDictionaryRef,
    ) -> CGImageDestinationRef;
    fn CGImageDestinationAddImage(
        idst: CGImageDestinationRef,
        image: CGImageRef,
        properties: CFDictionaryRef,
    );
    fn CGImageDestinationFinalize(idst: CGImageDestinationRef) -> bool;
}

extern "C" {
    fn proc_pidpath(pid: c_int, buffer: *mut c_void, buffersize: u32) -> c_int;
}

// ============================================================================
// Safe RAII wrappers for CoreFoundation & AX objects
// ============================================================================

pub(crate) struct CfRef(CFTypeRef);

// CoreFoundation retain/release is atomic and AXUIElement IPC handles are safe to send/share.
unsafe impl Send for CfRef {}
unsafe impl Sync for CfRef {}

impl CfRef {
    unsafe fn from_owned(ptr: CFTypeRef) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(Self(ptr))
        }
    }

    unsafe fn from_borrowed(ptr: CFTypeRef) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            CFRetain(ptr);
            Some(Self(ptr))
        }
    }

    fn as_ptr(&self) -> CFTypeRef {
        self.0
    }
}

impl Clone for CfRef {
    fn clone(&self) -> Self {
        unsafe {
            CFRetain(self.0);
        }
        Self(self.0)
    }
}

impl Drop for CfRef {
    fn drop(&mut self) {
        unsafe {
            CFRelease(self.0);
        }
    }
}

pub(crate) struct MacHandles {
    pub(crate) pid: i32,
    pub(crate) elements: Vec<CfRef>,
}

fn cf_string(text: &str) -> CfRef {
    unsafe {
        let ptr = CFStringCreateWithBytes(
            ptr::null(),
            text.as_ptr(),
            text.len() as CFIndex,
            K_CF_STRING_ENCODING_UTF8,
            0,
        );
        CfRef::from_owned(ptr).expect("CFStringCreateWithBytes failed")
    }
}

unsafe fn cf_to_string(value: CFTypeRef) -> Option<String> {
    if value.is_null() || CFGetTypeID(value) != CFStringGetTypeID() {
        return None;
    }
    let len = CFStringGetLength(value);
    let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
    let mut buf = vec![0u8; max_size.max(1) as usize];
    if CFStringGetCString(
        value,
        buf.as_mut_ptr() as *mut c_char,
        buf.len() as CFIndex,
        K_CF_STRING_ENCODING_UTF8,
    ) == 0
    {
        return None;
    }
    let cstr = CStr::from_ptr(buf.as_ptr() as *const c_char);
    cstr.to_str().ok().map(ToOwned::to_owned)
}

unsafe fn cf_to_bool(value: CFTypeRef) -> Option<bool> {
    if value.is_null() || CFGetTypeID(value) != CFBooleanGetTypeID() {
        return None;
    }
    Some(CFBooleanGetValue(value) != 0)
}

unsafe fn cf_to_i64(value: CFTypeRef) -> Option<i64> {
    if value.is_null() || CFGetTypeID(value) != CFNumberGetTypeID() {
        return None;
    }
    let mut out: i64 = 0;
    if CFNumberGetValue(
        value,
        K_CF_NUMBER_SINT64_TYPE,
        (&mut out as *mut i64).cast(),
    ) != 0
    {
        return Some(out);
    }
    let mut out32: i32 = 0;
    if CFNumberGetValue(
        value,
        K_CF_NUMBER_SINT32_TYPE,
        (&mut out32 as *mut i32).cast(),
    ) != 0
    {
        return Some(i64::from(out32));
    }
    None
}

unsafe fn cf_to_f64(value: CFTypeRef) -> Option<f64> {
    if value.is_null() || CFGetTypeID(value) != CFNumberGetTypeID() {
        return None;
    }
    let mut out: f64 = 0.0;
    if CFNumberGetValue(
        value,
        K_CF_NUMBER_FLOAT64_TYPE,
        (&mut out as *mut f64).cast(),
    ) != 0
    {
        return Some(out);
    }
    cf_to_i64(value).map(|v| v as f64)
}

unsafe fn cf_to_value_string(value: CFTypeRef) -> Option<String> {
    if let Some(s) = cf_to_string(value) {
        return Some(s);
    }
    if let Some(b) = cf_to_bool(value) {
        return Some(if b { "1" } else { "0" }.to_owned());
    }
    if let Some(i) = cf_to_i64(value) {
        return Some(i.to_string());
    }
    if let Some(f) = cf_to_f64(value) {
        return Some(format!("{f}"));
    }
    None
}

unsafe fn ax_value_point(value: CFTypeRef) -> Option<CGPoint> {
    if value.is_null() || CFGetTypeID(value) != AXValueGetTypeID() {
        return None;
    }
    let mut pt = CGPoint::default();
    if AXValueGetValue(
        value,
        K_AX_VALUE_TYPE_CG_POINT,
        (&mut pt as *mut CGPoint).cast(),
    ) != 0
    {
        Some(pt)
    } else {
        None
    }
}

unsafe fn ax_value_size(value: CFTypeRef) -> Option<CGSize> {
    if value.is_null() || CFGetTypeID(value) != AXValueGetTypeID() {
        return None;
    }
    let mut sz = CGSize::default();
    if AXValueGetValue(
        value,
        K_AX_VALUE_TYPE_CG_SIZE,
        (&mut sz as *mut CGSize).cast(),
    ) != 0
    {
        Some(sz)
    } else {
        None
    }
}

unsafe fn ax_copy_attr(element: AXUIElementRef, attr: &str) -> Option<CfRef> {
    let key = cf_string(attr);
    let mut out: CFTypeRef = ptr::null();
    if AXUIElementCopyAttributeValue(element, key.as_ptr(), &mut out) == K_AX_ERROR_SUCCESS {
        CfRef::from_owned(out)
    } else {
        None
    }
}

unsafe fn ax_frame(element: AXUIElementRef) -> Option<Rect> {
    let pos = ax_copy_attr(element, "AXPosition")?;
    let size = ax_copy_attr(element, "AXSize")?;
    let p = ax_value_point(pos.as_ptr())?;
    let s = ax_value_size(size.as_ptr())?;
    if s.width > 0.0 && s.height > 0.0 {
        Some(Rect {
            x: p.x,
            y: p.y,
            width: s.width,
            height: s.height,
        })
    } else {
        None
    }
}

unsafe fn ax_actions(element: AXUIElementRef) -> Vec<String> {
    let mut names: CFArrayRef = ptr::null();
    if AXUIElementCopyActionNames(element, &mut names) != K_AX_ERROR_SUCCESS || names.is_null() {
        return Vec::new();
    }
    let Some(arr) = CfRef::from_owned(names) else {
        return Vec::new();
    };
    let count = CFArrayGetCount(arr.as_ptr());
    let mut out = Vec::with_capacity(count.max(0) as usize);
    for i in 0..count {
        let item = CFArrayGetValueAtIndex(arr.as_ptr(), i);
        if let Some(s) = cf_to_string(item) {
            out.push(s);
        }
    }
    out
}

// ============================================================================
// Status & Permissions
// ============================================================================

pub(crate) fn status(open_settings: Option<&str>) -> StatusReport {
    let accessibility = unsafe { AXIsProcessTrusted() != 0 };
    let screen_recording = unsafe { CGPreflightScreenCaptureAccess() != 0 };

    let mut limitations = Vec::new();
    if !accessibility {
        limitations.push(
            "Accessibility permission is missing. Grant Accessibility access to your terminal app in System Settings -> Privacy & Security -> Accessibility."
                .to_owned(),
        );
    }
    if !screen_recording {
        limitations.push(
            "Screen Recording permission is missing. Grant Screen Recording access to your terminal app in System Settings -> Privacy & Security -> Screen & System Audio Recording."
                .to_owned(),
        );
    }

    let settings_opened = match open_settings {
        Some("accessibility") if !accessibility => Some(open_privacy_pane("Privacy_Accessibility")),
        Some("screen_recording") if !screen_recording => {
            Some(open_privacy_pane("Privacy_ScreenCapture"))
        }
        _ => None,
    };

    StatusReport {
        platform: "darwin",
        ready: accessibility,
        permissions: PermissionsStatus {
            accessibility,
            screen_recording,
        },
        limitations,
        settings_opened,
    }
}

/// Trigger native macOS TCC permission dialogs only for permissions that are currently missing.
/// Intended exclusively for explicit user opt-in (`/computer on`), never at startup.
pub(crate) fn request_missing_permissions() -> (bool, bool) {
    let mut prompted_ax = false;
    let mut prompted_sr = false;
    unsafe {
        if AXIsProcessTrusted() == 0 {
            let key = cf_string("AXTrustedCheckOptionPrompt");
            let keys = [key.as_ptr()];
            let vals = [kCFBooleanTrue];
            if let Some(opts) = CfRef::from_owned(CFDictionaryCreate(
                ptr::null(),
                keys.as_ptr(),
                vals.as_ptr(),
                1,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            )) {
                let _ = AXIsProcessTrustedWithOptions(opts.as_ptr());
                prompted_ax = true;
            }
        }
        if CGPreflightScreenCaptureAccess() == 0 {
            let _ = CGRequestScreenCaptureAccess();
            prompted_sr = true;
        }
    }
    (prompted_ax, prompted_sr)
}

fn open_privacy_pane(pane: &str) -> bool {
    let url = format!("x-apple.systempreferences:com.apple.preference.security?{pane}");
    Command::new("/usr/bin/open")
        .arg(&url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

// ============================================================================
// App Discovery & Launching
// ============================================================================

fn read_bundle_info(bundle_dir: &Path) -> Option<(String, String)> {
    let plist_path = bundle_dir.join("Contents/Info.plist");
    let bytes = fs::read(&plist_path).ok()?;
    unsafe {
        let data = CfRef::from_owned(CFDataCreate(
            ptr::null(),
            bytes.as_ptr(),
            bytes.len() as CFIndex,
        ))?;
        let mut err: CFTypeRef = ptr::null();
        let plist = CfRef::from_owned(CFPropertyListCreateWithData(
            ptr::null(),
            data.as_ptr(),
            0,
            ptr::null_mut(),
            &mut err,
        ))?;
        if !err.is_null() {
            CFRelease(err);
        }
        if CFGetTypeID(plist.as_ptr()) != CFDictionaryGetTypeID() {
            return None;
        }
        let dict_str = |key: &str| -> Option<String> {
            let k = cf_string(key);
            let v = CFDictionaryGetValue(plist.as_ptr(), k.as_ptr());
            cf_to_string(v).filter(|s| !s.trim().is_empty())
        };
        let bundle_id = dict_str("CFBundleIdentifier")?;
        let fallback_name = bundle_dir
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.strip_suffix(".app").unwrap_or(n).to_owned())
            .unwrap_or_else(|| bundle_id.clone());
        let display_name = dict_str("CFBundleDisplayName")
            .or_else(|| dict_str("CFBundleName"))
            .unwrap_or(fallback_name);
        Some((bundle_id, display_name))
    }
}

fn pid_to_app_bundle(pid: i32) -> Option<PathBuf> {
    let mut buf = [0u8; 4096];
    let len = unsafe { proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if len <= 0 {
        return None;
    }
    let path_str = std::str::from_utf8(&buf[..len as usize]).ok()?;
    // Skip helper XPC services, extensions, and embedded frameworks inside apps.
    if path_str.contains(".appex/")
        || path_str.contains("/Contents/Frameworks/")
        || path_str.contains("/Contents/XPCServices/")
        || path_str.contains("/Contents/Helpers/")
    {
        return None;
    }
    let marker = ".app/Contents/MacOS/";
    let idx = path_str.find(marker)?;
    Some(PathBuf::from(&path_str[..idx + 4]))
}

fn running_app_entries() -> Vec<(i32, AppRecord)> {
    let output = match Command::new("/bin/ps")
        .args(["-ax", "-o", "pid="])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut found = Vec::new();
    let mut seen_ids = BTreeSet::new();
    for line in text.lines() {
        let Ok(pid) = line.trim().parse::<i32>() else {
            continue;
        };
        if pid <= 0 {
            continue;
        }
        let Some(bundle) = pid_to_app_bundle(pid) else {
            continue;
        };
        let Some((id, name)) = read_bundle_info(&bundle) else {
            continue;
        };
        if !seen_ids.insert(id.to_ascii_lowercase()) {
            continue;
        }
        found.push((
            pid,
            AppRecord {
                id,
                name,
                path: Some(bundle.to_string_lossy().into_owned()),
                running: true,
            },
        ));
    }
    found
}

pub(crate) fn scan_apps() -> Vec<AppRecord> {
    let mut by_id: BTreeMap<String, AppRecord> = BTreeMap::new();
    for (_, rec) in running_app_entries() {
        by_id.insert(rec.id.to_ascii_lowercase(), rec);
    }

    let mut dirs = vec![
        PathBuf::from("/Applications"),
        PathBuf::from("/Applications/Utilities"),
        PathBuf::from("/System/Applications"),
        PathBuf::from("/System/Applications/Utilities"),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join("Applications"));
    }

    for dir in dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("app") {
                continue;
            }
            let Some((id, name)) = read_bundle_info(&path) else {
                continue;
            };
            by_id.entry(id.to_ascii_lowercase()).or_insert(AppRecord {
                id,
                name,
                path: Some(path.to_string_lossy().into_owned()),
                running: false,
            });
        }
    }

    let mut list: Vec<AppRecord> = by_id.into_values().collect();
    list.sort_by(|a, b| {
        b.running.cmp(&a.running).then_with(|| {
            a.name
                .to_ascii_lowercase()
                .cmp(&b.name.to_ascii_lowercase())
        })
    });
    list
}

fn find_running_pid(bundle_id: &str) -> Option<i32> {
    let wanted = bundle_id.to_ascii_lowercase();
    running_app_entries()
        .into_iter()
        .find(|(_, rec)| rec.id.to_ascii_lowercase() == wanted)
        .map(|(pid, _)| pid)
}

fn ensure_running_pid(bundle_id: &str) -> Result<i32, ComputerError> {
    if let Some(pid) = find_running_pid(bundle_id) {
        return Ok(pid);
    }
    let launched = Command::new("/usr/bin/open")
        .args(["-g", "-b", bundle_id])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !launched {
        return Err(ComputerError::new(
            "app_launch_failed",
            format!("Could not launch application \"{bundle_id}\"."),
        ));
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Some(pid) = find_running_pid(bundle_id) {
            thread::sleep(Duration::from_millis(250));
            return Ok(pid);
        }
        thread::sleep(Duration::from_millis(100));
    }
    Err(ComputerError::new(
        "app_launch_timeout",
        format!("Application \"{bundle_id}\" did not finish starting in time."),
    ))
}

fn activate_app(bundle_id: &str, pid: i32) {
    let app_el = unsafe { CfRef::from_owned(AXUIElementCreateApplication(pid)) };
    if let Some(ref el) = app_el {
        unsafe {
            AXUIElementSetMessagingTimeout(el.as_ptr(), 1.0);
            let key = cf_string("AXFrontmost");
            let _ = AXUIElementSetAttributeValue(el.as_ptr(), key.as_ptr(), kCFBooleanTrue);
        }
    }
    let _ = Command::new("/usr/bin/open")
        .args(["-b", bundle_id])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    // Wait until macOS actually gives the target app frontmost keyboard focus
    // (up to 600ms) so keys/clicks never land in TurnQ's terminal instead.
    let deadline = Instant::now() + Duration::from_millis(600);
    while Instant::now() < deadline {
        if let Some(ref el) = app_el {
            if unsafe { is_app_frontmost(el.as_ptr()) } {
                thread::sleep(Duration::from_millis(40));
                return;
            }
        }
        thread::sleep(Duration::from_millis(25));
    }
    thread::sleep(Duration::from_millis(40));
}

// ============================================================================
// Accessibility Tree Reader
// ============================================================================

const AX_MAX_NODES: usize = 4000;
const AX_PAGE_NODES: usize = 3500;
const AX_MAX_DEPTH: usize = 64;
const AX_TREE_LIMIT: usize = 1200;

struct AxReader {
    elements: Vec<CfRef>,
    batch_keys: CfRef,
    batch_len: usize,
}

impl AxReader {
    fn new() -> Self {
        let names = [
            "AXRole",
            "AXSubrole",
            "AXChildren",
            "AXRoleDescription",
            "AXTitle",
            "AXDescription",
            "AXPlaceholderValue",
            "AXIdentifier",
            "AXEnabled",
            "AXFocused",
            "AXSelected",
            "AXExpanded",
            "AXPosition",
            "AXSize",
        ];
        let cf_strings: Vec<CfRef> = names.iter().map(|n| cf_string(n)).collect();
        let raw_ptrs: Vec<CFTypeRef> = cf_strings.iter().map(CfRef::as_ptr).collect();
        let batch_keys = unsafe {
            let arr = CFArrayCreate(
                ptr::null(),
                raw_ptrs.as_ptr(),
                raw_ptrs.len() as CFIndex,
                &kCFTypeArrayCallBacks,
            );
            CfRef::from_owned(arr).expect("CFArrayCreate failed")
        };
        Self {
            elements: Vec::new(),
            batch_keys,
            batch_len: names.len(),
        }
    }

    fn cap(on_page: bool) -> usize {
        if on_page {
            AX_PAGE_NODES
        } else {
            AX_MAX_NODES
        }
    }

    unsafe fn batch_attrs(&self, element: AXUIElementRef) -> Vec<Option<CfRef>> {
        let mut values: CFArrayRef = ptr::null();
        let rc = AXUIElementCopyMultipleAttributeValues(
            element,
            self.batch_keys.as_ptr(),
            0,
            &mut values,
        );
        if rc != K_AX_ERROR_SUCCESS || values.is_null() {
            return (0..self.batch_len).map(|_| None).collect();
        }
        let Some(arr) = CfRef::from_owned(values) else {
            return (0..self.batch_len).map(|_| None).collect();
        };
        let count = CFArrayGetCount(arr.as_ptr()) as usize;
        if count != self.batch_len {
            return (0..self.batch_len).map(|_| None).collect();
        }
        let ax_val_tid = AXValueGetTypeID();
        let null_tid = CFNullGetTypeID();
        let mut out = Vec::with_capacity(self.batch_len);
        for i in 0..self.batch_len {
            let item = CFArrayGetValueAtIndex(arr.as_ptr(), i as CFIndex);
            if item.is_null() {
                out.push(None);
                continue;
            }
            let tid = CFGetTypeID(item);
            if tid == null_tid
                || (tid == ax_val_tid && AXValueGetType(item) == K_AX_VALUE_TYPE_AX_ERROR)
            {
                out.push(None);
            } else {
                out.push(CfRef::from_borrowed(item));
            }
        }
        out
    }

    unsafe fn read(&mut self, element: &CfRef, depth: usize, on_page: bool) -> NodeSnapshot {
        let handle = self.elements.len();
        self.elements.push(element.clone());

        let found = self.batch_attrs(element.as_ptr());
        let role = found[0]
            .as_ref()
            .and_then(|v| cf_to_string(v.as_ptr()))
            .unwrap_or_else(|| "AXUnknown".to_owned());
        let subrole = found[1].as_ref().and_then(|v| cf_to_string(v.as_ptr()));
        let secure = subrole.as_deref() == Some("AXSecureTextField");

        let mut children = Vec::new();
        if depth < AX_MAX_DEPTH {
            if let Some(kids_ref) = &found[2] {
                if CFGetTypeID(kids_ref.as_ptr()) == CFArrayGetTypeID() {
                    let inside = on_page || role == "AXWebArea";
                    let count = CFArrayGetCount(kids_ref.as_ptr());
                    for i in 0..count {
                        if self.elements.len() >= Self::cap(inside) {
                            break;
                        }
                        let kid_ptr = CFArrayGetValueAtIndex(kids_ref.as_ptr(), i);
                        if let Some(kid) = CfRef::from_borrowed(kid_ptr) {
                            children.push(self.read(&kid, depth + 1, inside));
                        }
                    }
                }
            }
        }

        let frame = match (&found[12], &found[13]) {
            (Some(pos), Some(sz)) => {
                match (ax_value_point(pos.as_ptr()), ax_value_size(sz.as_ptr())) {
                    (Some(p), Some(s)) if s.width > 0.0 && s.height > 0.0 => Some(Rect {
                        x: p.x,
                        y: p.y,
                        width: s.width,
                        height: s.height,
                    }),
                    _ => None,
                }
            }
            _ => None,
        };

        // Never read password field values.
        let value = if secure {
            None
        } else {
            ax_copy_attr(element.as_ptr(), "AXValue").and_then(|v| cf_to_value_string(v.as_ptr()))
        };

        NodeSnapshot {
            role,
            role_description: found[3].as_ref().and_then(|v| cf_to_string(v.as_ptr())),
            title: found[4].as_ref().and_then(|v| cf_to_string(v.as_ptr())),
            description: found[5].as_ref().and_then(|v| cf_to_string(v.as_ptr())),
            placeholder: found[6].as_ref().and_then(|v| cf_to_string(v.as_ptr())),
            identifier: found[7].as_ref().and_then(|v| cf_to_string(v.as_ptr())),
            value,
            secure,
            enabled: found[8]
                .as_ref()
                .and_then(|v| cf_to_bool(v.as_ptr()))
                .unwrap_or(true),
            focused: found[9]
                .as_ref()
                .and_then(|v| cf_to_bool(v.as_ptr()))
                .unwrap_or(false),
            selected: found[10]
                .as_ref()
                .and_then(|v| cf_to_bool(v.as_ptr()))
                .unwrap_or(false),
            expanded: found[11].as_ref().and_then(|v| cf_to_bool(v.as_ptr())),
            actions: ax_actions(element.as_ptr()),
            handle,
            children,
            frame,
        }
    }

    unsafe fn stray_focus(
        &mut self,
        app: AXUIElementRef,
        window: AXUIElementRef,
    ) -> Option<NodeSnapshot> {
        let focused = ax_copy_attr(app, "AXFocusedUIElement")?;
        if self
            .elements
            .iter()
            .any(|existing| CFEqual(existing.as_ptr(), focused.as_ptr()) != 0)
        {
            return None;
        }
        if let Some(owner) = ax_copy_attr(focused.as_ptr(), "AXWindow") {
            if CFEqual(owner.as_ptr(), window) == 0 {
                return None;
            }
        }
        Some(self.read(&focused, AX_MAX_DEPTH, false))
    }
}

unsafe fn target_window(app: AXUIElementRef) -> Option<CfRef> {
    let focused = ax_copy_attr(app, "AXFocusedWindow");
    let main = ax_copy_attr(app, "AXMainWindow");
    if let Some(foc) = focused {
        // Avoid locking onto tiny transient popovers/tooltips when a real main window exists.
        let foc_tiny = ax_frame(foc.as_ptr()).is_some_and(|r| r.width < 160.0 || r.height < 100.0);
        if foc_tiny {
            if let Some(m) = main {
                if ax_frame(m.as_ptr()).is_some_and(|r| r.width >= 160.0 && r.height >= 100.0) {
                    return Some(m);
                }
            }
        }
        return Some(foc);
    }
    if let Some(main) = main {
        return Some(main);
    }
    let windows = ax_copy_attr(app, "AXWindows")?;
    if CFGetTypeID(windows.as_ptr()) != CFArrayGetTypeID() {
        return None;
    }
    let count = CFArrayGetCount(windows.as_ptr());
    if count == 0 {
        return None;
    }
    // Prefer the largest window when neither AXFocusedWindow nor AXMainWindow is reported.
    let mut best: Option<(f64, CfRef)> = None;
    for i in 0..count {
        if let Some(win) = CfRef::from_borrowed(CFArrayGetValueAtIndex(windows.as_ptr(), i)) {
            let area = ax_frame(win.as_ptr()).map_or(0.0, |r| r.width * r.height);
            if best.as_ref().is_none_or(|(best_area, _)| area > *best_area) {
                best = Some((area, win));
            }
        }
    }
    best.map(|(_, win)| win)
}

unsafe fn enable_enhanced_accessibility(app: AXUIElementRef) {
    // Chrome/Chromium read AXEnhancedUserInterface; Electron apps read AXManualAccessibility.
    // Best-effort: native Cocoa apps ignore these attributes harmlessly.
    for attr in ["AXEnhancedUserInterface", "AXManualAccessibility"] {
        let key = cf_string(attr);
        let _ = AXUIElementSetAttributeValue(app, key.as_ptr(), kCFBooleanTrue);
    }
}

unsafe fn is_app_frontmost(app: AXUIElementRef) -> bool {
    ax_copy_attr(app, "AXFrontmost")
        .and_then(|v| cf_to_bool(v.as_ptr()))
        .unwrap_or(false)
}

// ============================================================================
// Window Matching & Screenshot Capture / Resize / Zoom
// ============================================================================

struct CgWindowInfo {
    id: u32,
    pid: i32,
    layer: i64,
    bounds: Rect,
    title: Option<String>,
}

fn list_cg_windows(on_screen_only: bool) -> Vec<CgWindowInfo> {
    unsafe {
        let opts = if on_screen_only {
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS
        } else {
            K_CG_WINDOW_LIST_OPTION_ALL | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS
        };
        let raw = CGWindowListCopyWindowInfo(opts, 0);
        let Some(arr) = CfRef::from_owned(raw) else {
            return Vec::new();
        };
        let count = CFArrayGetCount(arr.as_ptr());
        let k_pid = cf_string("kCGWindowOwnerPID");
        let k_num = cf_string("kCGWindowNumber");
        let k_layer = cf_string("kCGWindowLayer");
        let k_name = cf_string("kCGWindowName");
        let k_bounds = cf_string("kCGWindowBounds");
        let k_x = cf_string("X");
        let k_y = cf_string("Y");
        let k_w = cf_string("Width");
        let k_h = cf_string("Height");

        let mut out = Vec::new();
        for i in 0..count {
            let dict = CFArrayGetValueAtIndex(arr.as_ptr(), i);
            if dict.is_null() || CFGetTypeID(dict) != CFDictionaryGetTypeID() {
                continue;
            }
            let Some(pid) = cf_to_i64(CFDictionaryGetValue(dict, k_pid.as_ptr())) else {
                continue;
            };
            let Some(wid) = cf_to_i64(CFDictionaryGetValue(dict, k_num.as_ptr())) else {
                continue;
            };
            let layer = cf_to_i64(CFDictionaryGetValue(dict, k_layer.as_ptr())).unwrap_or(0);
            let title =
                cf_to_string(CFDictionaryGetValue(dict, k_name.as_ptr())).filter(|s| !s.is_empty());
            let bounds_dict = CFDictionaryGetValue(dict, k_bounds.as_ptr());
            if bounds_dict.is_null() || CFGetTypeID(bounds_dict) != CFDictionaryGetTypeID() {
                continue;
            }
            let (Some(x), Some(y), Some(w), Some(h)) = (
                cf_to_f64(CFDictionaryGetValue(bounds_dict, k_x.as_ptr())),
                cf_to_f64(CFDictionaryGetValue(bounds_dict, k_y.as_ptr())),
                cf_to_f64(CFDictionaryGetValue(bounds_dict, k_w.as_ptr())),
                cf_to_f64(CFDictionaryGetValue(bounds_dict, k_h.as_ptr())),
            ) else {
                continue;
            };
            out.push(CgWindowInfo {
                id: wid as u32,
                pid: pid as i32,
                layer,
                bounds: Rect {
                    x,
                    y,
                    width: w,
                    height: h,
                },
                title,
            });
        }
        out
    }
}

fn match_window_id(pid: i32, frame: Option<Rect>, title: Option<&str>) -> Option<(u32, Rect)> {
    let min_dim = frame
        .map(|f| f.width.min(f.height).clamp(20.0, 80.0))
        .unwrap_or(80.0);
    let mut windows = list_cg_windows(true);
    let mut has_pid = windows
        .iter()
        .any(|w| w.pid == pid && w.bounds.width >= min_dim && w.bounds.height >= min_dim);
    if !has_pid {
        windows = list_cg_windows(false);
        has_pid = windows
            .iter()
            .any(|w| w.pid == pid && w.bounds.width >= 20.0 && w.bounds.height >= 20.0);
    }
    if !has_pid {
        return None;
    }
    let mut matching: Vec<&CgWindowInfo> = windows
        .iter()
        .filter(|w| w.pid == pid && w.bounds.width >= min_dim && w.bounds.height >= min_dim)
        .collect();
    if matching.is_empty() {
        matching = windows
            .iter()
            .filter(|w| w.pid == pid && w.bounds.width >= 20.0 && w.bounds.height >= 20.0)
            .collect();
    }
    if matching.is_empty() {
        return None;
    }
    if let Some(target) = frame {
        let mut close: Vec<(&CgWindowInfo, f64)> = matching
            .iter()
            .copied()
            .filter_map(|w| {
                let dx = (w.bounds.x - target.x).abs();
                let dy = (w.bounds.y - target.y).abs();
                let dw = (w.bounds.width - target.width).abs();
                let dh = (w.bounds.height - target.height).abs();
                (dx <= 24.0 && dy <= 24.0 && dw <= 24.0 && dh <= 24.0)
                    .then_some((w, dx + dy + dw + dh))
            })
            .collect();
        if !close.is_empty() {
            close.sort_by(|(wa, da), (wb, db)| {
                (wa.layer != 0)
                    .cmp(&(wb.layer != 0))
                    .then_with(|| da.total_cmp(db))
            });
            if let Some(t) = title {
                if let Some((exact, _)) = close.iter().find(|(w, _)| w.title.as_deref() == Some(t))
                {
                    return Some((exact.id, exact.bounds));
                }
            }
            return Some((close[0].0.id, close[0].0.bounds));
        }
    }
    let area = |w: &CgWindowInfo| w.bounds.width * w.bounds.height;
    if let Some(t) = title {
        let mut titled: Vec<&CgWindowInfo> = matching
            .iter()
            .copied()
            .filter(|w| w.title.as_deref() == Some(t))
            .collect();
        titled.sort_by(|a, b| {
            (a.layer != 0)
                .cmp(&(b.layer != 0))
                .then_with(|| area(b).total_cmp(&area(a)))
        });
        if let Some(best) = titled.first() {
            return Some((best.id, best.bounds));
        }
    }
    matching.sort_by(|a, b| {
        (a.layer != 0)
            .cmp(&(b.layer != 0))
            .then_with(|| area(b).total_cmp(&area(a)))
    });
    matching.first().map(|w| (w.id, w.bounds))
}

unsafe fn decode_cg_image(bytes: &[u8]) -> Option<CfRef> {
    let data = CfRef::from_owned(CFDataCreate(
        ptr::null(),
        bytes.as_ptr(),
        bytes.len() as CFIndex,
    ))?;
    let src = CfRef::from_owned(CGImageSourceCreateWithData(data.as_ptr(), ptr::null()))?;
    CfRef::from_owned(CGImageSourceCreateImageAtIndex(
        src.as_ptr(),
        0,
        ptr::null(),
    ))
}

unsafe fn resize_cg_image(image: CGImageRef, target_w: u32, target_h: u32) -> Option<CfRef> {
    let w = target_w.max(1) as usize;
    let h = target_h.max(1) as usize;
    let space = CfRef::from_owned(CGColorSpaceCreateDeviceRGB())?;
    let ctx = CGBitmapContextCreate(
        ptr::null_mut(),
        w,
        h,
        8,
        w * 4,
        space.as_ptr(),
        K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST,
    );
    if ctx.is_null() {
        return None;
    }
    let ctx_guard = CfRef::from_owned(ctx.cast())?;
    CGContextSetInterpolationQuality(ctx_guard.as_ptr().cast_mut(), K_CG_INTERPOLATION_HIGH);
    let rect = CGRect {
        origin: CGPoint { x: 0.0, y: 0.0 },
        size: CGSize {
            width: w as f64,
            height: h as f64,
        },
    };
    CGContextDrawImage(ctx_guard.as_ptr().cast_mut(), rect, image);
    CfRef::from_owned(CGBitmapContextCreateImage(ctx_guard.as_ptr().cast_mut()))
}

unsafe fn encode_jpeg(image: CGImageRef, quality: f64) -> Option<Vec<u8>> {
    let data = CfRef::from_owned(CFDataCreateMutable(ptr::null(), 0).cast())?;
    let uti = cf_string("public.jpeg");
    let dest = CfRef::from_owned(
        CGImageDestinationCreateWithData(data.as_ptr().cast_mut(), uti.as_ptr(), 1, ptr::null())
            .cast(),
    )?;
    let key = cf_string("kCGImageDestinationLossyCompressionQuality");
    let q_num = CfRef::from_owned(CFNumberCreate(
        ptr::null(),
        K_CF_NUMBER_FLOAT64_TYPE,
        (&quality as *const f64).cast(),
    ))?;
    let keys = [key.as_ptr()];
    let vals = [q_num.as_ptr()];
    let props = CfRef::from_owned(CFDictionaryCreate(
        ptr::null(),
        keys.as_ptr(),
        vals.as_ptr(),
        1,
        &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks,
    ))?;
    CGImageDestinationAddImage(dest.as_ptr().cast_mut(), image, props.as_ptr());
    if !CGImageDestinationFinalize(dest.as_ptr().cast_mut()) {
        return None;
    }
    let len = CFDataGetLength(data.as_ptr());
    if len <= 0 {
        return None;
    }
    let ptr = CFDataGetBytePtr(data.as_ptr());
    Some(std::slice::from_raw_parts(ptr, len as usize).to_vec())
}

unsafe fn encode_png(image: CGImageRef) -> Option<Vec<u8>> {
    let data = CfRef::from_owned(CFDataCreateMutable(ptr::null(), 0).cast())?;
    let uti = cf_string("public.png");
    let dest = CfRef::from_owned(
        CGImageDestinationCreateWithData(data.as_ptr().cast_mut(), uti.as_ptr(), 1, ptr::null())
            .cast(),
    )?;
    CGImageDestinationAddImage(dest.as_ptr().cast_mut(), image, ptr::null());
    if !CGImageDestinationFinalize(dest.as_ptr().cast_mut()) {
        return None;
    }
    let len = CFDataGetLength(data.as_ptr());
    if len <= 0 {
        return None;
    }
    let ptr = CFDataGetBytePtr(data.as_ptr());
    Some(std::slice::from_raw_parts(ptr, len as usize).to_vec())
}

/// Prefer lossless PNG for crisp small UI text when compact; fall back to high-quality JPEG
/// on photographic/video-heavy windows so payload size stays fast.
unsafe fn encode_crisp(image: CGImageRef, jpeg_quality: f64) -> Option<(&'static str, Vec<u8>)> {
    if let Some(png) = encode_png(image) {
        if png.len() <= MAX_LOSSLESS_PNG_BYTES {
            return Some(("image/png", png));
        }
    }
    encode_jpeg(image, jpeg_quality).map(|bytes| ("image/jpeg", bytes))
}

fn encode_captured_png(raw_bytes: Vec<u8>) -> Result<(CapturedImage, RawCapture), String> {
    unsafe {
        let img = decode_cg_image(&raw_bytes)
            .ok_or_else(|| "Could not decode captured screenshot image.".to_owned())?;
        let orig_w = CGImageGetWidth(img.as_ptr()) as u32;
        let orig_h = CGImageGetHeight(img.as_ptr()) as u32;
        if orig_w == 0 || orig_h == 0 {
            return Err("Captured screenshot image is empty.".to_owned());
        }
        let (fit_w, fit_h) = ImageBudget::fit(orig_w, orig_h);
        let (media_type, bytes) =
            if fit_w == orig_w && fit_h == orig_h && raw_bytes.len() <= MAX_LOSSLESS_PNG_BYTES {
                ("image/png", raw_bytes.clone())
            } else {
                let scaled = if fit_w != orig_w || fit_h != orig_h {
                    resize_cg_image(img.as_ptr(), fit_w, fit_h).unwrap_or(img)
                } else {
                    img
                };
                encode_crisp(scaled.as_ptr(), 0.92)
                    .ok_or_else(|| "Failed to encode screenshot.".to_owned())?
            };
        let raw_capture = RawCapture {
            png_bytes: raw_bytes,
            width: orig_w,
            height: orig_h,
        };
        Ok((
            CapturedImage {
                media_type,
                bytes,
                width: fit_w,
                height: fit_h,
            },
            raw_capture,
        ))
    }
}

fn run_screencapture(args: &[String]) -> Result<Vec<u8>, String> {
    let mut rand = [0u8; 6];
    let _ = getrandom::fill(&mut rand);
    let tmp = std::env::temp_dir().join(format!(
        "turnq-cu-{}-{}.png",
        std::process::id(),
        crate::hex::encode(&rand)
    ));
    let output = Command::new("/usr/sbin/screencapture")
        .args(args)
        .arg(&tmp)
        .stdin(Stdio::null())
        .output();
    let bytes = fs::read(&tmp).ok().filter(|b| !b.is_empty());
    let _ = fs::remove_file(&tmp);
    match (output, bytes) {
        (Ok(out), Some(raw)) if out.status.success() => Ok(raw),
        (Ok(out), _) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            if unsafe { CGPreflightScreenCaptureAccess() == 0 } {
                let extra = if stderr.is_empty() {
                    String::new()
                } else {
                    format!(" ({stderr})")
                };
                Err(format!(
                    "Screen Recording permission is missing; grant it in System Settings -> Privacy & Security -> Screen & System Audio Recording, then restart your terminal{extra}."
                ))
            } else if !stderr.is_empty() {
                Err(format!("Screenshot capture failed: {stderr}"))
            } else {
                Err("Screenshot capture failed (empty capture).".to_owned())
            }
        }
        (Err(err), _) => Err(format!("Could not invoke /usr/sbin/screencapture: {err}.")),
    }
}

fn capture_window_image(
    window_id: u32,
    window_bounds: Rect,
    frontmost: bool,
) -> Result<(CapturedImage, RawCapture, CoordinateFrame), String> {
    // When the target app is frontmost, capturing its screen rectangle includes
    // open menus, dropdowns, popovers, sheets, and Electron tooltips that `-l` hides.
    let mut last_err = None;
    let mut raw_bytes = None;
    if frontmost && window_bounds.width >= 20.0 && window_bounds.height >= 20.0 {
        let region = format!(
            "{},{},{},{}",
            window_bounds.x.round() as i64,
            window_bounds.y.round() as i64,
            window_bounds.width.round() as i64,
            window_bounds.height.round() as i64
        );
        let args = vec![
            "-x".to_owned(),
            "-R".to_owned(),
            region,
            "-t".to_owned(),
            "png".to_owned(),
        ];
        match run_screencapture(&args) {
            Ok(bytes) => raw_bytes = Some(bytes),
            Err(err) => last_err = Some(err),
        }
    }
    if raw_bytes.is_none() {
        let args = vec![
            "-x".to_owned(),
            "-o".to_owned(),
            "-l".to_owned(),
            window_id.to_string(),
            "-t".to_owned(),
            "png".to_owned(),
        ];
        match run_screencapture(&args) {
            Ok(bytes) => raw_bytes = Some(bytes),
            Err(err) => last_err = Some(err),
        }
    }
    let raw_bytes = raw_bytes.ok_or_else(|| {
        last_err.unwrap_or_else(|| "Window screenshot capture failed.".to_owned())
    })?;
    let (captured, raw_capture) = encode_captured_png(raw_bytes)?;
    let frame = CoordinateFrame {
        window: window_bounds,
        image_width: captured.width,
        image_height: captured.height,
    };
    Ok((captured, raw_capture, frame))
}

pub(crate) fn capture_screenshot(
    app: Option<&str>,
    display: Option<u32>,
    region: Option<[i64; 4]>,
) -> Result<(CapturedImage, RawCapture, String), ComputerError> {
    if let Some(app_name) = app.map(str::trim).filter(|s| !s.is_empty()) {
        let resolutions = super::platform::resolve_apps(&[app_name.to_owned()]);
        let rec = match resolutions.into_iter().next().map(|(_, r)| r) {
            Some(super::platform::Resolution::Resolved(rec)) => rec,
            Some(super::platform::Resolution::Ambiguous(cands)) => {
                let names: Vec<String> = cands.into_iter().take(6).map(|c| c.name).collect();
                return Err(ComputerError::new(
                    "ambiguous_app",
                    format!(
                        "App name {app_name:?} is ambiguous ({}). Pass a more specific name or omit `app` for the full screen.",
                        names.join(", ")
                    ),
                ));
            }
            _ => {
                return Err(ComputerError::new(
                    "app_not_found",
                    format!(
                        "No application matching {app_name:?}. Omit `app` to capture the full screen."
                    ),
                ));
            }
        };
        let Some(pid) = find_running_pid(&rec.id) else {
            return Err(ComputerError::new(
                "app_not_running",
                format!(
                    "{} is not running. Omit `app` to capture the full screen.",
                    rec.name
                ),
            ));
        };
        let Some((wid, bounds)) = match_window_id(pid, None, None) else {
            return Err(ComputerError::new(
                "no_window",
                format!(
                    "Could not find a visible window for {}. Omit `app` to capture the full screen.",
                    rec.name
                ),
            ));
        };
        let frontmost = unsafe {
            CfRef::from_owned(AXUIElementCreateApplication(pid))
                .is_some_and(|el| is_app_frontmost(el.as_ptr()))
        };
        let (captured, raw, _) = capture_window_image(wid, bounds, frontmost)
            .map_err(|msg| ComputerError::new("screenshot_failed", msg))?;
        return Ok((captured, raw, format!("window: {}", rec.name)));
    }

    if let Some([x, y, w, h]) = region {
        if w <= 0 || h <= 0 {
            return Err(ComputerError::new(
                "invalid_arguments",
                "region must be [x, y, width, height] with positive width and height.",
            ));
        }
        let args = vec![
            "-x".to_owned(),
            "-R".to_owned(),
            format!("{x},{y},{w},{h}"),
            "-t".to_owned(),
            "png".to_owned(),
        ];
        let raw_bytes =
            run_screencapture(&args).map_err(|msg| ComputerError::new("screenshot_failed", msg))?;
        let (captured, raw) = encode_captured_png(raw_bytes)
            .map_err(|msg| ComputerError::new("screenshot_failed", msg))?;
        return Ok((captured, raw, format!("region [{x}, {y}, {w}, {h}]")));
    }

    let mut args = vec!["-x".to_owned()];
    let target = if let Some(d) = display {
        args.push("-D".to_owned());
        args.push(d.to_string());
        format!("display {d}")
    } else {
        "screen".to_owned()
    };
    args.push("-t".to_owned());
    args.push("png".to_owned());
    let raw_bytes =
        run_screencapture(&args).map_err(|msg| ComputerError::new("screenshot_failed", msg))?;
    let (captured, raw) = encode_captured_png(raw_bytes)
        .map_err(|msg| ComputerError::new("screenshot_failed", msg))?;
    Ok((captured, raw, target))
}

/// Capture a 64x64 grayscale thumbnail of a running app's window for fast visual-stability
/// comparison (`computer_batch` `wait` with `until_stable: true`). Skips PNG/JPEG encoding.
pub(crate) fn sample_window_luma_thumb(app_id: &str) -> Option<Vec<u8>> {
    const DIM: usize = 64;
    let pid = find_running_pid(app_id)?;
    let (wid, bounds) = match_window_id(pid, None, None)?;
    let frontmost = unsafe {
        CfRef::from_owned(AXUIElementCreateApplication(pid))
            .is_some_and(|el| is_app_frontmost(el.as_ptr()))
    };
    let mut raw_bytes = None;
    if frontmost && bounds.width >= 20.0 && bounds.height >= 20.0 {
        let region = format!(
            "{},{},{},{}",
            bounds.x.round() as i64,
            bounds.y.round() as i64,
            bounds.width.round() as i64,
            bounds.height.round() as i64
        );
        let args = vec![
            "-x".to_owned(),
            "-R".to_owned(),
            region,
            "-t".to_owned(),
            "png".to_owned(),
        ];
        if let Ok(bytes) = run_screencapture(&args) {
            raw_bytes = Some(bytes);
        }
    }
    if raw_bytes.is_none() {
        let args = vec![
            "-x".to_owned(),
            "-o".to_owned(),
            "-l".to_owned(),
            wid.to_string(),
            "-t".to_owned(),
            "png".to_owned(),
        ];
        raw_bytes = run_screencapture(&args).ok();
    }
    let raw_bytes = raw_bytes?;
    unsafe {
        let img = decode_cg_image(&raw_bytes)?;
        let space = CfRef::from_owned(CGColorSpaceCreateDeviceRGB())?;
        let mut rgba = vec![0u8; DIM * DIM * 4];
        let ctx = CGBitmapContextCreate(
            rgba.as_mut_ptr().cast(),
            DIM,
            DIM,
            8,
            DIM * 4,
            space.as_ptr(),
            K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST,
        );
        if ctx.is_null() {
            return None;
        }
        let ctx_guard = CfRef::from_owned(ctx.cast())?;
        CGContextSetInterpolationQuality(ctx_guard.as_ptr().cast_mut(), K_CG_INTERPOLATION_HIGH);
        let rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: DIM as f64,
                height: DIM as f64,
            },
        };
        CGContextDrawImage(ctx_guard.as_ptr().cast_mut(), rect, img.as_ptr());
        let mut luma = Vec::with_capacity(DIM * DIM);
        for px in rgba.chunks_exact(4) {
            let y = ((u16::from(px[0]) * 77 + u16::from(px[1]) * 150 + u16::from(px[2]) * 29) >> 8)
                as u8;
            luma.push(y);
        }
        Some(luma)
    }
}

/// Capture a crisp mid-batch checkpoint screenshot of a running app window without walking AX.
pub(crate) fn capture_app_checkpoint(app_id: &str) -> Result<CapturedImage, ComputerError> {
    let Some(pid) = find_running_pid(app_id) else {
        return Err(ComputerError::new(
            "app_not_running",
            "Target application is not running.",
        ));
    };
    let Some((wid, bounds)) = match_window_id(pid, None, None) else {
        return Err(ComputerError::new(
            "no_window",
            "Could not match an on-screen window for checkpoint screenshot.",
        ));
    };
    let frontmost = unsafe {
        CfRef::from_owned(AXUIElementCreateApplication(pid))
            .is_some_and(|el| is_app_frontmost(el.as_ptr()))
    };
    let (captured, _, _) = capture_window_image(wid, bounds, frontmost)
        .map_err(|msg| ComputerError::new("screenshot_failed", msg))?;
    Ok(captured)
}

pub(crate) fn zoom_region(
    previous: &Observation,
    region: [u32; 4],
) -> Result<CapturedImage, ComputerError> {
    let Some(shot) = &previous.screenshot else {
        return Err(ComputerError::new(
            "no_screenshot",
            "No screenshot is available for this app. Call computer_get_app_state first.",
        ));
    };
    let [x0, y0, x1, y1] = region;
    if x1 <= x0 || y1 <= y0 || x1 > shot.width || y1 > shot.height {
        return Err(ComputerError::new(
            "invalid_region",
            format!(
                "Region [{x0}, {y0}, {x1}, {y1}] must lie inside the latest screenshot ({}x{}).",
                shot.width, shot.height
            ),
        ));
    }
    unsafe {
        // Prefer cropping directly from the native Retina PNG capture so zoomed text is sharp.
        let (source_bytes, sx, sy, sw, sh) = if let Some(raw) = &previous.raw_capture {
            let scale_x = f64::from(raw.width) / f64::from(shot.width.max(1));
            let scale_y = f64::from(raw.height) / f64::from(shot.height.max(1));
            let rx0 = (f64::from(x0) * scale_x)
                .floor()
                .clamp(0.0, f64::from(raw.width - 1));
            let ry0 = (f64::from(y0) * scale_y)
                .floor()
                .clamp(0.0, f64::from(raw.height - 1));
            let rx1 = (f64::from(x1) * scale_x)
                .ceil()
                .clamp(rx0 + 1.0, f64::from(raw.width));
            let ry1 = (f64::from(y1) * scale_y)
                .ceil()
                .clamp(ry0 + 1.0, f64::from(raw.height));
            (&raw.png_bytes[..], rx0, ry0, rx1 - rx0, ry1 - ry0)
        } else {
            (
                &shot.bytes[..],
                f64::from(x0),
                f64::from(y0),
                f64::from(x1 - x0),
                f64::from(y1 - y0),
            )
        };
        let img = decode_cg_image(source_bytes).ok_or_else(|| {
            ComputerError::new("zoom_failed", "Failed to decode cached screenshot.")
        })?;
        let crop_rect = CGRect {
            origin: CGPoint { x: sx, y: sy },
            size: CGSize {
                width: sw,
                height: sh,
            },
        };
        let cropped = CfRef::from_owned(CGImageCreateWithImageInRect(img.as_ptr(), crop_rect))
            .ok_or_else(|| {
                ComputerError::new("zoom_failed", "Failed to crop screenshot region.")
            })?;
        let cw = CGImageGetWidth(cropped.as_ptr()) as u32;
        let ch = CGImageGetHeight(cropped.as_ptr()) as u32;
        let target_w = if cw < 800 { cw.saturating_mul(2) } else { cw };
        let target_h = if cw < 800 { ch.saturating_mul(2) } else { ch };
        let (out_w, out_h) = ImageBudget::fit(target_w, target_h);
        let resized = if out_w != cw || out_h != ch {
            resize_cg_image(cropped.as_ptr(), out_w, out_h).unwrap_or(cropped)
        } else {
            cropped
        };
        let (media_type, bytes) = encode_crisp(resized.as_ptr(), 0.94).ok_or_else(|| {
            ComputerError::new("zoom_failed", "Failed to encode zoomed screenshot.")
        })?;
        Ok(CapturedImage {
            media_type,
            bytes,
            width: out_w,
            height: out_h,
        })
    }
}

// ============================================================================
// Observation
// ============================================================================

pub(crate) fn observe(
    app_id: &str,
    app_name: &str,
    capture_screenshot: bool,
    registry: &mut IndexRegistry,
) -> Result<Observation, ComputerError> {
    if unsafe { AXIsProcessTrusted() == 0 } {
        return Err(ComputerError::new(
            "permission_denied",
            "Accessibility permission is missing. Call computer_status to open System Settings.",
        ));
    }
    let pid = ensure_running_pid(app_id)?;
    let app_el = unsafe {
        CfRef::from_owned(AXUIElementCreateApplication(pid)).ok_or_else(|| {
            ComputerError::new("ax_failed", "Could not create AXUIElement for app.")
        })?
    };
    unsafe {
        AXUIElementSetMessagingTimeout(app_el.as_ptr(), 1.0);
        enable_enhanced_accessibility(app_el.as_ptr());
    }

    let window_opt = unsafe { target_window(app_el.as_ptr()) };
    let Some(window_el) = window_opt else {
        // App is running with no open window (common on macOS).
        let empty = NodeSnapshot {
            role: "AXApplication".to_owned(),
            role_description: None,
            title: Some(app_name.to_owned()),
            description: Some(
                "Application has no open window. Press super+n to open one.".to_owned(),
            ),
            placeholder: None,
            identifier: None,
            value: None,
            secure: false,
            enabled: true,
            focused: false,
            selected: false,
            expanded: None,
            actions: Vec::new(),
            handle: 0,
            children: Vec::new(),
            frame: None,
        };
        let tree = build_tree(
            app_name.to_owned(),
            None,
            None,
            &empty,
            AX_TREE_LIMIT,
            registry,
        );
        return Ok(Observation {
            tree,
            screenshot: None,
            raw_capture: None,
            screenshot_unavailable: Some("Application has no open window.".to_owned()),
            frame: None,
            file_panel: false,
            handles: MacHandles {
                pid,
                elements: vec![app_el],
            },
        });
    };

    let mut reader = AxReader::new();
    let (mut root_snap, window_title, window_frame, file_panel) = unsafe {
        let snap = reader.read(&window_el, 0, false);
        let stray = reader.stray_focus(app_el.as_ptr(), window_el.as_ptr());
        let mut root = snap;
        if let Some(extra) = stray {
            root.children.push(extra);
        }
        let subrole =
            ax_copy_attr(window_el.as_ptr(), "AXSubrole").and_then(|v| cf_to_string(v.as_ptr()));
        let ident = root.identifier.as_deref().unwrap_or("");
        let is_file_panel = matches!(subrole.as_deref(), Some("AXOpenPanel" | "AXSavePanel"))
            || ident.contains("OpenPanel")
            || ident.contains("SavePanel");
        let title = root.title.clone();
        let frame = root.frame.or_else(|| ax_frame(window_el.as_ptr()));
        (root, title, frame, is_file_panel)
    };
    let _ = &mut root_snap;

    let matched = match_window_id(pid, window_frame, window_title.as_deref());
    let window_id_str = matched.map(|(wid, _)| wid.to_string());
    let tree = build_tree(
        app_name.to_owned(),
        window_title,
        window_id_str,
        &root_snap,
        AX_TREE_LIMIT,
        registry,
    );

    let frontmost = unsafe { is_app_frontmost(app_el.as_ptr()) };
    let (screenshot, raw_capture, screenshot_unavailable, coord_frame) = if !capture_screenshot {
        (None, None, None, None)
    } else if let Some((wid, bounds)) = matched {
        match capture_window_image(wid, bounds, frontmost) {
            Ok((img, raw, frame)) => (Some(img), Some(raw), None, Some(frame)),
            Err(reason) => (None, None, Some(reason), None),
        }
    } else {
        (
            None,
            None,
            Some("Could not match an on-screen window for screenshot capture.".to_owned()),
            None,
        )
    };

    Ok(Observation {
        tree,
        screenshot,
        raw_capture,
        screenshot_unavailable,
        frame: coord_frame,
        file_panel,
        handles: MacHandles {
            pid,
            elements: reader.elements,
        },
    })
}

// ============================================================================
// Input Injection (Mouse, Keyboard, Scroll, Drag, AX Actions)
// ============================================================================

fn modifier_flags(modifiers: &[Modifier]) -> CGEventFlags {
    let mut flags: CGEventFlags = 0;
    for m in modifiers {
        flags |= match m {
            Modifier::Ctrl => K_CG_EVENT_FLAG_MASK_CONTROL,
            Modifier::Alt => K_CG_EVENT_FLAG_MASK_ALTERNATE,
            Modifier::Shift => K_CG_EVENT_FLAG_MASK_SHIFT,
            Modifier::Meta => K_CG_EVENT_FLAG_MASK_COMMAND,
        };
    }
    flags
}

fn modifier_keycode(m: Modifier) -> CGKeyCode {
    match m {
        Modifier::Ctrl => 0x3B,
        Modifier::Alt => 0x3A,
        Modifier::Shift => 0x38,
        Modifier::Meta => 0x37,
    }
}

fn named_keycode(name: &str) -> Option<CGKeyCode> {
    Some(match name {
        "enter" => 0x24,
        "tab" => 0x30,
        "escape" => 0x35,
        "backspace" => 0x33,
        "forward_delete" => 0x75,
        "space" => 0x31,
        "up" => 0x7E,
        "down" => 0x7D,
        "left" => 0x7B,
        "right" => 0x7C,
        "home" => 0x73,
        "end" => 0x77,
        "page_up" => 0x74,
        "page_down" => 0x79,
        "insert" | "help" => 0x72,
        "caps_lock" => 0x39,
        "numpad_enter" => 0x4C,
        "numpad_add" => 0x45,
        "numpad_subtract" => 0x4E,
        "numpad_multiply" => 0x43,
        "numpad_divide" => 0x4B,
        "numpad_decimal" => 0x41,
        "numpad_equal" => 0x51,
        "numpad_0" => 0x52,
        "numpad_1" => 0x53,
        "numpad_2" => 0x54,
        "numpad_3" => 0x55,
        "numpad_4" => 0x56,
        "numpad_5" => 0x57,
        "numpad_6" => 0x58,
        "numpad_7" => 0x59,
        "numpad_8" => 0x5B,
        "numpad_9" => 0x5C,
        "f1" => 0x7A,
        "f2" => 0x78,
        "f3" => 0x63,
        "f4" => 0x76,
        "f5" => 0x60,
        "f6" => 0x61,
        "f7" => 0x62,
        "f8" => 0x64,
        "f9" => 0x65,
        "f10" => 0x6D,
        "f11" => 0x67,
        "f12" => 0x6F,
        "f13" => 0x69,
        "f14" => 0x6B,
        "f15" => 0x71,
        "f16" => 0x6A,
        "f17" => 0x40,
        "f18" => 0x4F,
        "f19" => 0x50,
        "f20" => 0x5A,
        _ => return None,
    })
}

fn ansi_stroke(ch: char) -> Option<(CGKeyCode, bool)> {
    let unshifted = |c: char| -> Option<CGKeyCode> {
        Some(match c {
            'a' => 0x00,
            's' => 0x01,
            'd' => 0x02,
            'f' => 0x03,
            'h' => 0x04,
            'g' => 0x05,
            'z' => 0x06,
            'x' => 0x07,
            'c' => 0x08,
            'v' => 0x09,
            'b' => 0x0B,
            'q' => 0x0C,
            'w' => 0x0D,
            'e' => 0x0E,
            'r' => 0x0F,
            'y' => 0x10,
            't' => 0x11,
            '1' => 0x12,
            '2' => 0x13,
            '3' => 0x14,
            '4' => 0x15,
            '6' => 0x16,
            '5' => 0x17,
            '=' => 0x18,
            '9' => 0x19,
            '7' => 0x1A,
            '-' => 0x1B,
            '8' => 0x1C,
            '0' => 0x1D,
            ']' => 0x1E,
            'o' => 0x1F,
            'u' => 0x20,
            '[' => 0x21,
            'i' => 0x22,
            'p' => 0x23,
            'l' => 0x25,
            'j' => 0x26,
            '\'' => 0x27,
            'k' => 0x28,
            ';' => 0x29,
            '\\' => 0x2A,
            ',' => 0x2B,
            '/' => 0x2C,
            'n' => 0x2D,
            'm' => 0x2E,
            '.' => 0x2F,
            '`' => 0x32,
            _ => return None,
        })
    };
    if let Some(code) = unshifted(ch) {
        return Some((code, false));
    }
    let shifted_base = match ch {
        '!' => Some('1'),
        '@' => Some('2'),
        '#' => Some('3'),
        '$' => Some('4'),
        '%' => Some('5'),
        '^' => Some('6'),
        '&' => Some('7'),
        '*' => Some('8'),
        '(' => Some('9'),
        ')' => Some('0'),
        '_' => Some('-'),
        '+' => Some('='),
        '{' => Some('['),
        '}' => Some(']'),
        '|' => Some('\\'),
        ':' => Some(';'),
        '"' => Some('\''),
        '<' => Some(','),
        '>' => Some('.'),
        '?' => Some('/'),
        '~' => Some('`'),
        c if c.is_ascii_uppercase() => Some(c.to_ascii_lowercase()),
        _ => None,
    };
    shifted_base.and_then(unshifted).map(|code| (code, true))
}

unsafe fn post_mouse_event(
    event_type: u32,
    pt: CGPoint,
    button: u32,
    click_state: i64,
    flags: CGEventFlags,
) {
    let ev = CGEventCreateMouseEvent(ptr::null(), event_type, pt, button);
    if !ev.is_null() {
        if click_state > 1 {
            CGEventSetIntegerValueField(ev, K_CG_MOUSE_EVENT_CLICK_STATE, click_state);
        }
        if flags != 0 {
            CGEventSetFlags(ev, flags);
        }
        CGEventPost(K_CG_HID_EVENT_TAP, ev);
        CFRelease(ev.cast());
    }
}

fn post_click(x: f64, y: f64, button: MouseButton, click_count: u32, modifiers: &[Modifier]) {
    let pt = CGPoint { x, y };
    let (down_type, up_type, btn) = match button {
        MouseButton::Left => (
            K_CG_EVENT_LEFT_MOUSE_DOWN,
            K_CG_EVENT_LEFT_MOUSE_UP,
            K_CG_MOUSE_BUTTON_LEFT,
        ),
        MouseButton::Right => (
            K_CG_EVENT_RIGHT_MOUSE_DOWN,
            K_CG_EVENT_RIGHT_MOUSE_UP,
            K_CG_MOUSE_BUTTON_RIGHT,
        ),
        MouseButton::Middle => (
            K_CG_EVENT_OTHER_MOUSE_DOWN,
            K_CG_EVENT_OTHER_MOUSE_UP,
            K_CG_MOUSE_BUTTON_CENTER,
        ),
    };
    let flags = modifier_flags(modifiers);
    unsafe {
        post_mouse_event(K_CG_EVENT_MOUSE_MOVED, pt, K_CG_MOUSE_BUTTON_LEFT, 0, flags);
        thread::sleep(Duration::from_millis(15));
        for click in 1..=click_count.clamp(1, 3) {
            post_mouse_event(down_type, pt, btn, i64::from(click), flags);
            thread::sleep(Duration::from_millis(20));
            post_mouse_event(up_type, pt, btn, i64::from(click), flags);
            if click < click_count {
                thread::sleep(Duration::from_millis(35));
            }
        }
    }
}

const K_CG_EVENT_SOURCE_STATE_PRIVATE: i32 = -1;

unsafe fn post_key_event(
    source: CGEventSourceRef,
    code: CGKeyCode,
    down: bool,
    flags: CGEventFlags,
) {
    let ev = CGEventCreateKeyboardEvent(source, code, down);
    if !ev.is_null() {
        CGEventSetFlags(ev, flags);
        CGEventPost(K_CG_HID_EVENT_TAP, ev);
        CFRelease(ev.cast());
    }
}

unsafe fn post_unicode_chunk(utf16: &[u16]) {
    if utf16.is_empty() {
        return;
    }
    let source = CfRef::from_owned(CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_PRIVATE).cast());
    let src_ptr = source.as_ref().map_or(ptr::null(), |s| s.as_ptr());
    let down = CGEventCreateKeyboardEvent(src_ptr, 0, true);
    if !down.is_null() {
        CGEventSetFlags(down, 0);
        CGEventKeyboardSetUnicodeString(down, utf16.len(), utf16.as_ptr());
        CGEventPost(K_CG_HID_EVENT_TAP, down);
        CFRelease(down.cast());
    }
    let up = CGEventCreateKeyboardEvent(src_ptr, 0, false);
    if !up.is_null() {
        CGEventSetFlags(up, 0);
        CGEventKeyboardSetUnicodeString(up, utf16.len(), utf16.as_ptr());
        CGEventPost(K_CG_HID_EVENT_TAP, up);
        CFRelease(up.cast());
    }
}

fn post_type_text(text: &str) {
    let mut chunk: Vec<u16> = Vec::with_capacity(20);
    let flush = |buf: &mut Vec<u16>| {
        if !buf.is_empty() {
            unsafe {
                post_unicode_chunk(buf);
            }
            buf.clear();
            thread::sleep(Duration::from_millis(8));
        }
    };
    for ch in text.chars() {
        if ch == '\n' {
            flush(&mut chunk);
            unsafe {
                let source =
                    CfRef::from_owned(CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_PRIVATE).cast());
                let src = source.as_ref().map_or(ptr::null(), |s| s.as_ptr());
                post_key_event(src, 0x24, true, 0);
                thread::sleep(Duration::from_millis(12));
                post_key_event(src, 0x24, false, 0);
            }
            thread::sleep(Duration::from_millis(12));
            continue;
        }
        if ch == '\t' {
            flush(&mut chunk);
            unsafe {
                let source =
                    CfRef::from_owned(CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_PRIVATE).cast());
                let src = source.as_ref().map_or(ptr::null(), |s| s.as_ptr());
                post_key_event(src, 0x30, true, 0);
                thread::sleep(Duration::from_millis(12));
                post_key_event(src, 0x30, false, 0);
            }
            thread::sleep(Duration::from_millis(12));
            continue;
        }
        let mut encoded = [0u16; 2];
        let units = ch.encode_utf16(&mut encoded);
        if chunk.len() + units.len() > 20 {
            flush(&mut chunk);
        }
        chunk.extend_from_slice(units);
    }
    flush(&mut chunk);
}

fn post_key_combo(
    combo: &KeyCombo,
    repeat: u32,
    hold_ms: Option<u64>,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(), ComputerError> {
    use std::sync::atomic::Ordering;

    enum ResolvedKey {
        Code(CGKeyCode),
        Unicode(char),
    }

    let mut resolved_keys: Vec<ResolvedKey> = Vec::with_capacity(combo.keys.len());
    let mut needs_any_shift = false;
    for name in &combo.keys {
        if let Some(code) = named_keycode(name) {
            resolved_keys.push(ResolvedKey::Code(code));
        } else {
            let mut chars = name.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) => match ansi_stroke(ch) {
                    Some((code, needs_shift)) => {
                        needs_any_shift |= needs_shift;
                        resolved_keys.push(ResolvedKey::Code(code));
                    }
                    None => resolved_keys.push(ResolvedKey::Unicode(ch)),
                },
                _ => {
                    return Err(ComputerError::new(
                        "invalid_key",
                        format!("There is no \"{name}\" key on a macOS keyboard."),
                    ));
                }
            }
        }
    }

    let mut base_flags = modifier_flags(&combo.modifiers);
    if needs_any_shift {
        base_flags |= K_CG_EVENT_FLAG_MASK_SHIFT;
    }

    let mut ordered_mods = combo.modifiers.clone();
    if needs_any_shift && !ordered_mods.contains(&Modifier::Shift) {
        ordered_mods.push(Modifier::Shift);
    }

    // Default tap is 45ms (~3 frames at 60fps) so games/canvas apps using
    // requestAnimationFrame reliably observe the keydown before keyup.
    let hold_dur = Duration::from_millis(hold_ms.unwrap_or(45).clamp(40, 5_000));
    let source =
        unsafe { CfRef::from_owned(CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_PRIVATE).cast()) };
    let src_ptr = source.as_ref().map_or(ptr::null(), |s| s.as_ptr());

    for i in 0..repeat.clamp(1, 100) {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        unsafe {
            let mut active_flags: CGEventFlags = 0;
            for &m in &ordered_mods {
                active_flags |= modifier_flags(&[m]);
                post_key_event(src_ptr, modifier_keycode(m), true, active_flags);
            }
            for rk in &resolved_keys {
                match rk {
                    ResolvedKey::Code(code) => {
                        post_key_event(src_ptr, *code, true, base_flags);
                    }
                    ResolvedKey::Unicode(ch) => {
                        let mut buf = [0u16; 2];
                        let units = ch.encode_utf16(&mut buf);
                        post_unicode_chunk(units);
                    }
                }
            }
            // Hold down while polling cancel so Ctrl+C releases keys immediately.
            let deadline = Instant::now() + hold_dur;
            while Instant::now() < deadline {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                thread::sleep(rem.min(Duration::from_millis(40)));
            }
            for rk in resolved_keys.iter().rev() {
                if let ResolvedKey::Code(code) = rk {
                    post_key_event(src_ptr, *code, false, base_flags);
                }
            }
            for &m in ordered_mods.iter().rev() {
                active_flags &= !modifier_flags(&[m]);
                post_key_event(src_ptr, modifier_keycode(m), false, active_flags);
            }
        }
        if i + 1 < repeat && !cancel.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(35));
        }
    }
    Ok(())
}

fn post_scroll(x: f64, y: f64, direction: ScrollDirection, pages: f64, page_pixels: f64) {
    let pt = CGPoint { x, y };
    let total = (pages * page_pixels).round().clamp(40.0, 20_000.0) as i32;
    let steps = (total / 120).clamp(1, 30);
    let step_px = (total / steps).max(1);
    let (dy, dx) = match direction {
        ScrollDirection::Up => (step_px, 0),
        ScrollDirection::Down => (-step_px, 0),
        ScrollDirection::Left => (0, step_px),
        ScrollDirection::Right => (0, -step_px),
    };
    unsafe {
        post_mouse_event(K_CG_EVENT_MOUSE_MOVED, pt, K_CG_MOUSE_BUTTON_LEFT, 0, 0);
        thread::sleep(Duration::from_millis(15));
        for _ in 0..steps {
            let ev = CGEventCreateScrollWheelEvent2(
                ptr::null(),
                K_CG_SCROLL_EVENT_UNIT_PIXEL,
                2,
                dy,
                dx,
                0,
            );
            if !ev.is_null() {
                CGEventPost(K_CG_HID_EVENT_TAP, ev);
                CFRelease(ev.cast());
            }
            thread::sleep(Duration::from_millis(16));
        }
    }
}

fn post_drag(from_x: f64, from_y: f64, to_x: f64, to_y: f64) {
    let steps = 15;
    unsafe {
        let start = CGPoint {
            x: from_x,
            y: from_y,
        };
        post_mouse_event(K_CG_EVENT_MOUSE_MOVED, start, K_CG_MOUSE_BUTTON_LEFT, 0, 0);
        thread::sleep(Duration::from_millis(20));
        post_mouse_event(
            K_CG_EVENT_LEFT_MOUSE_DOWN,
            start,
            K_CG_MOUSE_BUTTON_LEFT,
            1,
            0,
        );
        thread::sleep(Duration::from_millis(60));
        for step in 1..=steps {
            let t = f64::from(step) / f64::from(steps);
            let pt = CGPoint {
                x: from_x + (to_x - from_x) * t,
                y: from_y + (to_y - from_y) * t,
            };
            post_mouse_event(
                K_CG_EVENT_LEFT_MOUSE_DRAGGED,
                pt,
                K_CG_MOUSE_BUTTON_LEFT,
                0,
                0,
            );
            thread::sleep(Duration::from_millis(28));
        }
        let end = CGPoint { x: to_x, y: to_y };
        post_mouse_event(K_CG_EVENT_LEFT_MOUSE_UP, end, K_CG_MOUSE_BUTTON_LEFT, 1, 0);
    }
}

fn lookup_element(
    previous: Option<&Observation>,
    element_index: usize,
) -> Result<(&super::tree::AppElement, &CfRef), ComputerError> {
    let obs = previous.ok_or_else(|| {
        ComputerError::new(
            "stale_state",
            "No observation exists for this app yet. Call computer_get_app_state first.",
        )
    })?;
    let el = obs
        .tree
        .elements
        .iter()
        .find(|e| e.index == element_index)
        .ok_or_else(|| {
            ComputerError::new(
                "stale_state",
                format!(
                    "Element [{element_index}] is not in the latest state of {}. Call computer_get_app_state again.",
                    obs.tree.app
                ),
            )
        })?;
    let handle = obs.handles.elements.get(el.handle).ok_or_else(|| {
        ComputerError::new(
            "stale_state",
            format!("Live handle for element [{element_index}] is no longer valid."),
        )
    })?;
    Ok((el, handle))
}

fn resolve_point(
    previous: Option<&Observation>,
    x: f64,
    y: f64,
) -> Result<(f64, f64), ComputerError> {
    let obs = previous.ok_or_else(|| {
        ComputerError::new(
            "stale_state",
            "No screenshot coordinate frame exists yet. Call computer_get_app_state first.",
        )
    })?;
    let frame = obs.frame.ok_or_else(|| {
        ComputerError::new(
            "no_screenshot",
            "Latest observation had no screenshot, so pixel coordinates cannot be mapped to the screen.",
        )
    })?;
    frame.screen_point(x, y).ok_or_else(|| {
        ComputerError::new(
            "invalid_coordinates",
            "Could not map screenshot coordinates onto the window frame.",
        )
    })
}

pub(crate) fn perform_action(
    app_id: &str,
    _app_name: &str,
    action: &ComputerAction,
    previous: Option<&Observation>,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<ActionOutcome, ComputerError> {
    if unsafe { AXIsProcessTrusted() == 0 } {
        return Err(ComputerError::new(
            "permission_denied",
            "Accessibility permission is missing. Call computer_status to open System Settings.",
        ));
    }
    let pid = previous
        .map(|o| o.handles.pid)
        .or_else(|| find_running_pid(app_id))
        .ok_or_else(|| {
            ComputerError::new(
                "app_not_running",
                format!(
                    "Application \"{app_id}\" is not running. Call computer_get_app_state first."
                ),
            )
        })?;

    match action {
        ComputerAction::Click {
            target,
            button,
            click_count,
            modifiers,
        } => match target {
            Target::Element(idx) => {
                let (el, handle) = lookup_element(previous, *idx)?;
                if *button == MouseButton::Left && *click_count == 1 && modifiers.is_empty() {
                    let actions = unsafe { ax_actions(handle.as_ptr()) };
                    if actions.iter().any(|a| a == "AXPress") {
                        let key = cf_string("AXPress");
                        let rc = unsafe { AXUIElementPerformAction(handle.as_ptr(), key.as_ptr()) };
                        if rc == K_AX_ERROR_SUCCESS {
                            thread::sleep(Duration::from_millis(120));
                            return Ok(ActionOutcome {
                                status: "delivered",
                                method: "ax_press".to_owned(),
                                detail: None,
                            });
                        }
                    }
                }
                let frame = unsafe { ax_frame(handle.as_ptr()) }
                    .or(el.screen_frame)
                    .ok_or_else(|| {
                        ComputerError::new(
                            "unsupported",
                            format!("Element [{idx}] has no screen bounds to click."),
                        )
                    })?;
                let (cx, cy) = frame.center();
                activate_app(app_id, pid);
                post_click(cx, cy, *button, *click_count, modifiers);
                thread::sleep(Duration::from_millis(120));
                Ok(ActionOutcome {
                    status: "delivered",
                    method: "mouse_click_element".to_owned(),
                    detail: None,
                })
            }
            Target::Point { x, y } => {
                let (sx, sy) = resolve_point(previous, *x, *y)?;
                activate_app(app_id, pid);
                post_click(sx, sy, *button, *click_count, modifiers);
                thread::sleep(Duration::from_millis(120));
                Ok(ActionOutcome {
                    status: "delivered",
                    method: "mouse_click_point".to_owned(),
                    detail: None,
                })
            }
            Target::Focused => Err(ComputerError::new(
                "invalid_target",
                "click requires element_index or x and y.",
            )),
        },
        ComputerAction::TypeText {
            element_index,
            text,
        } => {
            activate_app(app_id, pid);
            if let Some(idx) = element_index {
                let (el, handle) = lookup_element(previous, *idx)?;
                let key = cf_string("AXFocused");
                let rc = unsafe {
                    AXUIElementSetAttributeValue(handle.as_ptr(), key.as_ptr(), kCFBooleanTrue)
                };
                if rc != K_AX_ERROR_SUCCESS {
                    if let Some(frame) = unsafe { ax_frame(handle.as_ptr()) }.or(el.screen_frame) {
                        let (cx, cy) = frame.center();
                        post_click(cx, cy, MouseButton::Left, 1, &[]);
                        thread::sleep(Duration::from_millis(40));
                    }
                }
            }
            post_type_text(text);
            thread::sleep(Duration::from_millis(120));
            Ok(ActionOutcome {
                status: "delivered",
                method: "unicode_keyboard".to_owned(),
                detail: None,
            })
        }
        ComputerAction::PressKey {
            combo,
            repeat,
            hold_ms,
        } => {
            activate_app(app_id, pid);
            post_key_combo(combo, *repeat, *hold_ms, cancel)?;
            thread::sleep(Duration::from_millis(80));
            Ok(ActionOutcome {
                status: "delivered",
                method: "key_event".to_owned(),
                detail: hold_ms.map(|ms| format!("held {ms}ms")),
            })
        }
        ComputerAction::Scroll {
            target,
            direction,
            pages,
        } => {
            let (sx, sy, page_px) = match target {
                Target::Element(idx) => {
                    let (el, handle) = lookup_element(previous, *idx)?;
                    let frame = unsafe { ax_frame(handle.as_ptr()) }
                        .or(el.screen_frame)
                        .ok_or_else(|| {
                            ComputerError::new(
                                "unsupported",
                                format!("Element [{idx}] has no screen bounds to scroll."),
                            )
                        })?;
                    let (cx, cy) = frame.center();
                    (cx, cy, frame.height.clamp(240.0, 900.0))
                }
                Target::Point { x, y } => {
                    let (sx, sy) = resolve_point(previous, *x, *y)?;
                    let page_px = previous
                        .and_then(|o| o.frame)
                        .map(|f| f.window.height.clamp(240.0, 900.0))
                        .unwrap_or(500.0);
                    (sx, sy, page_px)
                }
                Target::Focused => {
                    return Err(ComputerError::new(
                        "invalid_target",
                        "scroll requires element_index or x and y.",
                    ));
                }
            };
            activate_app(app_id, pid);
            post_scroll(sx, sy, *direction, *pages, page_px);
            thread::sleep(Duration::from_millis(150));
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
            let (sx0, sy0) = resolve_point(previous, *from_x, *from_y)?;
            let (sx1, sy1) = resolve_point(previous, *to_x, *to_y)?;
            activate_app(app_id, pid);
            post_drag(sx0, sy0, sx1, sy1);
            thread::sleep(Duration::from_millis(150));
            Ok(ActionOutcome {
                status: "delivered",
                method: "mouse_drag".to_owned(),
                detail: None,
            })
        }
        ComputerAction::SetValue {
            element_index,
            value,
        } => {
            let (_, handle) = lookup_element(previous, *element_index)?;
            let key = cf_string("AXValue");
            let mut settable: u8 = 0;
            let check = unsafe {
                AXUIElementIsAttributeSettable(handle.as_ptr(), key.as_ptr(), &mut settable)
            };
            if check != K_AX_ERROR_SUCCESS || settable == 0 {
                return Err(ComputerError::new(
                    "unsupported",
                    format!(
                        "Element [{element_index}] does not support setting AXValue directly. Click it and use computer_type_text instead."
                    ),
                ));
            }
            let val = cf_string(value);
            let rc = unsafe {
                AXUIElementSetAttributeValue(handle.as_ptr(), key.as_ptr(), val.as_ptr())
            };
            if rc != K_AX_ERROR_SUCCESS {
                return Err(ComputerError::new(
                    "ineffective",
                    format!("AXSetAttributeValue(AXValue) failed with AXError {rc}."),
                ));
            }
            thread::sleep(Duration::from_millis(120));
            Ok(ActionOutcome {
                status: "delivered",
                method: "ax_set_value".to_owned(),
                detail: None,
            })
        }
        ComputerAction::PerformSecondaryAction {
            element_index,
            action: wanted,
        } => {
            let (_, handle) = lookup_element(previous, *element_index)?;
            let raw_actions = unsafe { ax_actions(handle.as_ptr()) };
            let Some(matched) = match_action_name(wanted, &raw_actions) else {
                return Err(ComputerError::new(
                    "unsupported",
                    format!(
                        "Element [{element_index}] does not offer action \"{wanted}\". Available: [{}].",
                        raw_actions.join(", ")
                    ),
                ));
            };
            let act_key = cf_string(matched);
            let rc = unsafe { AXUIElementPerformAction(handle.as_ptr(), act_key.as_ptr()) };
            if rc != K_AX_ERROR_SUCCESS {
                return Err(ComputerError::new(
                    "ineffective",
                    format!("AXPerformAction(\"{matched}\") failed with AXError {rc}."),
                ));
            }
            thread::sleep(Duration::from_millis(120));
            Ok(ActionOutcome {
                status: "delivered",
                method: format!("ax_action:{matched}"),
                detail: None,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::computer_control::platform::{resolve_in_catalog, Resolution};

    #[test]
    fn macos_status_and_app_catalog_work_natively() {
        let rep = status(None);
        assert_eq!(rep.platform, "darwin");
        assert_eq!(rep.ready, rep.permissions.accessibility);

        let apps = scan_apps();
        assert!(!apps.is_empty(), "expected macOS apps in catalog");
        // Calculator ships in /System/Applications on every macOS version.
        assert!(
            matches!(
                resolve_in_catalog("com.apple.calculator", &apps),
                Resolution::Resolved(r) if r.id.eq_ignore_ascii_case("com.apple.calculator")
            ),
            "expected com.apple.calculator in scanned macOS apps"
        );
    }
}
