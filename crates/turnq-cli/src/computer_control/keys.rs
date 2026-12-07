//! xdotool-compatible key chord parser, system-chord classification, and clipboard grant checks.
//!
//! Mirrors Moxxy's `@moxxy/plugin-computer-control` key contract so models trained or prompted
//! with `super+c`, `Return`, `ctrl+shift+Tab`, `KP_0`, etc. work identically in TurnQ.

use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Modifier {
    Ctrl,
    Alt,
    Shift,
    Meta,
}

impl Modifier {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Ctrl => "ctrl",
            Self::Alt => "alt",
            Self::Shift => "shift",
            Self::Meta => "meta",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyPlatform {
    Darwin,
    Windows,
    Linux,
}

impl KeyPlatform {
    pub(crate) fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Darwin
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else {
            Self::Linux
        }
    }

    pub(crate) fn super_key_label(self) -> &'static str {
        match self {
            Self::Darwin => "Command",
            Self::Windows => "the Windows key",
            Self::Linux => "the Super (Windows) key",
        }
    }
}

/// One parsed key chord: canonical modifiers and 0..=4 simultaneous keys
/// (e.g. `"Return"`, `"super+c"`, `"w+d"`, `"shift+w+space"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KeyCombo {
    pub(crate) modifiers: Vec<Modifier>,
    pub(crate) keys: Vec<String>,
}

impl KeyCombo {
    pub(crate) fn primary_key(&self) -> Option<&str> {
        self.keys.first().map(String::as_str)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ClipboardFlag {
    Read,
    Write,
}

impl ClipboardFlag {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Read => "clipboard_read",
            Self::Write => "clipboard_write",
        }
    }
}

const MODIFIER_ORDER: [Modifier; 4] = [
    Modifier::Ctrl,
    Modifier::Alt,
    Modifier::Shift,
    Modifier::Meta,
];

fn parse_modifier(lower: &str) -> Option<Modifier> {
    match lower {
        "ctrl" | "control" | "control_l" | "control_r" => Some(Modifier::Ctrl),
        "alt" | "option" | "opt" | "alt_l" | "alt_r" => Some(Modifier::Alt),
        "shift" | "shift_l" | "shift_r" => Some(Modifier::Shift),
        "super" | "super_l" | "super_r" | "meta" | "meta_l" | "meta_r" | "cmd" | "command"
        | "win" | "windows" => Some(Modifier::Meta),
        _ => None,
    }
}

fn named_key(token: &str) -> Option<String> {
    let lower = token.to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "return" | "enter" => "enter",
        "tab" | "iso_left_tab" => "tab",
        "escape" | "esc" => "escape",
        "backspace" => "backspace",
        "delete" | "del" => "forward_delete",
        "insert" => "insert",
        "space" => "space",
        "up" | "arrowup" => "up",
        "down" | "arrowdown" => "down",
        "left" | "arrowleft" => "left",
        "right" | "arrowright" => "right",
        "home" => "home",
        "end" => "end",
        "page_up" | "prior" | "pageup" => "page_up",
        "page_down" | "next" | "pagedown" => "page_down",
        "caps_lock" => "caps_lock",
        "help" => "help",
        "menu" => "menu",
        "kp_enter" => "numpad_enter",
        "kp_add" => "numpad_add",
        "kp_subtract" => "numpad_subtract",
        "kp_multiply" => "numpad_multiply",
        "kp_divide" => "numpad_divide",
        "kp_decimal" => "numpad_decimal",
        "kp_equal" => "numpad_equal",
        "comma" => ",",
        "period" => ".",
        "slash" => "/",
        "backslash" => "\\",
        "minus" => "-",
        "plus" => "+",
        "equal" => "=",
        "semicolon" => ";",
        "apostrophe" => "'",
        "grave" => "`",
        "bracketleft" => "[",
        "bracketright" => "]",
        "parenleft" => "(",
        "parenright" => ")",
        "exclam" => "!",
        "at" => "@",
        "numbersign" => "#",
        "dollar" => "$",
        "percent" => "%",
        "asciicircum" => "^",
        "ampersand" => "&",
        "asterisk" => "*",
        "underscore" => "_",
        "colon" => ":",
        "quotedbl" => "\"",
        "less" => "<",
        "greater" => ">",
        "question" => "?",
        "braceleft" => "{",
        "braceright" => "}",
        "bar" => "|",
        "asciitilde" => "~",
        _ => {
            if let Some(digit) = lower.strip_prefix("kp_") {
                if digit.len() == 1 && digit.bytes().all(|b| b.is_ascii_digit()) {
                    return Some(format!("numpad_{digit}"));
                }
            }
            if let Some(num) = lower.strip_prefix('f') {
                if let Ok(n) = num.parse::<u8>() {
                    if (1..=24).contains(&n) && !num.starts_with('0') {
                        return Some(lower);
                    }
                }
            }
            return None;
        }
    };
    Some(mapped.to_owned())
}

fn split_tokens(text: &str) -> Vec<&str> {
    if text == "+" {
        return vec!["+"];
    }
    if let Some(prefix) = text.strip_suffix("++") {
        let mut parts: Vec<&str> = prefix.split('+').collect();
        parts.push("+");
        return parts;
    }
    text.split('+').collect()
}

/// Parse one xdotool-style chord (`"Return"`, `"super+c"`, `"ctrl+shift+Tab"`, `"KP_0"`).
pub(crate) fn parse_key_combo(text: &str) -> Result<KeyCombo, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Key combo is empty.".to_owned());
    }
    if trimmed.len() > 64 {
        return Err("Key combo must be at most 64 bytes.".to_owned());
    }
    let mut modifiers = BTreeSet::new();
    let mut keys = Vec::new();
    for raw in split_tokens(trimmed) {
        let token = raw.trim();
        if token.is_empty() {
            return Err(format!("Key combo \"{text}\" has an empty part."));
        }
        let lower = token.to_ascii_lowercase();
        if let Some(modifier) = parse_modifier(&lower) {
            modifiers.insert(modifier);
            continue;
        }
        let key = named_key(token).or_else(|| {
            let mut chars = token.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) => Some(ch.to_string()),
                _ => None,
            }
        });
        let Some(key) = key else {
            return Err(format!("Key combo has an unknown key \"{token}\"."));
        };
        keys.push(key);
    }
    if keys.len() > 4 {
        return Err(format!(
            "Key combo \"{text}\" presses too many simultaneous keys (max 4)."
        ));
    }
    let ordered: Vec<Modifier> = MODIFIER_ORDER
        .into_iter()
        .filter(|m| modifiers.contains(m))
        .collect();
    // Single ASCII letters like "W", "A", "S", "D" in press_key mean the physical key
    // without an implicit Shift (pass "shift+w" explicitly when Shift is desired).
    let normalized_keys: Vec<String> = keys
        .into_iter()
        .map(|k| {
            if k.len() == 1 && k.as_bytes()[0].is_ascii_uppercase() {
                k.to_ascii_lowercase()
            } else {
                k
            }
        })
        .collect();
    Ok(KeyCombo {
        modifiers: ordered,
        keys: normalized_keys,
    })
}

pub(crate) fn format_chord(combo: &KeyCombo) -> String {
    let mut parts: Vec<&str> = combo.modifiers.iter().map(|m| m.as_str()).collect();
    for key in &combo.keys {
        parts.push(key.as_str());
    }
    parts.join("+")
}

pub(crate) fn is_system_key_combo(combo: &KeyCombo, platform: KeyPlatform) -> bool {
    let chord = format_chord(combo).to_ascii_lowercase();
    match platform {
        KeyPlatform::Darwin => matches!(
            chord.as_str(),
            "meta+q"
                | "shift+meta+q"
                | "alt+shift+meta+q"
                | "alt+meta+escape"
                | "meta+tab"
                | "shift+meta+tab"
                | "meta+space"
                | "ctrl+meta+q"
                | "ctrl+f1"
                | "ctrl+f2"
                | "ctrl+f3"
                | "ctrl+f7"
                | "ctrl+f8"
                | "ctrl+up"
                | "ctrl+down"
        ),
        KeyPlatform::Windows => matches!(
            chord.as_str(),
            "ctrl+alt+forward_delete"
                | "alt+f4"
                | "alt+tab"
                | "alt+shift+tab"
                | "ctrl+alt+tab"
                | "ctrl+alt+shift+tab"
                | "meta+l"
                | "meta+d"
                | "meta+r"
                | "meta+e"
                | "meta+s"
                | "meta+q"
                | "ctrl+escape"
                | "meta+i"
                | "meta+u"
                | "meta+x"
        ),
        KeyPlatform::Linux => {
            if let Some(num) = chord.strip_prefix("ctrl+alt+f") {
                if let Ok(n) = num.parse::<u8>() {
                    if (1..=12).contains(&n) {
                        return true;
                    }
                }
            }
            matches!(
                chord.as_str(),
                "alt+f4"
                    | "alt+tab"
                    | "alt+shift+tab"
                    | "meta+tab"
                    | "shift+meta+tab"
                    | "alt+f2"
                    | "ctrl+alt+forward_delete"
                    | "ctrl+alt+backspace"
                    | "ctrl+alt+l"
                    | "ctrl+alt+t"
                    | "meta+l"
                    | "meta+d"
                    | "meta+a"
                    | "meta+s"
                    | "meta"
            )
        }
    }
}

/// Clipboard permissions required by a chord (paste reads, copy/cut write).
pub(crate) fn clipboard_flags_for(combo: &KeyCombo) -> Vec<ClipboardFlag> {
    let has = |m: Modifier| combo.modifiers.contains(&m);
    let key = combo.primary_key().map(str::to_ascii_lowercase);
    let mut flags = BTreeSet::new();
    if has(Modifier::Meta) || has(Modifier::Ctrl) {
        if key.as_deref() == Some("v") {
            flags.insert(ClipboardFlag::Read);
        }
        if matches!(key.as_deref(), Some("c" | "x")) {
            flags.insert(ClipboardFlag::Write);
        }
    }
    if key.as_deref() == Some("insert") && has(Modifier::Shift) {
        flags.insert(ClipboardFlag::Read);
    }
    if key.as_deref() == Some("insert") && has(Modifier::Ctrl) {
        flags.insert(ClipboardFlag::Write);
    }
    if key.as_deref() == Some("forward_delete") && has(Modifier::Shift) {
        flags.insert(ClipboardFlag::Write);
    }
    flags.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xdotool_chords_and_normalizes_modifiers() {
        let combo = parse_key_combo("cmd+Shift+C").unwrap();
        assert_eq!(combo.modifiers, vec![Modifier::Shift, Modifier::Meta]);
        assert_eq!(combo.primary_key(), Some("c"));
        assert_eq!(format_chord(&combo), "shift+meta+c");

        let plus = parse_key_combo("ctrl++").unwrap();
        assert_eq!(plus.modifiers, vec![Modifier::Ctrl]);
        assert_eq!(plus.primary_key(), Some("+"));

        let kp = parse_key_combo("KP_7").unwrap();
        assert_eq!(kp.primary_key(), Some("numpad_7"));

        let polish = parse_key_combo("ż").unwrap();
        assert!(polish.modifiers.is_empty());
        assert_eq!(polish.primary_key(), Some("ż"));

        // WASD uppercase normalizes to plain physical key without implicit Shift,
        // and simultaneous multi-key chords like "W+D" or "shift+w+space" are supported.
        let wasd = parse_key_combo("W").unwrap();
        assert!(wasd.modifiers.is_empty());
        assert_eq!(wasd.keys, vec!["w"]);

        let diag = parse_key_combo("W+D").unwrap();
        assert!(diag.modifiers.is_empty());
        assert_eq!(diag.keys, vec!["w", "d"]);
    }

    #[test]
    fn detects_system_and_clipboard_chords() {
        let quit = parse_key_combo("super+q").unwrap();
        assert!(is_system_key_combo(&quit, KeyPlatform::Darwin));

        let copy = parse_key_combo("super+c").unwrap();
        assert!(!is_system_key_combo(&copy, KeyPlatform::Darwin));
        assert_eq!(clipboard_flags_for(&copy), vec![ClipboardFlag::Write]);

        let paste = parse_key_combo("cmd+v").unwrap();
        assert_eq!(clipboard_flags_for(&paste), vec![ClipboardFlag::Read]);
    }
}
