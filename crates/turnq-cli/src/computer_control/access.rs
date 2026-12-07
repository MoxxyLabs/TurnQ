//! Per-conversation application access control, default safety tiers, and chord gating.
//!
//! Browsers and trading apps default to read-only, terminals/IDEs default to click-only,
//! and every app requires explicit user approval via `computer_request_access` before
//! observation or control.

use super::keys::{
    clipboard_flags_for, is_system_key_combo, parse_key_combo, ClipboardFlag, KeyPlatform,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum AccessTier {
    Read = 0,
    Click = 1,
    Full = 2,
}

impl AccessTier {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Click => "click",
            Self::Full => "full",
        }
    }

    pub(crate) fn max(self, other: Self) -> Self {
        if self >= other {
            self
        } else {
            other
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AppCategory {
    Browser,
    Terminal,
    Trading,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AppGrant {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) tier: AccessTier,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AccessFlags {
    pub(crate) clipboard_read: bool,
    pub(crate) clipboard_write: bool,
    pub(crate) system_key_combos: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct AccessState {
    pub(crate) apps: BTreeMap<String, AppGrant>,
    pub(crate) flags: AccessFlags,
    /// Maps lowercased requested alias -> resolved app id so the model can keep using the name it asked for.
    pub(crate) aliases: BTreeMap<String, String>,
}

impl AccessState {
    pub(crate) fn grant_app(&mut self, id: String, name: String, tier: AccessTier) -> AppGrant {
        let key = id.to_ascii_lowercase();
        let merged = match self.apps.get(&key) {
            Some(prev) => prev.tier.max(tier),
            None => tier,
        };
        let grant = AppGrant {
            id,
            name,
            tier: merged,
        };
        self.apps.insert(key, grant.clone());
        grant
    }

    pub(crate) fn remember_alias(&mut self, request: &str, app_id: &str) {
        self.aliases
            .insert(request.to_ascii_lowercase(), app_id.to_owned());
    }

    pub(crate) fn merge_flags(
        &mut self,
        clipboard_read: bool,
        clipboard_write: bool,
        system_key_combos: bool,
    ) {
        self.flags.clipboard_read |= clipboard_read;
        self.flags.clipboard_write |= clipboard_write;
        self.flags.system_key_combos |= system_key_combos;
    }

    pub(crate) fn tier_for_id(&self, id: &str) -> Option<AccessTier> {
        self.apps.get(&id.to_ascii_lowercase()).map(|g| g.tier)
    }

    /// Look up the grant for `app` (alias, identifier, or display name) and ensure it meets `needed`.
    pub(crate) fn check(
        &self,
        app: &str,
        needed: AccessTier,
    ) -> Result<AppGrant, (&'static str, String)> {
        let wanted = app.trim().to_ascii_lowercase();
        let resolved_id = self.aliases.get(&wanted).map(|s| s.to_ascii_lowercase());
        let by_id = resolved_id
            .as_deref()
            .and_then(|id| self.apps.get(id))
            .or_else(|| self.apps.get(&wanted));
        let grant = if let Some(found) = by_id {
            found
        } else {
            let by_name: Vec<&AppGrant> = self
                .apps
                .values()
                .filter(|g| g.name.to_ascii_lowercase() == wanted)
                .collect();
            if by_name.len() > 1 {
                let ids: Vec<&str> = by_name.iter().map(|g| g.id.as_str()).collect();
                return Err((
                    "ambiguous_app",
                    format!(
                        "Several granted apps are named \"{app}\": {}",
                        ids.join(", ")
                    ),
                ));
            }
            match by_name.first() {
                Some(only) => *only,
                None => {
                    return Err((
                        "app_not_allowed",
                        format!(
                            "\"{app}\" is not granted in this conversation. Call computer_request_access first."
                        ),
                    ));
                }
            }
        };
        if grant.tier < needed {
            return Err((
                "tier_insufficient",
                format!(
                    "{} is granted at the \"{}\" level; this action needs \"{}\". Call computer_request_access with full_access for {}.",
                    grant.name,
                    grant.tier.as_str(),
                    needed.as_str(),
                    grant.name
                ),
            ));
        }
        Ok(grant.clone())
    }
}

pub(crate) fn check_press_key(
    key: &str,
    flags: AccessFlags,
    platform: KeyPlatform,
) -> Result<(), (&'static str, String)> {
    let combo = parse_key_combo(key).map_err(|msg| ("invalid_key", msg))?;
    if is_system_key_combo(&combo, platform) && !flags.system_key_combos {
        return Err((
            "system_key_combo",
            format!(
                "\"{key}\" acts on the whole system; ask for system_key_combos in computer_request_access."
            ),
        ));
    }
    let missing: Vec<&str> = clipboard_flags_for(&combo)
        .into_iter()
        .filter(|flag| match flag {
            ClipboardFlag::Read => !flags.clipboard_read,
            ClipboardFlag::Write => !flags.clipboard_write,
        })
        .map(ClipboardFlag::as_str)
        .collect();
    if !missing.is_empty() {
        return Err((
            "clipboard_not_granted",
            format!(
                "\"{key}\" needs {} in computer_request_access.",
                missing.join(" and ")
            ),
        ));
    }
    Ok(())
}

const BROWSER_IDS: &[&str] = &[
    "com.apple.safari",
    "com.apple.safaritechnologypreview",
    "com.google.chrome",
    "com.microsoft.edgemac",
    "org.mozilla.firefox",
    "org.mozilla.nightly",
    "com.brave.browser",
    "com.operasoftware",
    "com.vivaldi.vivaldi",
    "company.thebrowser",
    "org.chromium",
    "app.zen-browser",
    "org.torproject.torbrowser",
    "com.duckduckgo.macos.browser",
    "com.openai.atlas",
    "ai.perplexity.comet",
    "com.kagi.kagimacos",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "firefox",
    "firefox-esr",
    "brave-browser",
    "microsoft-edge",
    "vivaldi-stable",
    "org.gnome.epiphany",
    "org.kde.falkon",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "opera.exe",
    "vivaldi.exe",
    "arc.exe",
];

const BROWSER_NAMES: &[&str] = &[
    "safari",
    "google chrome",
    "chrome",
    "chromium",
    "firefox",
    "microsoft edge",
    "brave",
    "brave browser",
    "opera",
    "vivaldi",
    "arc",
    "dia",
    "web",
    "falkon",
    "tor browser",
    "duckduckgo",
    "zen",
    "zen browser",
    "orion",
    "atlas",
    "comet",
];

const TERMINAL_IDS: &[&str] = &[
    "com.apple.terminal",
    "com.googlecode.iterm2",
    "dev.warp",
    "com.github.wez.wezterm",
    "org.alacritty",
    "io.alacritty",
    "net.kovidgoyal.kitty",
    "co.zeit.hyper",
    "com.mitchellh.ghostty",
    "com.microsoft.vscode",
    "com.vscodium",
    "com.todesktop.230313mzl4w4u92",
    "com.exafunction.windsurf",
    "dev.zed",
    "com.jetbrains",
    "com.google.android.studio",
    "com.sublimetext",
    "org.vim.macvim",
    "org.gnu.emacs",
    "com.apple.dt.xcode",
    "com.apple.scripteditor2",
    "com.apple.automator",
    "com.apple.shortcuts",
    "org.gnome.terminal",
    "org.gnome.console",
    "org.gnome.ptyxis",
    "org.kde.konsole",
    "org.kde.kate",
    "org.xfce.terminal",
    "xfce4-terminal",
    "com.gexperts.tilix",
    "xterm",
    "code",
    "codium",
    "org.gnome.builder",
    "windowsterminal.exe",
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "code.exe",
    "cursor.exe",
];

const TERMINAL_NAMES: &[&str] = &[
    "terminal",
    "windows terminal",
    "gnome terminal",
    "konsole",
    "xterm",
    "tilix",
    "ptyxis",
    "iterm",
    "iterm2",
    "warp",
    "wezterm",
    "alacritty",
    "kitty",
    "hyper",
    "ghostty",
    "visual studio code",
    "code",
    "cursor",
    "windsurf",
    "zed",
    "intellij idea",
    "pycharm",
    "webstorm",
    "clion",
    "goland",
    "rider",
    "android studio",
    "xcode",
    "sublime text",
    "macvim",
    "emacs",
    "powershell",
    "command prompt",
    "script editor",
    "automator",
    "shortcuts",
];

const TRADING_IDS: &[&str] = &[
    "com.webull",
    "com.tastytrade",
    "com.tradingview",
    "com.fidelity.activetrader",
    "com.binance",
    "com.electron.exodus",
    "com.ledger.live",
    "io.trezor",
];

const TRADING_NAMES: &[&str] = &[
    "robinhood",
    "webull",
    "thinkorswim",
    "tradingview",
    "tastytrade",
    "interactive brokers",
    "trader workstation",
    "metatrader",
    "binance",
    "coinbase",
    "kraken",
    "ledger live",
    "trezor suite",
    "exodus",
    "electrum",
];

fn matches_id(id: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|prefix| {
        id == *prefix
            || id
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with('.'))
    })
}

fn matches_name(name: &str, words: &[&str]) -> bool {
    words.iter().any(|word| {
        name == *word
            || name
                .strip_prefix(word)
                .is_some_and(|rest| rest.starts_with(' '))
    })
}

pub(crate) fn categorize(id: &str, name: &str) -> Option<AppCategory> {
    let id = id.to_ascii_lowercase();
    let name = name.trim().to_ascii_lowercase();
    if matches_id(&id, BROWSER_IDS) || matches_name(&name, BROWSER_NAMES) {
        return Some(AppCategory::Browser);
    }
    if matches_id(&id, TERMINAL_IDS) || matches_name(&name, TERMINAL_NAMES) {
        return Some(AppCategory::Terminal);
    }
    if matches_id(&id, TRADING_IDS) || matches_name(&name, TRADING_NAMES) {
        return Some(AppCategory::Trading);
    }
    None
}

/// Browsers and trading apps default to read-only and terminals to click-only unless full access is approved.
pub(crate) fn default_tier(category: Option<AppCategory>) -> AccessTier {
    match category {
        Some(AppCategory::Browser | AppCategory::Trading) => AccessTier::Read,
        Some(AppCategory::Terminal) => AccessTier::Click,
        None => AccessTier::Full,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categorizes_restricted_apps_and_computes_default_tiers() {
        assert_eq!(
            default_tier(categorize("com.apple.Safari", "Safari")),
            AccessTier::Read
        );
        assert_eq!(
            default_tier(categorize("com.mitchellh.ghostty", "Ghostty")),
            AccessTier::Click
        );
        assert_eq!(
            default_tier(categorize("com.apple.calculator", "Calculator")),
            AccessTier::Full
        );
    }

    #[test]
    fn enforces_app_grants_monotonic_upgrades_and_key_flags() {
        let mut state = AccessState::default();
        assert_eq!(
            state.check("Safari", AccessTier::Read).unwrap_err().0,
            "app_not_allowed"
        );
        state.grant_app("com.apple.Safari".into(), "Safari".into(), AccessTier::Read);
        assert!(state.check("Safari", AccessTier::Read).is_ok());
        assert_eq!(
            state.check("Safari", AccessTier::Full).unwrap_err().0,
            "tier_insufficient"
        );
        // Re-granting a lower tier never downgrades an already approved higher tier.
        state.grant_app("com.apple.Safari".into(), "Safari".into(), AccessTier::Full);
        state.grant_app("com.apple.Safari".into(), "Safari".into(), AccessTier::Read);
        assert_eq!(
            state
                .check("com.apple.Safari", AccessTier::Full)
                .unwrap()
                .tier,
            AccessTier::Full
        );

        assert_eq!(
            check_press_key("super+q", state.flags, KeyPlatform::Darwin)
                .unwrap_err()
                .0,
            "system_key_combo"
        );
        assert_eq!(
            check_press_key("super+c", state.flags, KeyPlatform::Darwin)
                .unwrap_err()
                .0,
            "clipboard_not_granted"
        );
        state.merge_flags(false, true, true);
        assert!(check_press_key("super+q", state.flags, KeyPlatform::Darwin).is_ok());
        assert!(check_press_key("super+c", state.flags, KeyPlatform::Darwin).is_ok());
        assert_eq!(
            check_press_key("super+v", state.flags, KeyPlatform::Darwin)
                .unwrap_err()
                .0,
            "clipboard_not_granted"
        );
    }
}
