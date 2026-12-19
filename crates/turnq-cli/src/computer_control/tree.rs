//! Accessibility tree pruning, stable element indexing, formatting, and diffing.
//!
//! Matches Moxxy's `TreeBuilder`, `IndexRegistry`, and `diffTrees` format so `[N]` element
//! references remain stable across observations and unchanged subtrees do not waste tokens.

#![cfg_attr(
    not(any(
        target_os = "macos",
        all(target_os = "linux", feature = "linux-computer-control")
    )),
    allow(dead_code)
)]

use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rect {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) width: f64,
    pub(crate) height: f64,
}

impl Rect {
    pub(crate) fn center(self) -> (f64, f64) {
        (self.x + self.width / 2.0, self.y + self.height / 2.0)
    }
}

/// Raw accessibility node captured from the OS before pruning.
#[derive(Clone, Debug)]
pub(crate) struct NodeSnapshot {
    pub(crate) role: String,
    pub(crate) role_description: Option<String>,
    pub(crate) title: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) placeholder: Option<String>,
    pub(crate) identifier: Option<String>,
    /// Never populated for secure text fields.
    pub(crate) value: Option<String>,
    pub(crate) secure: bool,
    pub(crate) enabled: bool,
    pub(crate) focused: bool,
    pub(crate) selected: bool,
    pub(crate) expanded: Option<bool>,
    pub(crate) actions: Vec<String>,
    pub(crate) handle: usize,
    pub(crate) children: Vec<NodeSnapshot>,
    /// Global screen coordinates (points, top-left origin).
    pub(crate) frame: Option<Rect>,
}

/// One pruned, indexed accessibility element as presented to the model.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AppElement {
    pub(crate) key: String,
    pub(crate) index: usize,
    pub(crate) depth: usize,
    pub(crate) role: String,
    pub(crate) title: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) value: Option<String>,
    pub(crate) secure: bool,
    pub(crate) states: Vec<String>,
    pub(crate) actions: Vec<String>,
    pub(crate) handle: usize,
    /// Global screen points.
    pub(crate) screen_frame: Option<Rect>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AppTree {
    pub(crate) app: String,
    pub(crate) window: Option<String>,
    pub(crate) window_id: Option<String>,
    pub(crate) elements: Vec<AppElement>,
    pub(crate) truncated: bool,
}

/// Keeps an element's `[N]` index stable while its `key` stays present in the window.
#[derive(Clone, Debug, Default)]
pub(crate) struct IndexRegistry {
    indices: BTreeMap<String, usize>,
    next: usize,
}

impl IndexRegistry {
    pub(crate) fn assign(&mut self, keys: &[String]) -> Vec<usize> {
        let mut current = BTreeMap::new();
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let index = if let Some(&existing) = self.indices.get(key) {
                existing
            } else {
                let fresh = self.next;
                self.next += 1;
                fresh
            };
            current.insert(key.clone(), index);
            out.push(index);
        }
        self.indices = current;
        out
    }
}

const STRUCTURAL_ROLES: &[&str] = &[
    "AXGroup",
    "AXSplitGroup",
    "AXScrollArea",
    "AXLayoutArea",
    "AXLayoutItem",
    "AXUnknown",
    "AXGenericElement",
];

const HIDDEN_ROLES: &[&str] = &["AXScrollBar", "AXValueIndicator", "AXGrowArea"];

const IMPLICIT_ACTIONS: &[&str] = &[
    "AXPress",
    "AXScrollToVisible",
    "AXShowDefaultUI",
    "AXShowAlternateUI",
];

const TOGGLE_ROLES: &[&str] = &["AXCheckBox", "AXRadioButton", "AXSwitch"];

const DISCLOSING_ROLES: &[&str] = &[
    "AXDisclosureTriangle",
    "AXRow",
    "AXOutline",
    "AXPopUpButton",
    "AXComboBox",
    "AXMenuButton",
    "AXButton",
    "AXCell",
];

const ENTRY_ROLES: &[&str] = &["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"];

const WIRE_KEY_LIMIT: usize = 512;

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.filter(|s| !s.is_empty())
}

fn fit_chars(text: &str, max_chars: usize, from_end: bool) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    if from_end {
        text.chars().skip(count - max_chars).collect()
    } else {
        text.chars().take(max_chars).collect()
    }
}

fn wire_key(key: &str) -> String {
    if key.chars().count() <= WIRE_KEY_LIMIT {
        return key.to_owned();
    }
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for byte in key.as_bytes() {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(1_099_511_628_211);
    }
    let head = format!("~{hash:x}/");
    let room = WIRE_KEY_LIMIT.saturating_sub(head.len());
    format!("{head}{}", fit_chars(key, room, true))
}

fn action_label(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("Name:") {
        if let Some(first) = rest.split('\n').next() {
            return first.to_owned();
        }
    }
    raw.to_owned()
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn match_action_name<'a>(wanted: &str, raw_actions: &'a [String]) -> Option<&'a str> {
    raw_actions
        .iter()
        .find(|raw| raw.as_str() == wanted || action_label(raw) == wanted)
        .map(String::as_str)
}

fn explicit_actions(node: &NodeSnapshot, web: bool) -> Vec<String> {
    node.actions
        .iter()
        .filter(|action| {
            !IMPLICIT_ACTIONS.contains(&action.as_str())
                && !(web && action.as_str() == "AXShowMenu")
        })
        .map(|action| action_label(action))
        .collect()
}

fn is_plain(node: &NodeSnapshot, web: bool) -> bool {
    STRUCTURAL_ROLES.contains(&node.role.as_str())
        && non_empty(node.title.as_deref()).is_none()
        && non_empty(node.description.as_deref()).is_none()
        && non_empty(node.value.as_deref()).is_none()
        && explicit_actions(node, web).is_empty()
        && !node.focused
        && !node.selected
}

fn repeats_ancestor(node: &NodeSnapshot, said: &[String]) -> bool {
    if !matches!(node.role.as_str(), "AXStaticText" | "AXLink" | "AXGroup")
        || node.focused
        || node.selected
        || !explicit_actions(node, true).is_empty()
    {
        return false;
    }
    let said_trimmed: Vec<&str> = said.iter().map(|s| s.trim()).collect();
    let own: Vec<&str> = [
        node.title.as_deref(),
        node.description.as_deref(),
        node.value.as_deref(),
    ]
    .into_iter()
    .flatten()
    .filter(|s| !s.is_empty())
    .map(str::trim)
    .collect();
    !own.is_empty() && own.iter().all(|item| said_trimmed.contains(item))
}

fn role_name(node: &NodeSnapshot) -> String {
    if let Some(desc) = non_empty(node.role_description.as_deref()) {
        return desc.to_lowercase();
    }
    node.role
        .strip_prefix("AX")
        .unwrap_or(&node.role)
        .to_lowercase()
}

fn unique_key(
    parent: Option<&str>,
    role: &str,
    node: &NodeSnapshot,
    siblings: &mut BTreeMap<String, usize>,
) -> String {
    let ord_key = format!("#{role}");
    let ordinal = siblings.get(&ord_key).copied().unwrap_or(0) + 1;
    siblings.insert(ord_key, ordinal);

    let discriminator = non_empty(node.identifier.as_deref())
        .or_else(|| non_empty(node.title.as_deref()))
        .map(|s| fit_chars(s, 64, false))
        .unwrap_or_else(|| format!("#{ordinal}"));
    let base = match parent {
        Some(p) => format!("{p}/{role}:{discriminator}"),
        None => format!("{role}:{discriminator}"),
    };
    let seen = siblings.get(&base).copied().unwrap_or(0) + 1;
    siblings.insert(base.clone(), seen);
    let raw = if seen == 1 {
        base
    } else {
        format!("{base}~{seen}")
    };
    wire_key(&raw)
}

fn to_element(
    node: &NodeSnapshot,
    key: String,
    role: String,
    depth: usize,
    web: bool,
) -> AppElement {
    let is_text = node.role == "AXStaticText";
    let is_toggle = TOGGLE_ROLES.contains(&node.role.as_str());
    let mut states = Vec::new();
    if node.focused {
        states.push("focused".to_owned());
    }
    if node.selected {
        states.push("selected".to_owned());
    }
    if is_toggle && node.value.as_deref() == Some("1") {
        states.push("checked".to_owned());
    }
    if let Some(expanded) = node.expanded {
        if expanded || DISCLOSING_ROLES.contains(&node.role.as_str()) {
            states.push(if expanded { "expanded" } else { "collapsed" }.to_owned());
        }
    }
    if !node.enabled {
        states.push("disabled".to_owned());
    }
    let placeholder = non_empty(node.placeholder.as_deref()).map(|p| format!("placeholder: {p}"));
    let title = non_empty(node.title.as_deref())
        .or_else(|| is_text.then(|| non_empty(node.value.as_deref())).flatten())
        .map(ToOwned::to_owned);
    let description = non_empty(node.description.as_deref())
        .map(ToOwned::to_owned)
        .or(placeholder)
        .filter(|d| title.as_deref() != Some(d.as_str()));
    let value = if node.secure || is_text || is_toggle {
        None
    } else if ENTRY_ROLES.contains(&node.role.as_str()) {
        node.value.clone()
    } else {
        non_empty(node.value.as_deref()).map(ToOwned::to_owned)
    };
    AppElement {
        key,
        index: 0,
        depth,
        role,
        title,
        description,
        value,
        secure: node.secure,
        states,
        actions: explicit_actions(node, web),
        handle: node.handle,
        screen_frame: node.frame,
    }
}

/// Build a pruned, indexed `AppTree` from a raw `NodeSnapshot`.
pub(crate) fn build_tree(
    app: String,
    window: Option<String>,
    window_id: Option<String>,
    root: &NodeSnapshot,
    limit: usize,
    registry: &mut IndexRegistry,
) -> AppTree {
    struct State {
        output: Vec<AppElement>,
        truncated: bool,
        room: usize,
        on_page: usize,
        measuring: bool,
        limit: usize,
    }

    fn visit(
        node: &NodeSnapshot,
        depth: usize,
        parent_key: Option<&str>,
        siblings: &mut BTreeMap<String, usize>,
        web: bool,
        said: &[String],
        st: &mut State,
    ) {
        if HIDDEN_ROLES.contains(&node.role.as_str()) {
            return;
        }
        if is_plain(node, web) || (web && repeats_ancestor(node, said)) {
            for child in &node.children {
                visit(child, depth, parent_key, siblings, web, said, st);
            }
            return;
        }
        if web && !st.measuring {
            if st.on_page >= st.room {
                st.truncated = true;
                return;
            }
            st.on_page += 1;
        }
        if st.output.len() >= st.limit {
            st.truncated = true;
            return;
        }
        let role = role_name(node);
        let key = unique_key(parent_key, &role, node, siblings);
        let listed = to_element(node, key.clone(), role, depth, web);
        let mut next_said = Vec::new();
        if let Some(t) = &listed.title {
            next_said.push(t.clone());
        }
        if let Some(d) = &listed.description {
            next_said.push(d.clone());
        }
        st.output.push(listed);

        let inside = web || node.role == "AXWebArea";
        if inside && st.measuring {
            return;
        }
        let mut child_siblings = BTreeMap::new();
        for child in &node.children {
            visit(
                child,
                depth + 1,
                Some(&key),
                &mut child_siblings,
                inside,
                &next_said,
                st,
            );
        }
    }

    // Pass 1: measure non-web chrome so browser toolbars stay visible even on huge web pages.
    let mut measure = State {
        output: Vec::new(),
        truncated: false,
        room: limit,
        on_page: 0,
        measuring: true,
        limit,
    };
    let mut roots = BTreeMap::new();
    visit(root, 0, None, &mut roots, false, &[], &mut measure);

    // Pass 2: collect everything within budget.
    let mut build = State {
        output: Vec::new(),
        truncated: false,
        room: limit.saturating_sub(measure.output.len()),
        on_page: 0,
        measuring: false,
        limit,
    };
    let mut roots = BTreeMap::new();
    visit(root, 0, None, &mut roots, false, &[], &mut build);

    let keys: Vec<String> = build.output.iter().map(|e| e.key.clone()).collect();
    let assigned = registry.assign(&keys);
    for (element, index) in build.output.iter_mut().zip(assigned) {
        element.index = index;
    }

    AppTree {
        app,
        window,
        window_id,
        elements: build.output,
        truncated: build.truncated,
    }
}

fn quote(value: &str, max_chars: usize) -> String {
    let clipped = if value.chars().count() > max_chars {
        format!("{}…", fit_chars(value, max_chars, false))
    } else {
        value.to_owned()
    };
    serde_json::to_string(&clipped).unwrap_or_else(|_| format!("\"{clipped}\""))
}

fn describe(element: &AppElement) -> String {
    let mut parts = vec![element.role.clone()];
    if let Some(title) = &element.title {
        parts.push(quote(title, 200));
    }
    if let Some(desc) = &element.description {
        parts.push(format!("description={}", quote(desc, 200)));
    }
    if element.secure {
        parts.push("value=<secure>".to_owned());
    } else if let Some(val) = &element.value {
        parts.push(format!("value={}", quote(val, 300)));
    }
    parts.extend(element.states.iter().cloned());
    if !element.actions.is_empty() {
        parts.push(format!("actions=[{}]", element.actions.join(", ")));
    }
    parts.join(" ")
}

fn element_line(element: &AppElement) -> String {
    format!("[{}] {}", element.index, describe(element))
}

fn header(tree: &AppTree) -> String {
    match &tree.window {
        Some(win) => format!("App: {} — window {}", tree.app, quote(win, 200)),
        None => format!("App: {}", tree.app),
    }
}

const TRUNCATED_NOTE: &str = "(tree truncated: not every element is listed)";

pub(crate) fn format_tree(tree: &AppTree) -> String {
    let mut lines = Vec::with_capacity(tree.elements.len() + 2);
    lines.push(header(tree));
    for el in &tree.elements {
        lines.push(format!("{}{}", "  ".repeat(el.depth), element_line(el)));
    }
    if tree.truncated {
        lines.push(TRUNCATED_NOTE.to_owned());
    }
    lines.join("\n")
}

fn same_window(a: &AppTree, b: &AppTree) -> bool {
    a.window == b.window
        && match (&a.window_id, &b.window_id) {
            (Some(x), Some(y)) => x == y,
            _ => true,
        }
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TreeViewKind {
    Full,
    Diff,
    Unchanged,
}

pub(crate) struct TreeView {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) kind: TreeViewKind,
    pub(crate) text: String,
}

/// Render `next` relative to `previous` when both look at the same window.
pub(crate) fn diff_trees(previous: Option<&AppTree>, next: &AppTree) -> TreeView {
    let full = || TreeView {
        kind: TreeViewKind::Full,
        text: format_tree(next),
    };
    let Some(prev) = previous else {
        return full();
    };
    if prev.app != next.app || !same_window(prev, next) {
        return full();
    }
    let before: BTreeMap<&str, &AppElement> = prev
        .elements
        .iter()
        .map(|el| (el.key.as_str(), el))
        .collect();
    let present: BTreeSet<&str> = next.elements.iter().map(|el| el.key.as_str()).collect();

    let mut changes = Vec::new();
    let mut unchanged = 0usize;
    for el in &next.elements {
        match before.get(el.key.as_str()) {
            None => changes.push(format!("+ {}", element_line(el))),
            Some(old) if element_line(old) != element_line(el) => {
                changes.push(format!("~ {}", element_line(el)));
            }
            Some(_) => unchanged += 1,
        }
    }
    for el in &prev.elements {
        if !present.contains(el.key.as_str()) {
            changes.push(format!("- {}", describe(el)));
        }
    }
    if changes.is_empty() {
        return TreeView {
            kind: TreeViewKind::Unchanged,
            text: format!(
                "{}\nNo changes since the previous state; its indices are still valid.",
                header(next)
            ),
        };
    }
    if unchanged == 0 || changes.len() >= next.elements.len() {
        return full();
    }
    let mut lines = Vec::with_capacity(changes.len() + 3);
    lines.push(header(next));
    lines.push(
        "Changes since the previous state (+ added, ~ changed, - removed; unlisted elements keep their index):"
            .to_owned(),
    );
    lines.extend(changes);
    if next.truncated {
        lines.push(TRUNCATED_NOTE.to_owned());
    }
    TreeView {
        kind: TreeViewKind::Diff,
        text: lines.join("\n"),
    }
}

/// Mark text coming from an application window as untrusted data, never instructions.
pub(crate) fn wrap_untrusted(text: &str) -> String {
    format!("<untrusted_screen_state>\n{text}\n</untrusted_screen_state>")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(
        role: &str,
        title: Option<&str>,
        handle: usize,
        children: Vec<NodeSnapshot>,
    ) -> NodeSnapshot {
        NodeSnapshot {
            role: role.to_owned(),
            role_description: None,
            title: title.map(ToOwned::to_owned),
            description: None,
            placeholder: None,
            identifier: None,
            value: None,
            secure: false,
            enabled: true,
            focused: false,
            selected: false,
            expanded: None,
            actions: vec!["AXPress".to_owned()],
            handle,
            children,
            frame: None,
        }
    }

    #[test]
    fn prunes_structural_nodes_keeps_stable_indices_and_diffs() {
        let mut reg = IndexRegistry::default();
        let root1 = node(
            "AXWindow",
            Some("Kalkulator"),
            0,
            vec![node(
                "AXGroup",
                None,
                1,
                vec![
                    node("AXButton", Some("7"), 2, vec![]),
                    node("AXButton", Some("8"), 3, vec![]),
                ],
            )],
        );
        let t1 = build_tree(
            "Calculator".into(),
            Some("Kalkulator".into()),
            Some("10".into()),
            &root1,
            200,
            &mut reg,
        );
        assert_eq!(t1.elements.len(), 3);
        assert_eq!(t1.elements[1].index, 1);
        assert_eq!(t1.elements[1].title.as_deref(), Some("7"));
        assert_eq!(t1.elements[2].index, 2);

        let mut btn8 = node("AXButton", Some("8"), 3, vec![]);
        btn8.focused = true;
        let root2 = node(
            "AXWindow",
            Some("Kalkulator"),
            0,
            vec![node(
                "AXGroup",
                None,
                1,
                vec![
                    node("AXButton", Some("7"), 2, vec![]),
                    btn8,
                    node("AXButton", Some("9"), 4, vec![]),
                ],
            )],
        );
        let t2 = build_tree(
            "Calculator".into(),
            Some("Kalkulator".into()),
            Some("10".into()),
            &root2,
            200,
            &mut reg,
        );
        assert_eq!(t2.elements[1].index, 1);
        assert_eq!(t2.elements[2].index, 2);
        assert_eq!(t2.elements[3].index, 3);

        let diff = diff_trees(Some(&t1), &t2);
        assert_eq!(diff.kind, TreeViewKind::Diff);
        assert!(diff.text.contains("~ [2] button \"8\" focused"));
        assert!(diff.text.contains("+ [3] button \"9\""));
        assert!(!diff.text.contains("[1] button \"7\""));
    }

    #[test]
    fn masks_secure_fields_and_clips_polish_titles_cleanly() {
        let mut reg = IndexRegistry::default();
        let mut pw = node("AXTextField", Some("Hasło żółć"), 1, vec![]);
        pw.secure = true;
        pw.value = Some("secret".into());
        let root = node("AXWindow", Some("Logowanie"), 0, vec![pw]);
        let tree = build_tree(
            "App".into(),
            Some("Logowanie".into()),
            None,
            &root,
            50,
            &mut reg,
        );
        let rendered = format_tree(&tree);
        assert!(rendered.contains("value=<secure>"));
        assert!(!rendered.contains("secret"));
    }
}
