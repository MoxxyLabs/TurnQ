//! Per-chat typed graph working memory (`memory_save` / `memory_recall`).
//!
//! Stores structured, linked memory nodes outside the conversation window so:
//! - Context compaction does not erase key facts, architecture decisions, or fixes.
//! - The model can retrieve targeted subgraphs (1-2 hops) on demand without bloating
//!   normal turns or breaking `llama.cpp` KV prefix caching.
//! - Deterministic tool facts (`tool_verified`) are distinguished from model notes
//!   (`model`), and outdated or hallucinated nodes can be invalidated or superseded.
//!
//! Backward compatible with schema v1 `.memory.json` session files.

use crate::session_store;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const TOOL_SAVE: &str = "memory_save";
pub const TOOL_RECALL: &str = "memory_recall";
pub const COMPACTION_HEADER: &str =
    "Saved chat memory graph (call `memory_recall` with a key or query to traverse details):";

const SCHEMA_VERSION: u32 = 2;
const MAX_ENTRIES: usize = 64;
const MAX_AUTO_COMPACTION_SNAPSHOTS: usize = 6;
const AUTO_COMPACTION_PREFIX: &str = "compaction-";
pub const INITIAL_CONTEXT_KEY: &str = "initial-context";
pub const WORKSPACE_EDITS_KEY: &str = "workspace-edits";
pub const VERIFIED_CHECKS_KEY: &str = "verified-checks";
const MAX_KEY_CHARS: usize = 64;
const MAX_CONTENT_BYTES: usize = 4 * 1024;
const MAX_TAGS_PER_NODE: usize = 8;
const MAX_EDGES_PER_NODE: usize = 16;
const PREVIEW_CHARS: usize = 80;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Fact,
    Decision,
    File,
    BugFix,
    Constraint,
    Context,
    #[default]
    Note,
}

impl MemoryKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fact" => Some(Self::Fact),
            "decision" | "arch" | "architecture" => Some(Self::Decision),
            "file" | "file_map" | "symbol" => Some(Self::File),
            "bug_fix" | "bugfix" | "fix" | "error" => Some(Self::BugFix),
            "constraint" | "rule" | "requirement" => Some(Self::Constraint),
            "context" | "summary" => Some(Self::Context),
            "note" | "general" => Some(Self::Note),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::Decision => "decision",
            Self::File => "file",
            Self::BugFix => "bug_fix",
            Self::Constraint => "constraint",
            Self::Context => "context",
            Self::Note => "note",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemorySource {
    ToolVerified,
    User,
    #[default]
    Model,
}

impl MemorySource {
    pub fn label(self) -> &'static str {
        match self {
            Self::ToolVerified => "tool_verified",
            Self::User => "user",
            Self::Model => "model",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Self::ToolVerified => "✓",
            Self::User => "◆",
            Self::Model => "○",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryRelation {
    #[default]
    RelatesTo,
    DependsOn,
    Supersedes,
    Contradicts,
    PartOf,
    References,
}

impl MemoryRelation {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "depends_on" | "depends" | "requires" => Self::DependsOn,
            "supersedes" | "replaces" => Self::Supersedes,
            "contradicts" | "conflicts" => Self::Contradicts,
            "part_of" | "belongs_to" | "child_of" => Self::PartOf,
            "references" | "refs" | "mentions" => Self::References,
            _ => Self::RelatesTo,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RelatesTo => "relates_to",
            Self::DependsOn => "depends_on",
            Self::Supersedes => "supersedes",
            Self::Contradicts => "contradicts",
            Self::PartOf => "part_of",
            Self::References => "references",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEdge {
    pub target: String,
    #[serde(default)]
    pub relation: MemoryRelation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub key: String,
    pub content: String,
    pub updated_at_ms: u64,
    #[serde(default)]
    pub kind: MemoryKind,
    #[serde(default)]
    pub source: MemorySource,
    #[serde(default = "default_true")]
    pub active: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edges: Vec<MemoryEdge>,
}

impl MemoryEntry {
    fn new(key: String, content: String, kind: MemoryKind, source: MemorySource) -> Self {
        Self {
            key,
            content,
            updated_at_ms: session_store::now_ms(),
            kind,
            source,
            active: true,
            tags: Vec::new(),
            edges: Vec::new(),
        }
    }

    fn add_edge(&mut self, target: String, relation: MemoryRelation) {
        if target == self.key || target.is_empty() {
            return;
        }
        if let Some(existing) = self.edges.iter_mut().find(|e| e.target == target) {
            existing.relation = relation;
            return;
        }
        if self.edges.len() < MAX_EDGES_PER_NODE {
            self.edges.push(MemoryEdge { target, relation });
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedMemory {
    version: u32,
    session_id: String,
    entries: Vec<MemoryEntry>,
}

#[derive(Debug, Default, Clone)]
pub struct ChatMemory {
    session_id: Option<String>,
    entries: BTreeMap<String, MemoryEntry>,
}

impl ChatMemory {
    pub fn bind_session(&mut self, session_id: String) {
        self.session_id = Some(session_id);
    }

    pub fn load_for_session(&mut self, session_id: String) -> usize {
        self.session_id = Some(session_id.clone());
        self.entries.clear();
        if let Some(loaded) = load(&session_id) {
            for entry in loaded {
                self.entries.insert(entry.key.clone(), entry);
            }
        }
        self.entries.len()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        if let Some(id) = &self.session_id {
            delete(id);
        }
    }

    /// Capture the chat's original initial request/context once and pin it as the
    /// root `initial-context` node so it stays intact across any number of compactions.
    pub fn record_initial_context(&mut self, text: &str) -> bool {
        if self.entries.contains_key(INITIAL_CONTEXT_KEY) {
            return false;
        }
        let trimmed = text.trim();
        if trimmed.len() < 8 {
            return false;
        }
        let (stored, _) = truncate_utf8(trimmed, MAX_CONTENT_BYTES);
        self.entries.insert(
            INITIAL_CONTEXT_KEY.to_owned(),
            MemoryEntry::new(
                INITIAL_CONTEXT_KEY.to_owned(),
                stored,
                MemoryKind::Context,
                MemorySource::User,
            ),
        );
        self.persist();
        true
    }

    /// Deterministically record a verified file edit in the `workspace-edits` graph node.
    pub fn record_verified_edit(&mut self, rel_path: &str) {
        let trimmed = rel_path.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut lines: Vec<String> = self
            .entries
            .get(WORKSPACE_EDITS_KEY)
            .map(|e| {
                e.content
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let entry_line = format!("- {trimmed}");
        if !lines.iter().any(|l| l == &entry_line) {
            lines.push(entry_line);
            if lines.len() > 60 {
                let drop = lines.len() - 60;
                lines.drain(..drop);
            }
        }
        let content = lines.join("\n");
        let (stored, _) = truncate_utf8(&content, MAX_CONTENT_BYTES);
        let mut node = self.entries.remove(WORKSPACE_EDITS_KEY).unwrap_or_else(|| {
            MemoryEntry::new(
                WORKSPACE_EDITS_KEY.to_owned(),
                String::new(),
                MemoryKind::File,
                MemorySource::ToolVerified,
            )
        });
        node.content = stored;
        node.kind = MemoryKind::File;
        node.source = MemorySource::ToolVerified;
        node.active = true;
        node.updated_at_ms = session_store::now_ms();
        if self.entries.contains_key(INITIAL_CONTEXT_KEY) {
            node.add_edge(INITIAL_CONTEXT_KEY.to_owned(), MemoryRelation::PartOf);
        }
        self.entries.insert(WORKSPACE_EDITS_KEY.to_owned(), node);
        self.persist();
    }

    /// Deterministically record a verified build/test/check command result.
    pub fn record_verified_check(&mut self, command: &str, passed: bool) {
        let trimmed = command.trim();
        if trimmed.is_empty() || trimmed.len() > 240 {
            return;
        }
        let status = if passed { "PASS" } else { "FAIL" };
        let new_line = format!("- [{status}] {trimmed}");
        let mut lines: Vec<String> = self
            .entries
            .get(VERIFIED_CHECKS_KEY)
            .map(|e| {
                e.content
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !l.ends_with(trimmed))
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        lines.push(new_line);
        if lines.len() > 20 {
            let drop = lines.len() - 20;
            lines.drain(..drop);
        }
        let (stored, _) = truncate_utf8(&lines.join("\n"), MAX_CONTENT_BYTES);
        let mut node = self.entries.remove(VERIFIED_CHECKS_KEY).unwrap_or_else(|| {
            MemoryEntry::new(
                VERIFIED_CHECKS_KEY.to_owned(),
                String::new(),
                MemoryKind::Fact,
                MemorySource::ToolVerified,
            )
        });
        node.content = stored;
        node.kind = MemoryKind::Fact;
        node.source = MemorySource::ToolVerified;
        node.active = true;
        node.updated_at_ms = session_store::now_ms();
        if self.entries.contains_key(INITIAL_CONTEXT_KEY) {
            node.add_edge(INITIAL_CONTEXT_KEY.to_owned(), MemoryRelation::PartOf);
        }
        self.entries.insert(VERIFIED_CHECKS_KEY.to_owned(), node);
        self.persist();
    }

    /// Automatically persist a lossless snapshot of a compaction summary under
    /// `compaction-1`, `compaction-2`, ... Always pins `compaction-1` as the primary
    /// anchor and links newer snapshots in the graph.
    pub fn record_compaction_snapshot(&mut self, summary: &str) -> Option<String> {
        let trimmed = summary.trim();
        if trimmed.len() < 24 {
            return None;
        }
        let mut auto_nums: Vec<usize> = self
            .entries
            .keys()
            .filter_map(|k| {
                k.strip_prefix(AUTO_COMPACTION_PREFIX)?
                    .parse::<usize>()
                    .ok()
            })
            .collect();
        auto_nums.sort_unstable();
        while auto_nums.len() >= MAX_AUTO_COMPACTION_SNAPSHOTS {
            let drop_pos = auto_nums.iter().position(|&n| n > 1).unwrap_or(0);
            let oldest = auto_nums.remove(drop_pos);
            self.entries
                .remove(&format!("{AUTO_COMPACTION_PREFIX}{oldest}"));
        }
        if self.entries.len() >= MAX_ENTRIES {
            if let Some(drop_pos) = auto_nums.iter().position(|&n| n > 1) {
                let oldest = auto_nums.remove(drop_pos);
                self.entries
                    .remove(&format!("{AUTO_COMPACTION_PREFIX}{oldest}"));
            } else {
                return None;
            }
        }
        let prev_num = auto_nums.last().copied();
        let next_num = prev_num.unwrap_or(0).saturating_add(1);
        let key = format!("{AUTO_COMPACTION_PREFIX}{next_num}");
        let (stored, _) = truncate_utf8(trimmed, MAX_CONTENT_BYTES);
        let mut node = MemoryEntry::new(
            key.clone(),
            stored,
            MemoryKind::Context,
            MemorySource::ToolVerified,
        );
        if self.entries.contains_key(INITIAL_CONTEXT_KEY) {
            node.add_edge(INITIAL_CONTEXT_KEY.to_owned(), MemoryRelation::PartOf);
        }
        if let Some(prev) = prev_num {
            node.add_edge(
                format!("{AUTO_COMPACTION_PREFIX}{prev}"),
                MemoryRelation::Supersedes,
            );
        }
        self.entries.insert(key.clone(), node);
        self.persist();
        Some(key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn active_len(&self) -> usize {
        self.entries.values().filter(|e| e.active).count()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> Vec<MemoryEntry> {
        self.entries.values().cloned().collect()
    }

    pub fn remove(&mut self, raw_key: &str) -> bool {
        let Some(key) = normalize_key(raw_key) else {
            return false;
        };
        let removed = self.entries.remove(&key).is_some();
        if removed {
            // Prune dangling edges pointing to the removed node.
            for entry in self.entries.values_mut() {
                entry.edges.retain(|e| e.target != key);
            }
            self.persist();
        }
        removed
    }

    /// Mark a node inactive without deleting it so outdated or hallucinated notes
    /// stop showing up in default recalls.
    pub fn invalidate(&mut self, raw_key: &str) -> bool {
        let Some(key) = normalize_key(raw_key) else {
            return false;
        };
        let Some(entry) = self.entries.get_mut(&key) else {
            return false;
        };
        if !entry.active {
            return false;
        }
        entry.active = false;
        entry.updated_at_ms = session_store::now_ms();
        self.persist();
        true
    }

    fn persist(&self) {
        let Some(id) = &self.session_id else {
            return;
        };
        if self.entries.is_empty() {
            delete(id);
            return;
        }
        let entries: Vec<MemoryEntry> = self.entries.values().cloned().collect();
        if let Err(err) = save(id, &entries) {
            crate::logging::warn("memory", &format!("failed to persist chat memory: {err}"));
        }
    }

    /// Execute `memory_save(key, content, kind?, tags?, links?, supersedes?, invalidate?)`.
    pub fn execute_save(&mut self, args: &Value) -> Value {
        let Some(raw_key) = args.get("key").and_then(Value::as_str) else {
            return json!({"error": "memory_save requires a string `key`."});
        };
        let Some(key) = normalize_key(raw_key) else {
            return json!({"error": "Invalid memory key. Use a short non-empty label like 'arch' or 'test-cmd'."});
        };

        if args
            .get("invalidate")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            let changed = self.invalidate(&key);
            return json!({
                "ok": true,
                "action": if changed { "invalidated" } else { "not_found_or_already_inactive" },
                "key": key,
                "active_entries": self.active_len(),
                "total_entries": self.entries.len(),
            });
        }

        let Some(content_raw) = args.get("content").and_then(Value::as_str) else {
            return json!({"error": "memory_save requires a string `content` (empty string deletes the key)."});
        };
        let content = content_raw.trim();
        if content.is_empty() {
            let deleted = self.remove(&key);
            return json!({
                "ok": true,
                "action": if deleted { "deleted" } else { "not_found" },
                "key": key,
                "active_entries": self.active_len(),
                "total_entries": self.entries.len(),
            });
        }
        if !self.entries.contains_key(&key) && self.entries.len() >= MAX_ENTRIES {
            // Prefer evicting an inactive node first before refusing.
            if let Some(evict_key) = self
                .entries
                .values()
                .filter(|e| !e.active)
                .min_by_key(|e| e.updated_at_ms)
                .map(|e| e.key.clone())
            {
                self.entries.remove(&evict_key);
            } else {
                return json!({
                    "error": format!(
                        "Chat memory graph is full ({MAX_ENTRIES} nodes). Overwrite an existing key, invalidate an old one, or delete one with empty content."
                    )
                });
            }
        }

        let (stored, truncated) = truncate_utf8(content, MAX_CONTENT_BYTES);
        let updated = self.entries.contains_key(&key);
        let bytes = stored.len();

        let existing = self.entries.get(&key).cloned();
        let kind = args
            .get("kind")
            .and_then(Value::as_str)
            .and_then(MemoryKind::parse)
            .or_else(|| existing.as_ref().map(|e| e.kind))
            .unwrap_or(MemoryKind::Note);

        let mut tags = existing
            .as_ref()
            .map(|e| e.tags.clone())
            .unwrap_or_default();
        if let Some(raw_tags) = args.get("tags").and_then(Value::as_array) {
            tags.clear();
            for t in raw_tags {
                if let Some(norm) = t.as_str().and_then(normalize_key) {
                    if !tags.contains(&norm) && tags.len() < MAX_TAGS_PER_NODE {
                        tags.push(norm);
                    }
                }
            }
        }

        let mut node = MemoryEntry {
            key: key.clone(),
            content: stored,
            updated_at_ms: session_store::now_ms(),
            kind,
            source: MemorySource::Model,
            active: true,
            tags,
            edges: existing.map(|e| e.edges).unwrap_or_default(),
        };

        if let Some(links) = args.get("links").and_then(Value::as_array) {
            for link in links {
                if let Some(target_raw) = link
                    .as_str()
                    .or_else(|| link.get("target").and_then(Value::as_str))
                {
                    if let Some(target) = normalize_key(target_raw) {
                        let relation = link
                            .get("relation")
                            .and_then(Value::as_str)
                            .map(MemoryRelation::parse)
                            .unwrap_or(MemoryRelation::RelatesTo);
                        node.add_edge(target, relation);
                    }
                }
            }
        }

        let mut superseded_key = None;
        if let Some(sup_raw) = args.get("supersedes").and_then(Value::as_str) {
            if let Some(sup_key) = normalize_key(sup_raw) {
                if sup_key != key {
                    node.add_edge(sup_key.clone(), MemoryRelation::Supersedes);
                    if let Some(old) = self.entries.get_mut(&sup_key) {
                        old.active = false;
                        old.updated_at_ms = session_store::now_ms();
                    }
                    superseded_key = Some(sup_key);
                }
            }
        }

        let edge_count = node.edges.len();
        self.entries.insert(key.clone(), node);
        self.persist();

        let mut payload = json!({
            "ok": true,
            "action": if updated { "updated" } else { "saved" },
            "key": key,
            "kind": kind.label(),
            "bytes": bytes,
            "edges": edge_count,
            "active_entries": self.active_len(),
            "total_entries": self.entries.len(),
        });
        if let Some(sup) = superseded_key {
            payload["superseded"] = json!(sup);
        }
        if truncated {
            payload["truncated"] = json!(true);
        }
        payload
    }

    /// Execute `memory_recall(key?, query?, kind?, depth?, include_inactive?)`.
    pub fn execute_recall(&self, args: &Value) -> Value {
        if self.entries.is_empty() {
            return json!({
                "entries": [],
                "total_entries": 0,
                "note": "No notes saved in this chat's memory graph yet."
            });
        }

        let include_inactive = args
            .get("include_inactive")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let depth = args
            .get("depth")
            .and_then(Value::as_u64)
            .map(|d| d as usize)
            .unwrap_or(1)
            .clamp(0, 2);
        let kind_filter = args
            .get("kind")
            .and_then(Value::as_str)
            .and_then(MemoryKind::parse);

        if let Some(raw_key) = args
            .get("key")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(norm) = normalize_key(raw_key) {
                if let Some(entry) = self.entries.get(&norm) {
                    let neighbors = self.traverse_neighbors(&norm, depth, include_inactive);
                    return json!({
                        "found": true,
                        "key": entry.key,
                        "kind": entry.kind.label(),
                        "source": entry.source.label(),
                        "active": entry.active,
                        "tags": entry.tags,
                        "content": entry.content,
                        "edges": serialize_edges(&entry.edges),
                        "neighbors": neighbors,
                        "total_entries": self.entries.len(),
                    });
                }
            }
            let available: Vec<Value> = self
                .entries
                .values()
                .filter(|e| include_inactive || e.active)
                .map(|e| {
                    json!({
                        "key": e.key,
                        "kind": e.kind.label(),
                        "source": e.source.label(),
                        "preview": preview(&e.content),
                    })
                })
                .collect();
            return json!({
                "found": false,
                "key": raw_key,
                "available_keys": available,
                "total_entries": self.entries.len(),
            });
        }

        if let Some(query) = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let terms: Vec<String> = query
                .split_whitespace()
                .map(|w| w.to_ascii_lowercase())
                .filter(|w| !w.is_empty())
                .collect();
            let mut scored: Vec<(usize, &MemoryEntry)> = self
                .entries
                .values()
                .filter(|entry| include_inactive || entry.active)
                .filter(|entry| kind_filter.is_none_or(|k| entry.kind == k))
                .filter_map(|entry| {
                    let hay_key = entry.key.to_ascii_lowercase();
                    let hay_body = entry.content.to_ascii_lowercase();
                    let hay_tags = entry.tags.join(" ");
                    let mut score: usize = terms
                        .iter()
                        .map(|t| {
                            let mut s = 0;
                            if hay_key.contains(t) {
                                s += 4;
                            }
                            if hay_tags.contains(t) {
                                s += 3;
                            }
                            if hay_body.contains(t) {
                                s += 1;
                            }
                            s
                        })
                        .sum();
                    if score > 0 && entry.source == MemorySource::ToolVerified {
                        score += 1;
                    }
                    (score > 0).then_some((score, entry))
                })
                .collect();
            scored.sort_by(|(sa, ea), (sb, eb)| sb.cmp(sa).then_with(|| ea.key.cmp(&eb.key)));
            let matches: Vec<Value> = scored
                .into_iter()
                .take(8)
                .map(|(_, e)| {
                    let mut item = json!({
                        "key": e.key,
                        "kind": e.kind.label(),
                        "source": e.source.label(),
                        "active": e.active,
                        "content": e.content,
                    });
                    if !e.tags.is_empty() {
                        item["tags"] = json!(e.tags);
                    }
                    if depth > 0 {
                        let linked = self.traverse_neighbors(&e.key, 1, include_inactive);
                        if !linked.is_empty() {
                            item["neighbors"] = json!(linked);
                        }
                    }
                    item
                })
                .collect();
            return json!({
                "query": query,
                "matches": matches,
                "total_entries": self.entries.len(),
            });
        }

        let keys: Vec<Value> = self
            .entries
            .values()
            .filter(|e| include_inactive || e.active)
            .filter(|e| kind_filter.is_none_or(|k| e.kind == k))
            .map(|e| {
                json!({
                    "key": e.key,
                    "kind": e.kind.label(),
                    "source": e.source.label(),
                    "active": e.active,
                    "edges": e.edges.len(),
                    "preview": preview(&e.content),
                    "bytes": e.content.len(),
                })
            })
            .collect();
        let inactive_count = self.entries.values().filter(|e| !e.active).count();
        json!({
            "entries": keys,
            "active_entries": self.active_len(),
            "inactive_entries": inactive_count,
            "total_entries": self.entries.len(),
        })
    }

    /// Breadth-first traversal of connected nodes (both outgoing and incoming edges).
    fn traverse_neighbors(
        &self,
        start: &str,
        max_depth: usize,
        include_inactive: bool,
    ) -> Vec<Value> {
        if max_depth == 0 {
            return Vec::new();
        }
        let mut visited: BTreeSet<String> = BTreeSet::new();
        visited.insert(start.to_owned());
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        queue.push_back((start.to_owned(), 0));
        let mut out = Vec::new();

        while let Some((cur, dist)) = queue.pop_front() {
            if dist >= max_depth || out.len() >= 10 {
                break;
            }
            // Outgoing edges from `cur`
            if let Some(node) = self.entries.get(&cur) {
                for edge in &node.edges {
                    if !visited.insert(edge.target.clone()) {
                        continue;
                    }
                    if let Some(target_node) = self.entries.get(&edge.target) {
                        if !include_inactive && !target_node.active {
                            continue;
                        }
                        out.push(json!({
                            "key": target_node.key,
                            "via": format!("{} -> {}", edge.relation.label(), target_node.key),
                            "hop": dist + 1,
                            "kind": target_node.kind.label(),
                            "source": target_node.source.label(),
                            "preview": preview(&target_node.content),
                        }));
                        queue.push_back((target_node.key.clone(), dist + 1));
                    }
                }
            }
            // Incoming edges pointing to `cur`
            for candidate in self.entries.values() {
                if !include_inactive && !candidate.active {
                    continue;
                }
                for edge in &candidate.edges {
                    if edge.target == cur && visited.insert(candidate.key.clone()) {
                        out.push(json!({
                            "key": candidate.key,
                            "via": format!("{} <- {}", candidate.key, edge.relation.label()),
                            "hop": dist + 1,
                            "kind": candidate.kind.label(),
                            "source": candidate.source.label(),
                            "preview": preview(&candidate.content),
                        }));
                        queue.push_back((candidate.key.clone(), dist + 1));
                    }
                }
            }
        }
        out
    }

    /// Compact active-node index appended to compaction and Goal Mode handoff summaries.
    /// Keeps normal-turn KV prefix cache untouched while preventing amnesia after compaction.
    pub fn compaction_index(&self) -> Option<String> {
        let active_nodes: Vec<&MemoryEntry> = self.entries.values().filter(|e| e.active).collect();
        if active_nodes.is_empty() {
            return None;
        }
        const MAX_INDEX_BYTES: usize = 1800;
        let mut out = format!("{COMPACTION_HEADER}\n");
        let ordered: Vec<&MemoryEntry> = self
            .entries
            .get(INITIAL_CONTEXT_KEY)
            .filter(|e| e.active)
            .into_iter()
            .chain(
                active_nodes
                    .into_iter()
                    .filter(|e| e.key != INITIAL_CONTEXT_KEY),
            )
            .collect();
        let total = ordered.len();
        for (idx, entry) in ordered.into_iter().enumerate() {
            let links_tag = if entry.edges.is_empty() {
                String::new()
            } else {
                let targets: Vec<&str> = entry
                    .edges
                    .iter()
                    .take(3)
                    .map(|e| e.target.as_str())
                    .collect();
                format!(" [→ {}]", targets.join(", "))
            };
            let line = format!(
                "- {} [{}|{}] {}: {}{}\n",
                entry.source.icon(),
                entry.kind.label(),
                entry.source.label(),
                entry.key,
                preview(&entry.content),
                links_tag
            );
            if out.len() + line.len() > MAX_INDEX_BYTES && idx > 0 {
                let remaining = total - idx;
                out.push_str(&format!(
                    "- ... ({remaining} more active nodes; call `memory_recall` with no args to list all)\n"
                ));
                break;
            }
            out.push_str(&line);
        }
        Some(out.trim_end().to_owned())
    }

    /// Detailed view of a single memory graph node (with outgoing & incoming links).
    pub fn format_node_detail(&self, raw_key: &str) -> Option<String> {
        let key = normalize_key(raw_key)?;
        let entry = self.entries.get(&key)?;
        let status = if entry.active { "active" } else { "inactive" };
        let mut out = format!(
            "{} {} [{} · {} · {}]\n",
            entry.source.icon(),
            entry.key,
            entry.kind.label(),
            entry.source.label(),
            status
        );
        if !entry.tags.is_empty() {
            out.push_str(&format!("  Tags     {}\n", entry.tags.join(", ")));
        }
        if !entry.edges.is_empty() {
            let links: Vec<String> = entry
                .edges
                .iter()
                .map(|e| format!("{} -> {}", e.relation.label(), e.target))
                .collect();
            out.push_str(&format!("  Links    {}\n", links.join(" · ")));
        }
        let backlinks: Vec<String> = self
            .entries
            .values()
            .filter_map(|other| {
                other
                    .edges
                    .iter()
                    .find(|e| e.target == entry.key)
                    .map(|e| format!("{} ({})", other.key, e.relation.label()))
            })
            .collect();
        if !backlinks.is_empty() {
            out.push_str(&format!("  Backlink {}\n", backlinks.join(" · ")));
        }
        out.push('\n');
        out.push_str(&entry.content);
        Some(out)
    }

    /// Human-readable output for `/memory`.
    pub fn format_summary(&self) -> String {
        format_entries_summary(self.entries.values())
    }
}

fn serialize_edges(edges: &[MemoryEdge]) -> Vec<Value> {
    edges
        .iter()
        .map(|e| json!({"target": e.target, "relation": e.relation.label()}))
        .collect()
}

pub fn count_for_session(session_id: &str) -> usize {
    load(session_id).map_or(0, |entries| entries.iter().filter(|e| e.active).count())
}

pub fn format_summary_for_session(session_id: &str) -> String {
    let entries = load(session_id).unwrap_or_default();
    format_entries_summary(entries.iter())
}

fn format_entries_summary<'a>(entries: impl ExactSizeIterator<Item = &'a MemoryEntry>) -> String {
    let items: Vec<&MemoryEntry> = entries.collect();
    if items.is_empty() {
        return "Chat memory graph is empty. The model can save linked nodes with memory_save (cleared on /new)."
            .to_owned();
    }
    let active = items.iter().filter(|e| e.active).count();
    let inactive = items.len().saturating_sub(active);
    let edges_total: usize = items.iter().map(|e| e.edges.len()).sum();
    let inactive_note = if inactive > 0 {
        format!(", {inactive} inactive")
    } else {
        String::new()
    };
    let mut out = format!(
        "Chat memory graph ({active} active{inactive_note}, {edges_total} links; cleared on /new or /memory clear):"
    );
    for entry in items {
        let icon = if entry.active {
            entry.source.icon()
        } else {
            "✗"
        };
        let links = if entry.edges.is_empty() {
            String::new()
        } else {
            let joined: Vec<String> = entry
                .edges
                .iter()
                .take(4)
                .map(|e| format!("{}:{}", e.relation.label(), e.target))
                .collect();
            format!("\n    → {}", joined.join(" · "))
        };
        out.push_str(&format!(
            "\n  {icon} {} [{} · {} B]\n    {}{links}",
            entry.key,
            entry.kind.label(),
            entry.content.len(),
            preview_long(&entry.content, 140)
        ));
    }
    out.push_str("\n\nUse /memory rm KEY, /memory invalidate KEY, or /memory clear.");
    out
}

pub fn save_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_SAVE,
            "description": "Save, link, supersede, or invalidate a memory node.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": { "type": "string" },
                    "content": { "type": "string" },
                    "kind": { "type": "string" },
                    "links": { "type": "array" },
                    "supersedes": { "type": "string" }
                },
                "required": ["key"]
            }
        }
    })
}

pub fn recall_tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": TOOL_RECALL,
            "description": "Recall node + links by key, search, or list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": { "type": "string" },
                    "query": { "type": "string" }
                }
            }
        }
    })
}

fn normalize_key(raw: &str) -> Option<String> {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if out.chars().count() >= MAX_KEY_CHARS {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '/' | ':') {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch.is_whitespace() || ch == '-') && !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    (!out.is_empty()).then_some(out)
}

fn truncate_utf8(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (text[..end].to_owned(), true)
}

fn preview(content: &str) -> String {
    preview_long(content, PREVIEW_CHARS)
}

fn preview_long(content: &str, max_chars: usize) -> String {
    let single: String = content.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let trimmed: String = head.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", trimmed.trim_end())
    } else {
        head
    }
}

// ---------- Persistence (~/.turnq/sessions/<id>.memory.json) ----------

fn memory_path(session_id: &str) -> Option<PathBuf> {
    if session_id.is_empty()
        || !session_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
    {
        return None;
    }
    session_store::sessions_dir().map(|dir| dir.join(format!("{session_id}.memory.json")))
}

fn save(session_id: &str, entries: &[MemoryEntry]) -> Result<(), String> {
    let path =
        memory_path(session_id).ok_or_else(|| "Could not resolve chat memory path.".to_owned())?;
    save_to_path(&path, session_id, entries)
}

fn save_to_path(path: &Path, session_id: &str, entries: &[MemoryEntry]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create memory directory {}: {e}", parent.display()))?;
    }
    let payload = PersistedMemory {
        version: SCHEMA_VERSION,
        session_id: session_id.to_owned(),
        entries: entries.to_vec(),
    };
    let bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| format!("Cannot serialize chat memory: {e}"))?;
    let tmp = path.with_extension("memory.json.tmp");
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
    file.write_all(&bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot flush {}: {e}", tmp.display()))?;
    drop(file);
    fs::rename(&tmp, path).map_err(|e| format!("Cannot commit {}: {e}", path.display()))
}

fn load(session_id: &str) -> Option<Vec<MemoryEntry>> {
    let path = memory_path(session_id)?;
    load_from_path(&path)
}

fn load_from_path(path: &Path) -> Option<Vec<MemoryEntry>> {
    let raw = fs::read_to_string(path).ok()?;
    let parsed: PersistedMemory = serde_json::from_str(&raw).ok()?;
    Some(parsed.entries)
}

pub fn delete(session_id: &str) {
    if let Some(path) = memory_path(session_id) {
        let _ = fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_links_supersedes_traverses_and_invalidates_graph_nodes() {
        let mut mem = ChatMemory::default();
        assert!(mem.is_empty());
        assert!(mem.compaction_index().is_none());

        let r1 = mem.execute_save(&json!({
            "key": "Auth Flow",
            "kind": "decision",
            "tags": ["security", "jwt"],
            "content": "JWT tokens are validated in src/auth.rs using HS256."
        }));
        assert_eq!(r1["ok"], true);
        assert_eq!(r1["key"], "auth-flow");
        assert_eq!(r1["kind"], "decision");

        let r2 = mem.execute_save(&json!({
            "key": "test-cmd",
            "kind": "fact",
            "content": "cargo test --workspace --locked",
            "links": [{"target": "auth-flow", "relation": "relates_to"}]
        }));
        assert_eq!(r2["total_entries"], 2);
        assert_eq!(r2["edges"], 1);

        // Recalling auth-flow traverses the incoming link from test-cmd automatically.
        let exact = mem.execute_recall(&json!({"key": "Auth Flow", "depth": 1}));
        assert_eq!(exact["found"], true);
        let neighbors = exact["neighbors"].as_array().unwrap();
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0]["key"], "test-cmd");

        // Superseding replaces old node cleanly and marks it inactive.
        let r3 = mem.execute_save(&json!({
            "key": "auth-flow-v2",
            "kind": "decision",
            "content": "Migrated JWT validation to Ed25519.",
            "supersedes": "auth-flow"
        }));
        assert_eq!(r3["superseded"], "auth-flow");

        // Default query only returns active nodes (excludes superseded auth-flow).
        let searched = mem.execute_recall(&json!({"query": "jwt"}));
        let matches = searched["matches"].as_array().unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0]["key"], "auth-flow-v2");

        // Verified tool facts & edits link to initial-context and get marked tool_verified.
        mem.record_initial_context("Refactor authentication middleware.");
        mem.record_verified_edit("src/auth.rs");
        mem.record_verified_check("cargo test", true);
        let edits = mem.execute_recall(&json!({"key": WORKSPACE_EDITS_KEY}));
        assert_eq!(edits["source"], "tool_verified");
        assert!(edits["content"].as_str().unwrap().contains("src/auth.rs"));

        // Explicit invalidation hides a node from default recalls.
        let inv = mem.execute_save(&json!({"key": "test-cmd", "invalidate": true}));
        assert_eq!(inv["action"], "invalidated");
        let listed = mem.execute_recall(&json!({}));
        assert_eq!(listed["inactive_entries"], 2);

        // Empty content deletes a node and prunes dangling edges.
        let del = mem.execute_save(&json!({"key": "auth-flow-v2", "content": ""}));
        assert_eq!(del["action"], "deleted");

        mem.clear();
        assert!(mem.is_empty());
    }

    #[test]
    fn loads_legacy_v1_memory_json_seamlessly() {
        let dir = std::env::temp_dir().join(format!("turnq-mem-v1-{}", session_store::now_ms()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("sess.memory.json");
        let legacy = json!({
            "version": 1,
            "session_id": "sess",
            "entries": [
                {"key": "arch", "content": "Monorepo with Rust CLI", "updated_at_ms": 123}
            ]
        });
        fs::write(&path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        let loaded = load_from_path(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].key, "arch");
        assert_eq!(loaded[0].kind, MemoryKind::Note);
        assert_eq!(loaded[0].source, MemorySource::Model);
        assert!(loaded[0].active);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_compaction_snapshots_pin_initial_and_first_compaction() {
        let mut mem = ChatMemory::default();
        assert!(mem.record_initial_context("Build the TurnQ memory system with pinned anchors."));
        assert!(!mem.record_initial_context("Later follow-up message."));
        mem.execute_save(&json!({"key": "arch", "content": "Rust CLI monorepo"}));
        for i in 1..=8 {
            let key = mem
                .record_compaction_snapshot(&format!(
                    "Compaction summary number {i} with key file paths and test commands."
                ))
                .unwrap();
            assert_eq!(key, format!("compaction-{i}"));
        }
        assert_eq!(mem.len(), 8);
        assert_eq!(
            mem.execute_recall(&json!({"key": INITIAL_CONTEXT_KEY}))["found"],
            true
        );
        assert_eq!(mem.execute_recall(&json!({"key": "arch"}))["found"], true);
        assert_eq!(
            mem.execute_recall(&json!({"key": "compaction-1"}))["found"],
            true
        );
        assert_eq!(
            mem.execute_recall(&json!({"key": "compaction-2"}))["found"],
            false
        );
        assert_eq!(
            mem.execute_recall(&json!({"key": "compaction-4"}))["found"],
            true
        );
        assert_eq!(
            mem.execute_recall(&json!({"key": "compaction-8"}))["found"],
            true
        );
        let idx = mem.compaction_index().unwrap();
        let first_bullet = idx.lines().nth(1).unwrap();
        assert!(first_bullet.contains("initial-context:"), "{first_bullet}");
    }
}
