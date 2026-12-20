//! Snapshots for `/rewind`. After every turn TurnQ keeps the model's context and
//! what `edit_file` and `write_file` replaced during the turn, so a rewind returns
//! to the state after an earlier turn. Changes made through `run_command` or MCP
//! tools are not seen.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::session_store;

const SCHEMA_VERSION: u32 = 1;
// A larger file is noted but not copied, and rewinding cannot restore it.
const MAX_SAVED_BYTES: u64 = 8 * 1024 * 1024;
// The journal lives in memory, so it holds fewer steps and smaller files.
const MAX_JOURNAL_STEPS: usize = 32;
const MAX_JOURNAL_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// A file as it was before a turn first changed it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state")]
enum Original {
    Absent,
    Saved { sha256: String },
    NotSaved,
}

type TurnFiles = BTreeMap<PathBuf, Original>;

#[derive(Clone, Serialize, Deserialize)]
struct Snapshot {
    /// The model's context after the turn. Its last entry is the turn itself.
    context: Vec<String>,
    /// Files the turn changed, as they were before it.
    files: TurnFiles,
}

#[derive(Serialize, Deserialize)]
struct Persisted {
    version: u32,
    base: Vec<String>,
    snapshots: Vec<Snapshot>,
}

#[derive(Default)]
pub(crate) struct Timeline {
    /// Turns from before the first snapshot: empty for a new session, the loaded
    /// turns of one saved before snapshots existed. Each can only be dropped.
    base: Vec<String>,
    snapshots: Vec<Snapshot>,
    running: TurnFiles,
    dir: Option<PathBuf>,
    // Stored content while no session directory is bound.
    blobs: HashMap<String, Vec<u8>>,
}

/// The state after the last turn a rewind kept.
#[derive(Debug)]
pub(crate) struct Rewound {
    pub context: Vec<Vec<Value>>,
    /// The kept turns as they were added, for the screen. Compaction never
    /// shortened these.
    pub shown: Vec<Vec<Value>>,
    /// The first turn the rewind dropped.
    pub first_dropped: Option<Vec<Value>>,
    pub dropped: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Restored {
    pub written: Vec<PathBuf>,
    pub removed: Vec<PathBuf>,
    pub failed: Vec<(PathBuf, String)>,
}

impl Restored {
    pub(crate) fn changed(&self) -> usize {
        self.written.len() + self.removed.len()
    }
}

impl Timeline {
    pub(crate) fn bind_session(&mut self, session_id: &str) {
        self.clear();
        self.dir = rewind_dir(session_id);
    }

    /// Loads the snapshots of a resumed session. A session saved before snapshots
    /// existed starts from `history`.
    pub(crate) fn load_for_session(&mut self, session_id: &str, history: &[Vec<Value>]) {
        self.bind_session(session_id);
        let loaded = self
            .dir
            .as_ref()
            .and_then(|dir| fs::read(dir.join("index.json")).ok())
            .and_then(|raw| serde_json::from_slice::<Persisted>(&raw).ok())
            .filter(|persisted| persisted.version == SCHEMA_VERSION);
        match loaded {
            Some(persisted) => {
                self.base = persisted.base;
                self.snapshots = persisted.snapshots;
            }
            None => {
                self.base = self.store_turns(history);
                self.save();
            }
        }
    }

    /// Starts from `history` when nothing was recorded yet.
    pub(crate) fn adopt(&mut self, history: &[Vec<Value>]) {
        if self.dir.is_none() {
            // Nothing is recorded without a session, so the history is all there is.
            self.clear();
            self.base = self.store_turns(history);
        } else if self.base.is_empty() && self.snapshots.is_empty() && !history.is_empty() {
            self.base = self.store_turns(history);
            self.save();
        }
    }

    /// Forgets the conversation. Saved copies stay with the session they belong to.
    pub(crate) fn clear(&mut self) {
        self.base.clear();
        self.snapshots.clear();
        self.running.clear();
        self.blobs.clear();
    }

    /// Notes `path` as it is now, unless the running turn has already changed it.
    pub(crate) fn capture(&mut self, path: &Path) {
        if self.dir.is_none() || self.running.contains_key(path) {
            return;
        }
        let original = match fs::metadata(path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Original::Absent,
            Ok(meta) if meta.is_file() && meta.len() <= MAX_SAVED_BYTES => match fs::read(path) {
                Ok(bytes) => match self.store(bytes) {
                    Some(sha256) => Original::Saved { sha256 },
                    None => Original::NotSaved,
                },
                Err(_) => Original::NotSaved,
            },
            _ => Original::NotSaved,
        };
        self.running.insert(path.to_owned(), original);
    }

    /// Records the state after a turn: `history` ends with that turn.
    pub(crate) fn finish_turn(&mut self, history: &[Vec<Value>]) {
        if self.dir.is_none() {
            return;
        }
        let context = self.store_turns(history);
        let files = std::mem::take(&mut self.running);
        self.snapshots.push(Snapshot { context, files });
        self.save();
    }

    /// Turns a rewind can go back over.
    pub(crate) fn turns(&self) -> usize {
        self.base.len() + self.snapshots.len()
    }

    /// The turn at `index`, counted from the oldest, as it was added.
    pub(crate) fn turn(&self, index: usize) -> Option<Vec<Value>> {
        let sha256 = match index.checked_sub(self.base.len()) {
            None => self.base.get(index)?,
            Some(index) => self.snapshots.get(index)?.context.last()?,
        };
        self.load_turn(sha256)
    }

    /// Files the last `count` turns changed, in path order.
    pub(crate) fn changed_in_last(&self, count: usize) -> Vec<PathBuf> {
        let mut paths: Vec<_> = self
            .last_snapshots(count)
            .iter()
            .flat_map(|snapshot| snapshot.files.keys().cloned())
            .collect();
        paths.sort();
        paths.dedup();
        paths
    }

    /// Puts every file the last `count` turns changed back the way it was before
    /// the first of them.
    pub(crate) fn restore_files(&self, count: usize) -> Restored {
        let mut earliest = TurnFiles::new();
        for snapshot in self.last_snapshots(count).iter().rev() {
            earliest.extend(snapshot.files.clone());
        }
        let mut restored = Restored::default();
        for (path, original) in earliest {
            match self.put_back(&path, &original) {
                Ok(true) if original == Original::Absent => restored.removed.push(path),
                Ok(true) => restored.written.push(path),
                Ok(false) => {}
                Err(error) => restored.failed.push((path, error)),
            }
        }
        restored
    }

    /// Returns to the state after the turn before the last `count` turns and
    /// forgets those turns.
    pub(crate) fn rewind(&mut self, count: usize) -> Result<Rewound, String> {
        let total = self.turns();
        let dropped = count.min(total);
        let keep = total - dropped;
        let kept_snapshots = keep.saturating_sub(self.base.len());
        let kept_base = keep.min(self.base.len());
        let context = match kept_snapshots.checked_sub(1) {
            Some(last) => self.snapshots[last].context.clone(),
            None => self.base[..kept_base].to_vec(),
        };
        let shown: Vec<_> = self.base[..kept_base]
            .iter()
            .chain(
                self.snapshots[..kept_snapshots]
                    .iter()
                    .filter_map(|snapshot| snapshot.context.last()),
            )
            .cloned()
            .collect();
        let rewound = Rewound {
            context: self.load_turns(&context)?,
            shown: self.load_turns(&shown)?,
            first_dropped: self.turn(keep),
            dropped,
        };
        self.base.truncate(kept_base);
        self.snapshots.truncate(kept_snapshots);
        self.save();
        Ok(rewound)
    }

    fn last_snapshots(&self, count: usize) -> &[Snapshot] {
        &self.snapshots[self.snapshots.len().saturating_sub(count)..]
    }

    /// Whether `path` was changed back. `Ok(false)` when it already matched.
    fn put_back(&self, path: &Path, original: &Original) -> Result<bool, String> {
        match original {
            Original::Absent => match fs::remove_file(path) {
                Ok(()) => Ok(true),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
                Err(error) => Err(format!("cannot remove it: {error}")),
            },
            Original::NotSaved => Err("it was larger than 8 MiB or unreadable".into()),
            Original::Saved { sha256 } => {
                let bytes = self
                    .blob(sha256)
                    .ok_or_else(|| "its saved copy is missing".to_owned())?;
                if fs::read(path).is_ok_and(|current| current == bytes) {
                    return Ok(false);
                }
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).map_err(|error| format!("{error}"))?;
                }
                fs::write(path, bytes).map_err(|error| format!("cannot write it: {error}"))?;
                Ok(true)
            }
        }
    }

    fn store_turns(&mut self, turns: &[Vec<Value>]) -> Vec<String> {
        turns
            .iter()
            .map(|turn| {
                let stored = crate::images::strip_images_for_storage(turn);
                let bytes = serde_json::to_vec(&stored).unwrap_or_default();
                self.store(bytes).unwrap_or_default()
            })
            .collect()
    }

    fn load_turn(&self, sha256: &str) -> Option<Vec<Value>> {
        serde_json::from_slice(&self.blob(sha256)?).ok()
    }

    fn load_turns(&self, hashes: &[String]) -> Result<Vec<Vec<Value>>, String> {
        hashes
            .iter()
            .map(|sha256| {
                self.load_turn(sha256)
                    .ok_or_else(|| "A saved turn of this session is missing.".to_owned())
            })
            .collect()
    }

    fn store(&mut self, bytes: Vec<u8>) -> Option<String> {
        let sha256 = crate::hex::encode(&Sha256::digest(&bytes));
        match &self.dir {
            Some(dir) => write_blob(dir, &sha256, &bytes).ok()?,
            None => {
                self.blobs.insert(sha256.clone(), bytes);
            }
        }
        Some(sha256)
    }

    fn blob(&self, sha256: &str) -> Option<Vec<u8>> {
        match &self.dir {
            Some(dir) => fs::read(dir.join(sha256)).ok(),
            None => self.blobs.get(sha256).cloned(),
        }
    }

    fn save(&self) {
        let Some(dir) = &self.dir else {
            return;
        };
        let persisted = Persisted {
            version: SCHEMA_VERSION,
            base: self.base.clone(),
            snapshots: self.snapshots.clone(),
        };
        let Ok(bytes) = serde_json::to_vec(&persisted) else {
            return;
        };
        if let Err(error) = write_atomic(dir, "index.json", &bytes) {
            crate::logging::warn("rewind", &format!("index not saved: {error}"));
        }
    }
}

/// A file as it was before a tool step first changed it.
enum Before {
    Absent,
    Content(Vec<u8>),
    NotSaved,
}

struct Step {
    mark: usize,
    files: BTreeMap<PathBuf, Before>,
}

/// What `edit_file` and `write_file` replaced in the newest tool steps of the
/// running turn, so the steps of a loop can be taken back. Kept in memory and
/// only for the turn.
#[derive(Default)]
pub(crate) struct StepJournal {
    steps: VecDeque<Step>,
}

impl StepJournal {
    pub(crate) fn clear(&mut self) {
        self.steps.clear();
    }

    /// Starts a step. `mark` is the caller's own position for it.
    pub(crate) fn begin_step(&mut self, mark: usize) {
        if self.steps.len() >= MAX_JOURNAL_STEPS {
            self.steps.pop_front();
        }
        self.steps.push_back(Step {
            mark,
            files: BTreeMap::new(),
        });
    }

    /// Notes `path` as it is now, unless the running step has already changed it.
    pub(crate) fn capture(&mut self, path: &Path) {
        let Some(step) = self.steps.back_mut() else {
            return;
        };
        if step.files.contains_key(path) {
            return;
        }
        let before = match fs::metadata(path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Before::Absent,
            Ok(meta) if meta.is_file() && meta.len() <= MAX_JOURNAL_FILE_BYTES => {
                fs::read(path).map_or(Before::NotSaved, Before::Content)
            }
            _ => Before::NotSaved,
        };
        step.files.insert(path.to_owned(), before);
    }

    /// Puts every file the newest `count` steps changed back the way it was before
    /// the first of them and forgets those steps. Returns that step's mark. `None`,
    /// with nothing changed, when fewer steps are held or a file was not saved.
    pub(crate) fn undo(&mut self, count: usize) -> Option<(usize, Restored)> {
        let first = self.steps.len().checked_sub(count).filter(|_| count > 0)?;
        let dropped = self.steps.range(first..);
        if dropped
            .clone()
            .flat_map(|step| step.files.values())
            .any(|before| matches!(before, Before::NotSaved))
        {
            return None;
        }
        let mark = self.steps[first].mark;
        let mut earliest = BTreeMap::new();
        for step in self.steps.drain(first..).rev() {
            earliest.extend(step.files);
        }
        let mut restored = Restored::default();
        for (path, before) in earliest {
            let result = match &before {
                Before::Absent => match fs::remove_file(&path) {
                    Ok(()) => Ok(true),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
                    Err(error) => Err(format!("cannot remove it: {error}")),
                },
                Before::Content(bytes) if fs::read(&path).is_ok_and(|now| now == *bytes) => {
                    Ok(false)
                }
                Before::Content(bytes) => fs::write(&path, bytes)
                    .map(|()| true)
                    .map_err(|error| format!("cannot write it: {error}")),
                Before::NotSaved => unreachable!("checked above"),
            };
            match result {
                Ok(true) if matches!(before, Before::Absent) => restored.removed.push(path),
                Ok(true) => restored.written.push(path),
                Ok(false) => {}
                Err(error) => restored.failed.push((path, error)),
            }
        }
        Some((mark, restored))
    }
}

fn rewind_dir(session_id: &str) -> Option<PathBuf> {
    if session_id.is_empty()
        || !session_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return None;
    }
    session_store::sessions_dir().map(|dir| dir.join(format!("{session_id}.rewind")))
}

pub(crate) fn delete_for_session(session_id: &str) {
    if let Some(dir) = rewind_dir(session_id) {
        let _ = fs::remove_dir_all(dir);
    }
}

fn write_blob(dir: &Path, sha256: &str, bytes: &[u8]) -> Result<(), String> {
    if dir.join(sha256).is_file() {
        return Ok(());
    }
    write_atomic(dir, sha256, bytes)
}

fn write_atomic(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("Cannot create {}: {e}.", dir.display()))?;
    let mut rand = [0u8; 4];
    let _ = getrandom::fill(&mut rand);
    let tmp = dir.join(format!(".{name}-{:08x}.tmp", u32::from_ne_bytes(rand)));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("Cannot write {}: {e}.", tmp.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|e| format!("Cannot flush {}: {e}.", tmp.display()))?;
    drop(file);
    let target = dir.join(name);
    #[cfg(windows)]
    if target.exists() {
        let _ = fs::remove_file(&target);
    }
    fs::rename(&tmp, &target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Cannot save {}: {e}.", target.display())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct Dir(PathBuf);

    impl Dir {
        fn new(label: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "turnq-rewind-{label}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn bound(dir: &Dir) -> Timeline {
        Timeline {
            dir: Some(dir.0.join("store")),
            ..Timeline::default()
        }
    }

    fn turn(prompt: &str) -> Vec<Value> {
        vec![
            json!({"role": "user", "content": prompt}),
            json!({"role": "assistant", "content": format!("done {prompt}")}),
        ]
    }

    fn summary(text: &str) -> Vec<Value> {
        vec![json!({"role": "user", "content": format!("Earlier conversation:\n{text}")})]
    }

    fn edit(timeline: &mut Timeline, path: &Path, content: &str) {
        timeline.capture(path);
        fs::write(path, content).unwrap();
    }

    fn prompts(turns: &[Vec<Value>]) -> Vec<&str> {
        turns
            .iter()
            .map(|turn| turn[0]["content"].as_str().unwrap())
            .collect()
    }

    #[test]
    fn rewinding_past_a_compaction_returns_the_turns_it_summarised() {
        let dir = Dir::new("compaction");
        let mut timeline = bound(&dir);
        let mut history = Vec::new();
        for prompt in ["one", "two", "three"] {
            history.push(turn(prompt));
            timeline.finish_turn(&history);
        }
        // A compaction folds the first two turns into a summary.
        history = vec![summary("one and two"), turn("three"), turn("four")];
        timeline.finish_turn(&history);
        assert_eq!(timeline.turns(), 4);

        let rewound = timeline.rewind(2).unwrap();
        assert_eq!(rewound.dropped, 2);
        assert_eq!(prompts(&rewound.context), ["one", "two"]);
        assert_eq!(prompts(&rewound.shown), ["one", "two"]);
        assert_eq!(rewound.first_dropped.unwrap()[0]["content"], "three");
        assert_eq!(timeline.turns(), 2);

        let rewound = timeline.rewind(5).unwrap();
        assert_eq!(rewound.dropped, 2);
        assert!(rewound.context.is_empty() && rewound.shown.is_empty());
        assert_eq!(timeline.rewind(1).unwrap().dropped, 0);
    }

    #[test]
    fn a_compacted_context_stays_compacted_while_the_screen_shows_every_turn() {
        let dir = Dir::new("shown");
        let mut timeline = bound(&dir);
        let mut history = vec![turn("one")];
        timeline.finish_turn(&history);
        history = vec![summary("one"), turn("two")];
        timeline.finish_turn(&history);
        history.push(turn("three"));
        timeline.finish_turn(&history);

        let rewound = timeline.rewind(1).unwrap();
        assert_eq!(
            prompts(&rewound.context),
            ["Earlier conversation:\none", "two"]
        );
        assert_eq!(prompts(&rewound.shown), ["one", "two"]);
    }

    #[test]
    fn a_session_without_snapshots_drops_its_loaded_turns_one_by_one() {
        let dir = Dir::new("legacy");
        let mut timeline = bound(&dir);
        let loaded = vec![summary("old"), turn("a"), turn("b")];
        timeline.adopt(&loaded);
        let mut history = loaded.clone();
        history.push(turn("c"));
        timeline.finish_turn(&history);
        assert_eq!(timeline.turns(), 4);

        let rewound = timeline.rewind(1).unwrap();
        assert_eq!(rewound.context, loaded);
        let rewound = timeline.rewind(2).unwrap();
        assert_eq!(prompts(&rewound.context), ["Earlier conversation:\nold"]);
        assert_eq!(rewound.first_dropped.unwrap()[0]["content"], "a");
    }

    #[test]
    fn restores_files_to_before_the_first_rewound_turn() {
        let dir = Dir::new("restore");
        let kept = dir.0.join("kept.rs");
        let edited = dir.0.join("edited.rs");
        let created = dir.0.join("new/created.rs");
        fs::write(&kept, "kept v1").unwrap();
        fs::write(&edited, "edited v1").unwrap();
        let mut timeline = bound(&dir);
        let mut history = Vec::new();
        let mut finish = |timeline: &mut Timeline, prompt: &str| {
            history.push(turn(prompt));
            timeline.finish_turn(&history);
        };

        edit(&mut timeline, &kept, "kept v2");
        finish(&mut timeline, "one");
        edit(&mut timeline, &edited, "edited v2");
        edit(&mut timeline, &edited, "edited v3");
        finish(&mut timeline, "two");
        finish(&mut timeline, "three");
        edit(&mut timeline, &edited, "edited v4");
        fs::create_dir_all(created.parent().unwrap()).unwrap();
        edit(&mut timeline, &created, "created");
        finish(&mut timeline, "four");

        assert_eq!(
            timeline.changed_in_last(1),
            [edited.clone(), created.clone()]
        );
        assert_eq!(
            timeline.changed_in_last(3),
            [edited.clone(), created.clone()]
        );
        let restored = timeline.restore_files(3);
        assert_eq!(restored.written, [edited.clone()]);
        assert_eq!(restored.removed, [created.clone()]);
        assert!(restored.failed.is_empty());
        assert_eq!(fs::read_to_string(&edited).unwrap(), "edited v1");
        assert_eq!(fs::read_to_string(&kept).unwrap(), "kept v2");
        assert!(!created.exists());
        assert_eq!(timeline.restore_files(3).changed(), 0);

        timeline.rewind(3).unwrap();
        assert_eq!(timeline.changed_in_last(1), [kept.clone()]);
        assert_eq!(timeline.restore_files(1).written, [kept.clone()]);
        assert_eq!(fs::read_to_string(&kept).unwrap(), "kept v1");
    }

    #[test]
    fn the_journal_takes_back_the_newest_steps_and_only_those() {
        let dir = Dir::new("journal");
        let kept = dir.0.join("kept.txt");
        let edited = dir.0.join("edited.txt");
        let created = dir.0.join("created.txt");
        fs::write(&edited, "original").unwrap();
        let step = |journal: &mut StepJournal, mark: usize, path: &Path, content: &str| {
            journal.begin_step(mark);
            journal.capture(path);
            fs::write(path, content).unwrap();
        };

        let mut journal = StepJournal::default();
        step(&mut journal, 1, &kept, "from the kept step");
        step(&mut journal, 3, &edited, "first repeat");
        step(&mut journal, 5, &edited, "second repeat");
        step(&mut journal, 7, &created, "new");

        assert!(journal.undo(5).is_none());
        let (mark, restored) = journal.undo(3).unwrap();
        assert_eq!(mark, 3);
        assert_eq!(restored.written, [edited.clone()]);
        assert_eq!(restored.removed, [created.clone()]);
        assert_eq!(fs::read_to_string(&edited).unwrap(), "original");
        assert!(!created.exists());
        assert_eq!(fs::read_to_string(&kept).unwrap(), "from the kept step");

        let (mark, restored) = journal.undo(1).unwrap();
        assert_eq!(mark, 1);
        assert_eq!(restored.removed, [kept.clone()]);
        assert!(journal.undo(1).is_none());
    }

    #[test]
    fn the_journal_refuses_a_step_whose_file_it_could_not_save() {
        let dir = Dir::new("journal-large");
        let small = dir.0.join("small.txt");
        let large = dir.0.join("large.bin");
        fs::write(&large, vec![0u8; MAX_JOURNAL_FILE_BYTES as usize + 1]).unwrap();

        let mut journal = StepJournal::default();
        journal.begin_step(1);
        journal.capture(&small);
        fs::write(&small, "written").unwrap();
        journal.begin_step(3);
        journal.capture(&large);
        fs::write(&large, "shrunk").unwrap();

        assert!(journal.undo(2).is_none());
        assert_eq!(fs::read_to_string(&small).unwrap(), "written");
        assert_eq!(fs::read_to_string(&large).unwrap(), "shrunk");
    }

    #[test]
    fn a_bound_session_keeps_its_snapshots_on_disk() {
        let dir = Dir::new("persist");
        let file = dir.0.join("main.rs");
        fs::write(&file, "before").unwrap();
        let store = dir.0.join("store");
        let mut timeline = bound(&dir);
        edit(&mut timeline, &file, "after");
        timeline.finish_turn(&[turn("one")]);
        timeline.finish_turn(&[turn("one"), turn("two")]);
        assert!(timeline.blobs.is_empty());

        let raw = fs::read(store.join("index.json")).unwrap();
        let persisted: Persisted = serde_json::from_slice(&raw).unwrap();
        let mut resumed = Timeline {
            base: persisted.base,
            snapshots: persisted.snapshots,
            dir: Some(store),
            ..Timeline::default()
        };
        assert_eq!(resumed.restore_files(2).written, [file.clone()]);
        assert_eq!(fs::read_to_string(&file).unwrap(), "before");
        assert_eq!(prompts(&resumed.rewind(1).unwrap().shown), ["one"]);
    }

    #[test]
    fn without_a_session_nothing_is_recorded_and_the_history_is_the_base() {
        let dir = Dir::new("unbound");
        let file = dir.0.join("a.txt");
        let mut timeline = Timeline::default();
        edit(&mut timeline, &file, "written");
        timeline.finish_turn(&[turn("one")]);
        assert_eq!(timeline.turns(), 0);
        assert!(timeline.blobs.is_empty());

        timeline.adopt(&[turn("one"), turn("two")]);
        let rewound = timeline.rewind(1).unwrap();
        assert_eq!(prompts(&rewound.context), ["one"]);
        assert!(timeline.changed_in_last(1).is_empty());
    }
}
