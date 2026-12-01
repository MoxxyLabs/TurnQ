use crate::config::StatuslineConfig;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

pub(crate) const TOOL: &str = "configure_statusline";
pub(crate) const VARIABLES: &[&str] = &[
    "model",
    "provider",
    "adapter",
    "context.used",
    "context.limit",
    "context.percent",
    "usage.input",
    "usage.output",
    "usage.total",
    "duration",
    "directory",
    "branch",
    "pr",
];

/// Resolve only named values. Substituted text is never evaluated a second time.
pub(crate) fn expand(
    template: &str,
    mut value: impl FnMut(&str) -> String,
) -> Result<String, String> {
    let mut result = String::new();
    let mut rest = template;
    while let Some((before, after)) = rest.split_once('{') {
        if before.contains('}') {
            return Err("Unexpected } in statusline template.".into());
        }
        let (key, tail) = after
            .split_once('}')
            .ok_or("Missing } in statusline template.")?;
        let rail_label = key.strip_prefix("rail.").is_some_and(|label| {
            !label.trim().is_empty() && label.len() <= 160 && !label.contains('{')
        });
        if !VARIABLES.contains(&key) && !rail_label {
            return Err(format!("Unknown statusline variable {{{key}}}."));
        }
        result.push_str(before);
        result.push_str(&value(key));
        rest = tail;
    }
    if rest.contains('}') {
        return Err("Unexpected } in statusline template.".into());
    }
    result.push_str(rest);
    Ok(result)
}

pub(crate) fn validate(segments: &[String]) -> Result<(), String> {
    if segments.len() > 16 {
        return Err("A statusline supports up to 16 custom segments.".into());
    }
    for segment in segments {
        if segment.trim().is_empty() || segment.len() > 256 || segment.chars().any(char::is_control)
        {
            return Err("Use a single-line statusline segment of 1–256 bytes.".into());
        }
        expand(segment, |_| String::new())?;
    }
    Ok(())
}

pub(crate) fn definition() -> Value {
    json!({"type":"function","function":{
        "name":TOOL,
        "description":"Configure the user's persistent chat footer when requested. add appends, remove matches exact templates, set replaces the whole line in order. Separate segments with array entries.",
        "parameters":{"type":"object","properties":{
            "operation":{"type":"string","enum":["add","remove","set"]},
            "segments":{"type":"array","items":{"type":"string"},
                "description":format!("Plain text and variables in braces, e.g. Branch {{branch}}, PR #{{pr}}. Variables: {}. Use {{rail.LABEL}} for a field in the active extension rail.", VARIABLES.join(", "))}
        },"required":["operation","segments"],"additionalProperties":false}
    }})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Edit {
    operation: Operation,
    segments: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Operation {
    Add,
    Remove,
    Set,
}

impl Edit {
    pub(crate) fn segment(operation: Operation, template: &str) -> Self {
        Self {
            operation,
            segments: vec![template.to_owned()],
        }
    }

    pub(crate) fn apply(self, prefs: &mut StatuslineConfig) -> Result<(), String> {
        validate(&self.segments)?;
        let enable = !matches!(self.operation, Operation::Remove) || prefs.enabled;
        match self.operation {
            Operation::Add => {
                for segment in self.segments {
                    if !prefs.segments.contains(&segment) {
                        prefs.segments.push(segment);
                    }
                }
            }
            Operation::Remove => prefs
                .segments
                .retain(|segment| !self.segments.contains(segment)),
            Operation::Set => {
                prefs.model = false;
                prefs.provider = false;
                prefs.adapter = false;
                prefs.context = false;
                prefs.duration = false;
                prefs.segments = self.segments;
            }
        }
        validate(&prefs.segments)?;
        prefs.enabled = enable && prefs.has_fields();
        Ok(())
    }
}

pub(crate) fn save(path: &Path, edit: Edit) -> Result<(StatuslineConfig, String), String> {
    crate::setup::update_statusline(path, |mut prefs| {
        edit.apply(&mut prefs)?;
        Ok((prefs, "Updated the statusline.".to_owned()))
    })
}

#[derive(Default, PartialEq, Eq)]
pub(crate) struct RepositoryInfo {
    pub(crate) branch: Option<String>,
    pub(crate) pr: Option<String>,
}

#[derive(Default)]
pub(crate) struct RepositoryStatus {
    pub(crate) info: RepositoryInfo,
    pending: Option<Receiver<RepositoryInfo>>,
    requested: Option<(bool, Instant)>,
}

impl RepositoryStatus {
    /// Query external programs off the input/render thread, only for selected variables.
    pub(crate) fn refresh(&mut self, prefs: &StatuslineConfig) -> bool {
        let pr = prefs.segments.iter().any(|s| s.contains("{pr}"));
        let branch = prefs.segments.iter().any(|s| s.contains("{branch}"));
        if !prefs.enabled || !(branch || pr) {
            self.pending = None;
            self.requested = None;
            self.info = RepositoryInfo::default();
            return false;
        }
        let mut changed = false;
        if let Some(reply) = &self.pending {
            match reply.try_recv() {
                Ok(info) => {
                    changed = info != self.info;
                    self.info = info;
                    self.pending = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => self.pending = None,
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
        if self.pending.is_none()
            && self.requested.is_none_or(|(last_pr, time)| {
                pr != last_pr || time.elapsed() >= Duration::from_secs(30)
            })
        {
            self.requested = Some((pr, Instant::now()));
            let (send, receive) = mpsc::channel();
            self.pending = Some(receive);
            thread::spawn(move || {
                let branch = command_line("git", &["branch", "--show-current"]);
                let pr = if pr && branch.is_some() {
                    command_line("gh", &["pr", "view", "--json", "number", "--jq", ".number"])
                        .filter(|number| number.bytes().all(|c| c.is_ascii_digit()))
                } else {
                    None
                };
                let _ = send.send(RepositoryInfo { branch, pr });
            });
        }
        changed
    }

    pub(crate) fn poll_interval(&self) -> Option<Duration> {
        self.requested.map(|(_, start)| {
            if self.pending.is_some() {
                Duration::from_millis(150)
            } else {
                Duration::from_secs(30).saturating_sub(start.elapsed())
            }
        })
    }
}

fn command_line(command: &str, args: &[&str]) -> Option<String> {
    let mut child = Command::new(command)
        .args(args)
        .env("GH_PROMPT_DISABLED", "1")
        .env("GH_NO_UPDATE_NOTIFIER", "1")
        .env("GH_HTTP_TIMEOUT", "3")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(Some(_)) => return None,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(25)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let mut text = String::new();
    child
        .stdout
        .take()?
        .take(512)
        .read_to_string(&mut text)
        .ok()?;
    let line = text.trim();
    (!line.is_empty() && !line.chars().any(char::is_control)).then(|| line.to_owned())
}
