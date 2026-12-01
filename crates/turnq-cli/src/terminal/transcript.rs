use crate::reply_links as links;
pub(super) use links::Link;

use super::render;
use crate::events::terminal_text;
use serde::{Deserialize, Serialize};
use std::cell::OnceCell;
use std::time::Duration;

const MAX_DISPLAY_BYTES: usize = 120 * 1024;
const MAX_REASONING_BYTES: usize = 48 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Role {
    User,
    Assistant,
    Notice,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Message {
    pub role: Role,
    #[serde(skip)]
    links: OnceCell<Vec<Link>>,
    text: Text,
    reasoning: Text,
    summary: Text,
    pub expanded: bool,
    pub elapsed: Option<Duration>,
}

pub(super) struct Line {
    pub links: Vec<Link>,
    pub left: String,
    pub right: Option<String>,
    pub role: Role,
    pub heading: bool,
    pub muted: bool,
}

impl Message {
    pub(crate) fn valid(&self) -> bool {
        let safe = |text: &Text, limit| {
            text.value.len() <= limit + "\n[Display limit reached]".len()
                && text.value.chars().all(|c| !c.is_control() || c == '\n')
        };
        safe(&self.text, MAX_DISPLAY_BYTES)
            && safe(&self.reasoning, MAX_REASONING_BYTES)
            && safe(&self.summary, MAX_REASONING_BYTES)
    }

    pub(crate) fn plain_text(&self) -> (&str, &str) {
        let label = match self.role {
            Role::User => "YOU",
            Role::Assistant => "TURNQ",
            Role::Notice => "SESSION",
        };
        (label, &self.text.value)
    }

    pub fn new(role: Role, text: &str) -> Self {
        let mut message = Self {
            role,
            links: OnceCell::new(),
            text: Text::default(),
            reasoning: Text::default(),
            summary: Text::default(),
            expanded: false,
            elapsed: None,
        };
        message.append(text);
        message
    }

    pub fn append(&mut self, content: &str) {
        self.links.take();
        self.text.append(content, MAX_DISPLAY_BYTES);
    }

    pub fn append_reasoning(&mut self, content: &str, summary: bool) {
        let target = if summary {
            &mut self.summary
        } else {
            &mut self.reasoning
        };
        target.append(content, MAX_REASONING_BYTES);
    }

    pub fn has_reasoning(&self) -> bool {
        !self.summary.value.is_empty() || !self.reasoning.value.is_empty()
    }
    pub fn is_empty(&self) -> bool {
        self.text.value.is_empty() && !self.has_reasoning()
    }

    pub fn preview(&self) -> &str {
        self.text
            .value
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("Reasoning only")
    }

    pub(super) fn lines(&self, width: usize) -> Vec<Line> {
        let label = match self.role {
            Role::User => "YOU",
            Role::Assistant => "TURNQ",
            Role::Notice => "SESSION",
        };
        let elapsed = self.elapsed.map(format_duration);
        let elapsed_on_own_line = elapsed
            .as_ref()
            .is_some_and(|time| render::width(time) + label.len() + 1 > width);
        let mut lines = vec![Line {
            links: Vec::new(),
            left: label.into(),
            right: elapsed.clone().filter(|_| !elapsed_on_own_line),
            role: self.role,
            heading: true,
            muted: false,
        }];
        if elapsed_on_own_line {
            lines.push(Line {
                links: Vec::new(),
                left: String::new(),
                right: elapsed,
                role: self.role,
                heading: false,
                muted: true,
            });
        }
        if self.has_reasoning() {
            if self.expanded {
                for (title, text) in [
                    ("Reasoning summary", &self.summary),
                    ("Reasoning", &self.reasoning),
                ] {
                    if !text.value.is_empty() {
                        lines.push(Line {
                            links: Vec::new(),
                            left: title.into(),
                            right: None,
                            role: self.role,
                            heading: false,
                            muted: true,
                        });
                        lines.extend(
                            render::wrap(&text.value, width)
                                .into_iter()
                                .map(|line| self.line(line, true)),
                        );
                    }
                }
            } else {
                lines.push(self.line("Reasoning hidden · Ctrl+R to view".into(), true));
            }
        }
        if self.role == Role::Assistant && !self.text.value.is_empty() {
            let text = &self.text.value;
            let links = self.links.get_or_init(|| links::find(text));
            let mut offset = 0;
            for paragraph in text.split('\n') {
                for row in render::wrapped_rows(paragraph, width) {
                    let mut line = self.line(paragraph[row.clone()].to_owned(), false);
                    let start = offset + row.start;
                    let end = offset + row.end;
                    let first = links.partition_point(|link| link.bytes.end <= start);
                    for link in links[first..]
                        .iter()
                        .take_while(|link| link.bytes.start < end)
                    {
                        line.links.push(Link {
                            bytes: link.bytes.start.max(start) - start
                                ..link.bytes.end.min(end) - start,
                            target: link.target.clone(),
                        });
                    }
                    lines.push(line);
                }
                offset += paragraph.len() + 1;
            }
        } else if self.role != Role::Assistant {
            lines.extend(
                render::wrap(&self.text.value, width)
                    .into_iter()
                    .map(|line| self.line(line, false)),
            );
        }
        lines
    }

    fn line(&self, left: String, muted: bool) -> Line {
        Line {
            links: Vec::new(),
            left,
            right: None,
            role: self.role,
            heading: false,
            muted,
        }
    }
}

impl Line {
    pub fn blank() -> Self {
        Self {
            links: Vec::new(),
            left: String::new(),
            right: None,
            role: Role::Notice,
            heading: false,
            muted: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Text {
    value: String,
    truncated: bool,
}

impl Text {
    fn append(&mut self, text: &str, limit: usize) {
        if self.truncated {
            return;
        }
        let text = terminal_text(text).replace('\t', "    ");
        let remaining = limit.saturating_sub(self.value.len());
        if text.len() <= remaining {
            self.value.push_str(&text);
            return;
        }
        let mut end = remaining;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        self.value.push_str(&text[..end]);
        self.value.push_str("\n[Display limit reached]");
        self.truncated = true;
    }
}

pub(super) fn format_duration(elapsed: Duration) -> String {
    if elapsed < Duration::from_millis(1) {
        "<1 ms".into()
    } else if elapsed < Duration::from_secs(1) {
        format!("{} ms", elapsed.as_millis())
    } else if elapsed < Duration::from_secs(60) {
        format!("{:.2} s", elapsed.as_secs_f64())
    } else {
        format!("{}m {:02}s", elapsed.as_secs() / 60, elapsed.as_secs() % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_is_hidden_until_expanded_and_time_fits_narrow_rows() {
        let mut message = Message::new(Role::Assistant, "Answer");
        message.append_reasoning("real public summary\x1b", true);
        message.elapsed = Some(Duration::from_millis(1420));
        assert_eq!(message.lines(80)[0].right.as_deref(), Some("1.42 s"));
        assert_eq!(message.lines(10)[1].right.as_deref(), Some("1.42 s"));
        assert!(!message
            .lines(80)
            .iter()
            .any(|line| line.left.contains("real public")));
        message.expanded = true;
        assert!(message
            .lines(80)
            .iter()
            .any(|line| line.left == "real public summary"));
    }
}
