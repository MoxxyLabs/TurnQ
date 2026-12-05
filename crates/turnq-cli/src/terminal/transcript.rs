use crate::reply_links as links;
pub(super) use links::Link;

use super::markdown::{self, Emphasis, Row};
use super::render::{self, Mark, Tone};
use super::Glyphs;
use crate::events::terminal_text;
use std::cell::OnceCell;
use std::ops::Range;
use std::time::Duration;

const MAX_DISPLAY_BYTES: usize = 120 * 1024;
const MAX_REASONING_BYTES: usize = 48 * 1024;
const MAX_ACTIVITY_ITEMS: usize = 128;
const LIVE_THINKING_TAIL_LINES: usize = 8;
pub(super) const GUTTER: usize = 2;
pub(super) const CODE_INDENT: &str = "    ";

#[derive(Clone, Debug)]
pub(crate) struct ActivityItem {
    pub name: String,
    pub detail: Option<String>,
    pub summary: Option<String>,
    pub done: bool,
    pub ok: bool,
    pub duration_ms: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    User,
    Assistant,
    Notice,
}

#[derive(Clone, Debug)]
pub(crate) struct Message {
    pub role: Role,
    links: OnceCell<Vec<Link>>,
    text: Text,
    reasoning: Text,
    reasoning_bytes: usize,
    activity: Vec<ActivityItem>,
    needs_paragraph_break: bool,
    pub expanded: bool,
    pub elapsed: Option<Duration>,
}

pub(super) struct Line {
    pub links: Vec<Link>,
    /// Styled runs inside `left`, as byte ranges. A later run wins over an earlier one.
    pub marks: Vec<(Range<usize>, Mark)>,
    /// A row of a fenced code block, drawn on its own panel.
    pub code: bool,
    pub left: String,
    pub right: Option<String>,
    pub role: Role,
    pub heading: bool,
    pub muted: bool,
    /// The message the row belongs to and its place among that message's rows.
    /// Set for the rows of the conversation on screen.
    pub origin: Option<(usize, usize)>,
}

impl Message {
    pub fn new(role: Role, text: &str) -> Self {
        let mut message = Self {
            role,
            links: OnceCell::new(),
            text: Text::default(),
            reasoning: Text::default(),
            reasoning_bytes: 0,
            activity: Vec::new(),
            needs_paragraph_break: false,
            expanded: false,
            elapsed: None,
        };
        message.append(text);
        message
    }

    pub fn append(&mut self, content: &str) {
        self.links.take();
        if self.needs_paragraph_break && !content.is_empty() {
            if !self.text.value.is_empty()
                && !self.text.value.ends_with('\n')
                && !content.starts_with('\n')
            {
                self.text.append("\n\n", MAX_DISPLAY_BYTES);
            }
            self.needs_paragraph_break = false;
        }
        self.text.append(content, MAX_DISPLAY_BYTES);
    }

    pub fn append_reasoning(&mut self, content: &str) {
        self.reasoning_bytes = self.reasoning_bytes.saturating_add(content.len());
        self.reasoning.append(content, MAX_REASONING_BYTES);
    }

    pub fn reasoning_bytes(&self) -> usize {
        self.reasoning_bytes
    }

    pub fn start_tool(&mut self, name: &str, detail: Option<&str>) {
        if !self.text.value.is_empty() {
            self.needs_paragraph_break = true;
        }
        if self.activity.len() >= MAX_ACTIVITY_ITEMS {
            self.activity.remove(0);
        }
        self.activity.push(ActivityItem {
            name: sanitize_inline(name),
            detail: detail.map(sanitize_inline).filter(|s| !s.is_empty()),
            summary: None,
            done: false,
            ok: true,
            duration_ms: None,
        });
    }

    pub fn complete_tool(
        &mut self,
        name: &str,
        detail: Option<&str>,
        ok: bool,
        duration_ms: Option<u64>,
        summary: Option<&str>,
    ) {
        let clean_name = sanitize_inline(name);
        let clean_detail = detail.map(sanitize_inline).filter(|s| !s.is_empty());
        let clean_summary = summary.map(sanitize_inline).filter(|s| !s.is_empty());
        if let Some(item) = self
            .activity
            .iter_mut()
            .rev()
            .find(|item| !item.done && item.name == clean_name)
        {
            item.done = true;
            item.ok = ok;
            item.duration_ms = duration_ms;
            if item.detail.is_none() {
                item.detail = clean_detail;
            }
            item.summary = clean_summary;
            return;
        }
        if self.activity.len() >= MAX_ACTIVITY_ITEMS {
            self.activity.remove(0);
        }
        self.activity.push(ActivityItem {
            name: clean_name,
            detail: clean_detail,
            summary: clean_summary,
            done: true,
            ok,
            duration_ms,
        });
    }

    pub fn has_reasoning(&self) -> bool {
        !self.reasoning.value.is_empty()
    }
    pub fn is_empty(&self) -> bool {
        self.text.value.is_empty() && !self.has_reasoning() && self.activity.is_empty()
    }

    pub fn preview(&self) -> &str {
        self.text
            .value
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or(if self.has_reasoning() {
                "Reasoning only"
            } else {
                "Tool activity"
            })
    }

    pub(super) fn lines(&self, width: usize) -> Vec<Line> {
        self.lines_with_mode(width, false, &Glyphs::UNICODE)
    }

    pub(super) fn lines_with_mode(
        &self,
        width: usize,
        streaming: bool,
        glyphs: &Glyphs,
    ) -> Vec<Line> {
        // Every row keeps a two cell gutter: a bar for the user and for notices,
        // the mark on the reply's first row.
        let inner = width.saturating_sub(GUTTER).max(1);
        if self.role != Role::Assistant {
            let (lead, tone, room) = match self.role {
                Role::User => (glyphs.bar, Tone::Gold, inner.saturating_sub(1).max(1)),
                _ => (glyphs.aside, Tone::Rule, inner),
            };
            // A notice's links, such as a sign-in URL, stay whole across its rows.
            let links: &[Link] = if self.role == Role::Notice {
                self.links.get_or_init(|| links::find(&self.text.value))
            } else {
                &[]
            };
            let mut lines = Vec::new();
            let mut offset = 0;
            for source in self.text.value.split('\n') {
                let end = offset + source.len();
                let found: Vec<_> = links
                    .iter()
                    .filter(|link| link.bytes.start >= offset && link.bytes.end <= end)
                    .filter(|_| !source.contains('\t'))
                    .map(|link| {
                        (
                            link.bytes.start - offset..link.bytes.end - offset,
                            &link.target,
                        )
                    })
                    .collect();
                offset = end + 1;
                let source = source.replace('\t', "    ");
                for range in render::wrapped_rows(&source, room) {
                    let row = &source[range.clone()];
                    let mut line = self.line(format!("{lead} {row}"), false);
                    line.marks.push((0..lead.len(), Mark::Tint(tone)));
                    if self.role == Role::Notice && row.starts_with('/') {
                        let text = lead.len() + 1;
                        let command = row.find(' ').unwrap_or(row.len());
                        line.marks
                            .push((text..text + command, Mark::Tint(Tone::Soft)));
                    }
                    line.links = clip_links(&found, &range, lead.len() + 1);
                    lines.push(line);
                }
            }
            return lines;
        }
        let label = format!("{} TurnQ", glyphs.mark);
        let mut elapsed = self.elapsed.map(format_duration);
        // Folded reasoning is a quiet note beside the time, where there is room.
        if self.has_reasoning() && !self.expanded && !streaming {
            let note = match &elapsed {
                Some(time) => format!("Ctrl+R reasoning · {time}"),
                None => "Ctrl+R reasoning".to_owned(),
            };
            if render::width(&note) + render::width(&label) < width {
                elapsed = Some(note);
            }
        }
        let elapsed_on_own_line = elapsed
            .as_ref()
            .is_some_and(|time| render::width(time) + render::width(&label) + 1 > width);
        let mut lines = vec![Line {
            links: Vec::new(),
            marks: Vec::new(),
            code: false,
            left: label,
            right: elapsed.clone().filter(|_| !elapsed_on_own_line),
            role: self.role,
            heading: true,
            muted: false,
            origin: None,
        }];
        if elapsed_on_own_line {
            lines.push(Line {
                links: Vec::new(),
                marks: Vec::new(),
                code: false,
                left: String::new(),
                right: elapsed,
                role: self.role,
                heading: false,
                muted: true,
                origin: None,
            });
        }
        if self.has_reasoning() {
            let thought = |text: String, italic: bool| {
                let mut line = self.line(text, true);
                line.marks
                    .push((0..line.left.len(), Mark::Tint(Tone::Think)));
                if italic {
                    line.marks.push((0..line.left.len(), Mark::Italic));
                }
                line
            };
            let aside = glyphs.aside;
            if self.expanded || streaming {
                let title = if self.expanded {
                    "Reasoning"
                } else {
                    "Thinking"
                };
                lines.push(thought(format!("  {title}"), false));
                let wrapped =
                    render::wrap(self.reasoning.value.trim(), inner.saturating_sub(2).max(1));
                let skip = if self.expanded {
                    0
                } else {
                    wrapped.len().saturating_sub(LIVE_THINKING_TAIL_LINES)
                };
                if skip > 0 {
                    lines.push(thought(format!("  {aside} …"), true));
                }
                for row in wrapped.into_iter().skip(skip) {
                    lines.push(thought(format!("  {aside} {row}"), true));
                }
            }
        }
        if !self.activity.is_empty() {
            for item in &self.activity {
                let icon = if !item.done {
                    "▸"
                } else if item.ok {
                    "✓"
                } else {
                    "✗"
                };
                let mut row = format!("{icon} {}", item.name);
                let named = row.len();
                if let Some(detail) = &item.detail {
                    row.push(' ');
                    row.push_str(detail);
                }
                let detailed = row.len();
                if !item.done {
                    row.push_str(" …");
                } else {
                    let mut meta = Vec::new();
                    if let Some(summary) = &item.summary {
                        meta.push(summary.clone());
                    }
                    if let Some(ms) = item.duration_ms {
                        meta.push(format_duration(Duration::from_millis(ms)));
                    }
                    if !meta.is_empty() {
                        row.push_str(&format!(" ({})", meta.join(" · ")));
                    }
                }
                let tone = if !item.done {
                    Tone::Accent
                } else if item.ok {
                    Tone::Good
                } else {
                    Tone::Bad
                };
                for (index, wrapped) in render::wrap(&row, inner).into_iter().enumerate() {
                    let mut line = self.line(format!("{:GUTTER$}{wrapped}", ""), true);
                    if index == 0 {
                        for (bytes, tone) in [
                            (0..icon.len(), tone),
                            (icon.len()..named, Tone::Body),
                            (named..detailed, Tone::Soft),
                        ] {
                            let end = bytes.end.min(wrapped.len());
                            if bytes.start < end && wrapped.is_char_boundary(end) {
                                line.marks
                                    .push((bytes.start + GUTTER..end + GUTTER, Mark::Tint(tone)));
                            }
                        }
                    }
                    lines.push(line);
                }
            }
        }
        if !self.text.value.is_empty() {
            let text = &self.text.value;
            let links = self.links.get_or_init(|| links::find(text));
            let mut offset = 0;
            let mut fence = None;
            // An empty row is owed after the reasoning and tool rows and after a
            // code panel. A blank line of the reply pays it.
            let mut gap_due = lines.iter().any(|line| !line.heading && !line.is_blank());
            for source in text.split('\n') {
                let end = offset + source.len();
                let first = links.partition_point(|link| link.bytes.end <= offset);
                // Links of this source line, as byte ranges inside it.
                let found = links[first..]
                    .iter()
                    .take_while(|link| link.bytes.start < end)
                    .map(|link| {
                        let bytes =
                            link.bytes.start.max(offset) - offset..link.bytes.end.min(end) - offset;
                        (bytes, &link.target)
                    });
                match markdown::row(source, &mut fence) {
                    Row::FenceClose => {
                        let mut line = self.line(CODE_INDENT.to_owned(), true);
                        line.code = true;
                        lines.push(line);
                        gap_due = true;
                    }
                    Row::FenceOpen(language) => {
                        if lines
                            .last()
                            .is_some_and(|last| !last.heading && !last.is_blank())
                        {
                            lines.push(self.line(String::new(), false));
                        }
                        gap_due = false;
                        // Without a language this row is the panel's top padding.
                        let mut line = self.line(format!("{CODE_INDENT}{language}"), true);
                        line.code = true;
                        lines.push(line);
                    }
                    Row::Code(code) => {
                        let indent = source.len() - code.len();
                        let found: Vec<_> = found
                            .map(|(bytes, target)| {
                                let start = bytes.start.saturating_sub(indent);
                                (start..bytes.end.saturating_sub(indent).max(start), target)
                            })
                            .collect();
                        let room = inner.saturating_sub(CODE_INDENT.len()).max(1);
                        for row in render::wrapped_rows(code, room) {
                            let mut line =
                                self.line(format!("{CODE_INDENT}{}", &code[row.clone()]), false);
                            line.code = true;
                            line.links = clip_links(&found, &row, CODE_INDENT.len());
                            lines.push(line);
                        }
                    }
                    Row::Prose(prose) => {
                        if std::mem::take(&mut gap_due) && !prose.text.trim().is_empty() {
                            lines.push(self.line(String::new(), false));
                        }
                        let found: Vec<_> = found
                            .map(|(bytes, target)| (prose.display_range(bytes), target))
                            .collect();
                        // A list item wraps under its own text, not under its marker.
                        let hang = render::width(&prose.text[..prose.lead]);
                        let lead = if hang + 8 > inner { 0 } else { prose.lead };
                        let marker = match prose.bullet {
                            true if lead > 0 => {
                                format!("{}{} ", &prose.text[..lead - 2], glyphs.bullet)
                            }
                            _ => prose.text[..lead].to_owned(),
                        };
                        let body = &prose.text[lead..];
                        let room = inner.saturating_sub(render::width(&marker)).max(1);
                        for (index, row) in render::wrapped_rows(body, room).into_iter().enumerate()
                        {
                            let row = row.start + lead..row.end + lead;
                            let mut left = " ".repeat(GUTTER);
                            if index == 0 {
                                left.push_str(&marker);
                            } else {
                                left.push_str(&" ".repeat(render::width(&marker)));
                            }
                            let shift = left.len();
                            left.push_str(&prose.text[row.clone()]);
                            let mut line = self.line(left, false);
                            line.links = clip_links(&found, &row, shift);
                            if index == 0 && prose.bullet && lead > 0 {
                                line.marks.push((GUTTER..shift, Mark::Tint(Tone::Accent)));
                            }
                            if prose.heading {
                                line.marks.push((shift..line.left.len(), Mark::Strong));
                                line.marks
                                    .push((shift..line.left.len(), Mark::Tint(Tone::Gold)));
                            }
                            line.marks
                                .extend(prose.marks.iter().filter_map(|(mark, emphasis)| {
                                    let start = mark.start.max(row.start);
                                    let end = mark.end.min(row.end);
                                    let style = match emphasis {
                                        Emphasis::Strong => Mark::Strong,
                                        Emphasis::Code => Mark::Tint(Tone::Gold),
                                    };
                                    (start < end).then(|| {
                                        (start - row.start + shift..end - row.start + shift, style)
                                    })
                                }));
                            lines.push(line);
                        }
                    }
                }
                offset = end + 1;
            }
        }
        lines
    }

    fn line(&self, left: String, muted: bool) -> Line {
        Line {
            links: Vec::new(),
            marks: Vec::new(),
            code: false,
            left,
            right: None,
            role: self.role,
            heading: false,
            muted,
            origin: None,
        }
    }
}

impl Line {
    fn is_blank(&self) -> bool {
        !self.code && self.right.is_none() && self.left.trim().is_empty()
    }

    /// Where the row's own text starts, after the gutter, the bar or the inset of
    /// a panel. `None` for the label of a reply and the edges of a code panel,
    /// which are not text of the conversation.
    pub fn text_start(&self) -> Option<usize> {
        if self.heading || (self.code && self.muted) {
            return None;
        }
        let start = match self.role {
            _ if self.code => CODE_INDENT.len(),
            Role::Assistant => GUTTER,
            _ => self
                .left
                .char_indices()
                .nth(2)
                .map_or(self.left.len(), |(index, _)| index),
        };
        Some(start.min(self.left.len()))
    }

    pub fn blank() -> Self {
        Self {
            links: Vec::new(),
            marks: Vec::new(),
            code: false,
            left: String::new(),
            right: None,
            role: Role::Notice,
            heading: false,
            muted: false,
            origin: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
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

/// The parts of a source line's links that fall on one wrapped row, moved to that
/// row's own bytes after a prefix of `shift` bytes.
fn clip_links(
    found: &[(Range<usize>, &std::sync::Arc<str>)],
    row: &Range<usize>,
    shift: usize,
) -> Vec<Link> {
    found
        .iter()
        .filter(|(bytes, _)| bytes.start < row.end && row.start < bytes.end)
        .map(|(bytes, target)| Link {
            bytes: bytes.start.max(row.start) - row.start + shift
                ..bytes.end.min(row.end) - row.start + shift,
            target: std::sync::Arc::clone(target),
        })
        .collect()
}

fn sanitize_inline(text: &str) -> String {
    terminal_text(text).replace(['\n', '\t'], " ")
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
        message.append_reasoning("real public summary\x1b");
        message.elapsed = Some(Duration::from_millis(1420));
        // Folded reasoning is a note beside the time and takes no row of its own.
        let folded = message.lines(80);
        assert_eq!(
            folded[0].right.as_deref(),
            Some("Ctrl+R reasoning · 1.42 s")
        );
        assert_eq!(folded.len(), 2);
        assert_eq!(folded[1].left, "  Answer");
        // A narrow row has no room for the note.
        assert_eq!(message.lines(10)[1].right.as_deref(), Some("1.42 s"));
        message.expanded = true;
        assert_eq!(message.lines(80)[0].right.as_deref(), Some("1.42 s"));
        assert!(message
            .lines(80)
            .iter()
            .any(|line| line.left == "  │ real public summary"));
    }

    #[test]
    fn the_user_and_notices_get_a_bar_and_list_items_wrap_under_their_text() {
        let shown = |message: &Message, width| -> Vec<String> {
            message
                .lines(width)
                .into_iter()
                .map(|line| line.left)
                .collect()
        };
        let user = Message::new(Role::User, "one two three");
        assert_eq!(shown(&user, 12), ["▌ one two", "▌ three"]);
        let ascii = user.lines_with_mode(40, false, &Glyphs::ASCII);
        assert_eq!(ascii[0].left, "> one two three");

        let notice = Message::new(Role::Notice, "/help  Show commands");
        let lines = notice.lines(40);
        assert_eq!(lines[0].left, "│ /help  Show commands");
        let url = "https://auth.example.com/authorize?client_id=turnq&state=abcdef";
        let sign_in = Message::new(Role::Notice, &format!("Sign in here:\n{url}"));
        let rows = sign_in.lines(24);
        assert!(rows.len() > 3);
        for row in &rows[1..] {
            assert_eq!(row.links.len(), 1, "{}", row.left);
            assert_eq!(&*row.links[0].target, url);
            assert_eq!(
                &row.left[row.links[0].bytes.clone()],
                &row.left["│ ".len()..]
            );
        }
        assert!(lines[0]
            .marks
            .iter()
            .any(|(bytes, _)| &lines[0].left[bytes.clone()] == "/help"));

        let reply = Message::new(
            Role::Assistant,
            "- run **cargo test** to confirm it\n12. then stop\n  * nested",
        );
        assert_eq!(
            shown(&reply, 24),
            [
                "◆ TurnQ",
                "  • run cargo test to",
                "    confirm it",
                "  12. then stop",
                "    • nested",
            ]
        );
        let item = &reply.lines(24)[1];
        assert!(item.marks.iter().any(
            |(bytes, mark)| *mark == Mark::Strong && &item.left[bytes.clone()] == "cargo test"
        ));
    }
}
