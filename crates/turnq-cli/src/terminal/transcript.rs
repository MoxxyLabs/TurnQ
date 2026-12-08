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
const MAX_TOOL_DETAIL_BYTES: usize = 12 * 1024;
const LIVE_THINKING_TAIL_LINES: usize = 8;
pub(super) const GUTTER: usize = 2;
pub(super) const CODE_INDENT: &str = "    ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ActivityTarget {
    Group,
    Item(usize),
}

#[derive(Clone, Debug)]
pub(crate) struct ActivityItem {
    pub name: String,
    pub detail: Option<String>,
    pub summary: Option<String>,
    pub arguments: Option<String>,
    pub output: Option<String>,
    pub done: bool,
    pub ok: bool,
    pub duration_ms: Option<u64>,
    pub expanded: bool,
}

impl ActivityItem {
    pub(super) fn status_icon(&self, glyphs: &Glyphs) -> &'static str {
        if !self.done {
            glyphs.hollow
        } else if self.ok {
            glyphs.ok
        } else {
            glyphs.fail
        }
    }

    pub(super) fn status_tone(&self) -> Tone {
        if !self.done {
            Tone::Accent
        } else if self.ok {
            Tone::Good
        } else {
            Tone::Bad
        }
    }

    pub(super) fn meta_text(&self) -> Option<String> {
        if !self.done {
            return None;
        }
        let mut meta = Vec::new();
        if let Some(summary) = &self.summary {
            meta.push(summary.clone());
        }
        if let Some(ms) = self.duration_ms {
            meta.push(format_duration(Duration::from_millis(ms)));
        }
        (!meta.is_empty()).then(|| meta.join(" · "))
    }

    pub(super) fn picker_label(&self, glyphs: &Glyphs) -> String {
        let icon = self.status_icon(glyphs);
        match &self.detail {
            Some(detail) => format!("{icon} {} {detail}", self.name),
            None => format!("{icon} {}", self.name),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    User,
    Assistant,
    Notice,
}

#[derive(Clone, Debug)]
enum Segment {
    Reasoning(Text),
    Tools { start: usize, end: usize },
    Text(Text),
}

#[derive(Clone, Debug)]
pub(crate) struct Message {
    pub role: Role,
    links: OnceCell<Vec<Link>>,
    text: Text,
    reasoning: Text,
    reasoning_bytes: usize,
    activity: Vec<ActivityItem>,
    activity_pruned: usize,
    activity_pruned_failed: usize,
    segments: Vec<Segment>,
    needs_paragraph_break: bool,
    pub expanded: bool,
    pub activity_expanded: bool,
    pub injected: bool,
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
    /// Interactive fold target when the user clicks this row.
    pub action: Option<ActivityTarget>,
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
            activity_pruned: 0,
            activity_pruned_failed: 0,
            segments: Vec::new(),
            needs_paragraph_break: false,
            expanded: false,
            activity_expanded: false,
            injected: false,
            elapsed: None,
        };
        message.append(text);
        message
    }

    pub fn append(&mut self, content: &str) {
        if content.is_empty() {
            return;
        }
        self.links.take();
        if self.needs_paragraph_break {
            if !self.text.value.is_empty()
                && !self.text.value.ends_with('\n')
                && !content.starts_with('\n')
            {
                self.text.append("\n\n", MAX_DISPLAY_BYTES);
            }
            self.needs_paragraph_break = false;
        }
        self.text.append(content, MAX_DISPLAY_BYTES);
        if self.role == Role::Assistant {
            if let Some(Segment::Text(buf)) = self.segments.last_mut() {
                buf.append(content, MAX_DISPLAY_BYTES);
            } else if !content.trim().is_empty() {
                let mut buf = Text::default();
                let cleaned = content.trim_start_matches('\n');
                buf.append(cleaned, MAX_DISPLAY_BYTES);
                self.segments.push(Segment::Text(buf));
            }
        }
    }

    pub fn append_reasoning(&mut self, content: &str) {
        if content.is_empty() {
            return;
        }
        self.reasoning_bytes = self.reasoning_bytes.saturating_add(content.len());
        self.reasoning.append(content, MAX_REASONING_BYTES);
        if self.role == Role::Assistant {
            if let Some(Segment::Reasoning(buf)) = self.segments.last_mut() {
                buf.append(content, MAX_REASONING_BYTES);
            } else if !content.trim().is_empty() {
                let mut buf = Text::default();
                buf.append(content, MAX_REASONING_BYTES);
                self.segments.push(Segment::Reasoning(buf));
            }
        }
    }

    pub fn reasoning_bytes(&self) -> usize {
        self.reasoning_bytes
    }

    fn record_tool_segment(&mut self, idx: usize) {
        if self.role != Role::Assistant {
            return;
        }
        if let Some(Segment::Tools { end, .. }) = self.segments.last_mut() {
            if *end == idx {
                *end = idx + 1;
                return;
            }
        }
        self.segments.push(Segment::Tools {
            start: idx,
            end: idx + 1,
        });
    }

    pub fn start_tool(&mut self, name: &str, detail: Option<&str>, arguments: Option<&str>) {
        if !self.text.value.is_empty() {
            self.needs_paragraph_break = true;
        }
        self.evict_oldest_activity_if_full();
        let idx = self.activity.len();
        self.activity.push(ActivityItem {
            name: sanitize_inline(name),
            detail: detail.map(sanitize_inline).filter(|s| !s.is_empty()),
            summary: None,
            arguments: arguments.and_then(sanitize_multiline),
            output: None,
            done: false,
            ok: true,
            duration_ms: None,
            expanded: false,
        });
        self.record_tool_segment(idx);
    }

    pub fn complete_tool(
        &mut self,
        name: &str,
        detail: Option<&str>,
        ok: bool,
        duration_ms: Option<u64>,
        summary: Option<&str>,
        output: Option<&str>,
    ) {
        let clean_name = sanitize_inline(name);
        let clean_detail = detail.map(sanitize_inline).filter(|s| !s.is_empty());
        let clean_summary = summary.map(sanitize_inline).filter(|s| !s.is_empty());
        let clean_output = output.and_then(sanitize_multiline);
        let matched = self
            .activity
            .iter()
            .rposition(|item| !item.done && item.name == clean_name && item.detail == clean_detail)
            .or_else(|| {
                self.activity
                    .iter()
                    .rposition(|item| !item.done && item.name == clean_name)
            });
        if let Some(index) = matched {
            let item = &mut self.activity[index];
            item.done = true;
            item.ok = ok;
            item.duration_ms = duration_ms;
            if item.detail.is_none() {
                item.detail = clean_detail;
            }
            item.summary = clean_summary;
            item.output = clean_output;
            return;
        }
        self.evict_oldest_activity_if_full();
        let idx = self.activity.len();
        self.activity.push(ActivityItem {
            name: clean_name,
            detail: clean_detail,
            summary: clean_summary,
            arguments: None,
            output: clean_output,
            done: true,
            ok,
            duration_ms,
            expanded: false,
        });
        self.record_tool_segment(idx);
    }

    fn evict_oldest_activity_if_full(&mut self) {
        if self.activity.len() >= MAX_ACTIVITY_ITEMS {
            let removed = self.activity.remove(0);
            self.activity_pruned = self.activity_pruned.saturating_add(1);
            if removed.done && !removed.ok {
                self.activity_pruned_failed = self.activity_pruned_failed.saturating_add(1);
            }
            for seg in &mut self.segments {
                if let Segment::Tools { start, end } = seg {
                    *start = start.saturating_sub(1);
                    *end = end.saturating_sub(1);
                }
            }
            self.segments
                .retain(|seg| !matches!(seg, Segment::Tools { start, end } if start >= end));
        }
    }

    pub fn has_reasoning(&self) -> bool {
        !self.reasoning.value.is_empty()
    }
    pub fn has_activity(&self) -> bool {
        !self.activity.is_empty()
    }
    pub fn activity_count(&self) -> usize {
        self.activity_pruned.saturating_add(self.activity.len())
    }
    #[cfg(test)]
    pub fn activity_failed_count(&self) -> usize {
        self.activity_pruned_failed.saturating_add(
            self.activity
                .iter()
                .filter(|item| item.done && !item.ok)
                .count(),
        )
    }
    pub fn activity_items(&self) -> &[ActivityItem] {
        &self.activity
    }
    pub fn toggle_activity(&mut self) -> bool {
        self.activity_expanded = !self.activity_expanded;
        self.activity_expanded
    }
    pub fn toggle_activity_item(&mut self, index: usize) -> Option<bool> {
        let item = self.activity.get_mut(index)?;
        self.activity_expanded = true;
        item.expanded = !item.expanded;
        Some(item.expanded)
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

    #[cfg(test)]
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
                Role::User => (
                    glyphs.bar,
                    if self.injected {
                        Tone::Think
                    } else {
                        Tone::Gold
                    },
                    inner.saturating_sub(1).max(1),
                ),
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
                    if self.role == Role::User {
                        let text_offset = lead.len() + 1;
                        for chip in crate::images::find_chip_ranges(row) {
                            let span = text_offset + chip.start..text_offset + chip.end;
                            line.marks.push((span.clone(), Mark::Tint(Tone::Gold)));
                            line.marks.push((span, Mark::Strong));
                        }
                    }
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
            if self.role == Role::User && self.injected {
                if let Some(first) = lines.first_mut() {
                    let tag = "in-turn";
                    if render::width(&first.left) + render::width(tag) + 3 <= width {
                        first.right = Some(tag.to_owned());
                    }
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
            action: None,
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
                action: None,
            });
        }
        let show_reasoning = self.expanded || streaming;
        enum VisibleSegment<'a> {
            Reasoning(&'a str),
            Tools(Range<usize>),
            Text(&'a str),
        }
        let mut visible: Vec<VisibleSegment<'_>> = Vec::with_capacity(self.segments.len());
        for seg in &self.segments {
            match seg {
                Segment::Reasoning(buf) if show_reasoning && !buf.value.trim().is_empty() => {
                    visible.push(VisibleSegment::Reasoning(buf.value.trim()));
                }
                Segment::Reasoning(_) => {}
                Segment::Tools { start, end } if start < end => {
                    let range = *start..(*end).min(self.activity.len());
                    if range.is_empty() {
                        continue;
                    }
                    // When reasoning blocks between consecutive tool groups are collapsed,
                    // merge directly adjacent tool ranges so they stay one clean row.
                    if let Some(VisibleSegment::Tools(prev)) = visible.last_mut() {
                        if prev.end == range.start {
                            prev.end = range.end;
                            continue;
                        }
                    }
                    visible.push(VisibleSegment::Tools(range));
                }
                Segment::Tools { .. } => {}
                Segment::Text(buf) if !buf.value.is_empty() => {
                    visible.push(VisibleSegment::Text(&buf.value));
                }
                Segment::Text(_) => {}
            }
        }
        let last_reasoning_idx = visible
            .iter()
            .rposition(|seg| matches!(seg, VisibleSegment::Reasoning(_)));
        let mut rendered_first_tool_group = false;

        for (seg_idx, seg) in visible.into_iter().enumerate() {
            match seg {
                VisibleSegment::Reasoning(text) => {
                    if lines
                        .last()
                        .is_some_and(|last| !last.heading && !last.is_blank())
                    {
                        lines.push(self.line(String::new(), false));
                    }
                    let is_latest = Some(seg_idx) == last_reasoning_idx;
                    self.render_reasoning_block(
                        &mut lines,
                        text,
                        inner,
                        glyphs,
                        self.expanded,
                        is_latest,
                    );
                }
                VisibleSegment::Tools(range) => {
                    if lines
                        .last()
                        .is_some_and(|last| !last.heading && !last.is_blank())
                        && matches!(lines.last().and_then(|l| l.action), None)
                    {
                        // Keep tool groups visually separated from preceding prose blocks
                        // while staying tucked directly beneath their triggering reasoning block.
                        let prev_is_thought = lines.last().is_some_and(|l| {
                            l.marks
                                .iter()
                                .any(|(_, m)| matches!(m, Mark::Tint(Tone::Think)))
                        });
                        if !prev_is_thought {
                            lines.push(self.line(String::new(), false));
                        }
                    }
                    let include_pruned = !rendered_first_tool_group;
                    rendered_first_tool_group = true;
                    self.render_activity_range(
                        &mut lines,
                        range,
                        include_pruned,
                        width,
                        inner,
                        glyphs,
                    );
                }
                VisibleSegment::Text(text) => {
                    self.render_text_block(&mut lines, text, inner, glyphs);
                }
            }
        }
        lines
    }

    fn render_reasoning_block(
        &self,
        lines: &mut Vec<Line>,
        text: &str,
        inner: usize,
        glyphs: &Glyphs,
        expanded: bool,
        is_latest: bool,
    ) {
        let thought = |row_text: String, italic: bool| {
            let mut line = self.line(row_text, true);
            line.marks
                .push((0..line.left.len(), Mark::Tint(Tone::Think)));
            if italic {
                line.marks.push((0..line.left.len(), Mark::Italic));
            }
            line
        };
        let aside = glyphs.aside;
        if !expanded && !is_latest {
            // Earlier reasoning turns during live streaming fold to a single quiet line
            // so tool groups stay anchored in place without flooding the viewport.
            let first = text
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("");
            let avail = inner.saturating_sub(11).max(1);
            let snippet = render::clip(first, avail, glyphs);
            lines.push(thought(format!("  Thinking · {snippet}"), true));
            return;
        }
        let title = if expanded { "Reasoning" } else { "Thinking" };
        lines.push(thought(format!("  {title}"), false));
        let wrapped = render::wrap(text, inner.saturating_sub(2).max(1));
        let skip = if expanded {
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

    fn render_text_block(&self, lines: &mut Vec<Line>, text: &str, inner: usize, glyphs: &Glyphs) {
        // An empty row is owed after the reasoning and tool rows and after a
        // code panel. A blank line of the reply pays it.
        let mut gap_due = lines.iter().any(|line| !line.heading && !line.is_blank());
        for block in markdown::blocks(text) {
            match block {
                markdown::Block::Table(table) => {
                    if std::mem::take(&mut gap_due) {
                        lines.push(self.line(String::new(), false));
                    }
                    self.render_table(lines, &table, inner);
                    gap_due = true;
                }
                markdown::Block::Prose(prose_text) => {
                    self.render_prose_block(lines, &prose_text, inner, glyphs, &mut gap_due);
                }
            }
        }
    }

    fn render_prose_block(
        &self,
        lines: &mut Vec<Line>,
        text: &str,
        inner: usize,
        glyphs: &Glyphs,
        gap_due: &mut bool,
    ) {
        let links = links::find(text);
        let mut offset = 0;
        let mut fence = None;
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
                    *gap_due = true;
                }
                Row::FenceOpen(language) => {
                    if lines
                        .last()
                        .is_some_and(|last| !last.heading && !last.is_blank())
                    {
                        lines.push(self.line(String::new(), false));
                    }
                    *gap_due = false;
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
                    if std::mem::take(gap_due) && !prose.text.trim().is_empty() {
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
                    for (index, row) in render::wrapped_rows(body, room).into_iter().enumerate() {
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

    /// Renders a Markdown table as a grid of columns. Column widths are
    /// proportional to the widest cell, clamped so the table fits `inner`.
    fn render_table(&self, lines: &mut Vec<Line>, table: &markdown::Table, inner: usize) {
        let cols = table.header.len();
        if cols == 0 {
            return;
        }
        // Widest cell per column (header + body), in terminal cells.
        let mut widths: Vec<usize> = vec![0; cols];
        for row in std::iter::once(&table.header).chain(table.rows.iter()) {
            for (index, cell) in row.iter().enumerate().take(cols) {
                widths[index] = widths[index].max(render::width(cell));
            }
        }
        // One cell of padding on each side of a column.
        let pad = 2;
        let total: usize = widths.iter().map(|w| w + pad).sum();
        // Shrink columns proportionally until the table fits.
        if total > inner {
            let overflow = total - inner;
            let usable: usize = widths.iter().map(|w| w + pad).sum::<usize>() - cols * pad;
            let mut shrunk = 0;
            while shrunk < overflow && usable > 0 {
                // Shrink the widest column by one cell.
                let widest = widths
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, w)| *w)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                if widths[widest] > 4 {
                    widths[widest] -= 1;
                    shrunk += 1;
                } else {
                    break;
                }
            }
        }
        // Wrap each cell to its column width and draw the rows.
        let draw_row = |cells: &[String], header: bool, lines: &mut Vec<Line>| {
            let wrapped: Vec<Vec<String>> = cells
                .iter()
                .enumerate()
                .map(|(index, cell)| {
                    let room = widths.get(index).copied().unwrap_or(4).max(1);
                    render::wrap(cell, room)
                })
                .collect();
            let height = wrapped.iter().map(|w| w.len()).max().unwrap_or(1);
            for line_index in 0..height {
                let mut left = " ".repeat(GUTTER);
                for (index, column) in wrapped.iter().enumerate() {
                    let text = column.get(line_index).cloned().unwrap_or_default();
                    let cell_width = widths.get(index).copied().unwrap_or(0);
                    let padded = format!("{:<width$}", text, width = cell_width);
                    left.push_str(&padded);
                    if index + 1 < cols {
                        left.push(' ');
                    }
                }
                let mut line = self.line(left, false);
                if header {
                    line.marks.push((GUTTER..line.left.len(), Mark::Strong));
                    line.marks
                        .push((GUTTER..line.left.len(), Mark::Tint(Tone::Gold)));
                }
                lines.push(line);
            }
        };
        draw_row(&table.header, true, lines);
        // A rule under the header.
        let rule_width: usize = widths
            .iter()
            .map(|w| w + 1)
            .sum::<usize>()
            .saturating_sub(1);
        let mut rule = self.line(
            format!("{}{}", " ".repeat(GUTTER), "─".repeat(rule_width)),
            true,
        );
        rule.marks
            .push((GUTTER..rule.left.len(), Mark::Tint(Tone::Rule)));
        lines.push(rule);
        for row in &table.rows {
            draw_row(row, false, lines);
        }
    }

    fn render_activity_range(
        &self,
        lines: &mut Vec<Line>,
        range: Range<usize>,
        include_pruned: bool,
        width: usize,
        inner: usize,
        glyphs: &Glyphs,
    ) {
        let slice = &self.activity[range.clone()];
        let pruned = if include_pruned {
            self.activity_pruned
        } else {
            0
        };
        let pruned_failed = if include_pruned {
            self.activity_pruned_failed
        } else {
            0
        };
        let total = pruned.saturating_add(slice.len());
        let failed =
            pruned_failed.saturating_add(slice.iter().filter(|item| item.done && !item.ok).count());
        let running = slice.iter().filter(|item| !item.done).count();
        let noun = if total == 1 { "tool" } else { "tools" };
        let group_tone = if running > 0 {
            Tone::Accent
        } else if failed > 0 {
            Tone::Bad
        } else {
            Tone::Good
        };
        let hint = (width >= 48).then_some("Ctrl+O");

        if !self.activity_expanded {
            // Level 0: one compact rotating line showing the latest active or successful tool call.
            // Failed calls stay quiet here (models often self-recover) and surface when expanded.
            let collapsed_tone = if running > 0 {
                Tone::Accent
            } else {
                Tone::Good
            };
            let current = slice
                .iter()
                .rev()
                .find(|item| !item.done)
                .or_else(|| slice.iter().rev().find(|item| item.ok));
            let mut row = String::new();
            let mut marks = Vec::new();
            let fold = glyphs.fold_closed;
            let fold_start = row.len();
            row.push_str(fold);
            marks.push((fold_start..row.len(), Mark::Tint(collapsed_tone)));
            row.push(' ');
            let count_start = row.len();
            row.push_str(&format!("{total} {noun}"));
            marks.push((count_start..row.len(), Mark::Tint(Tone::Body)));
            if let Some(item) = current {
                row.push_str(" · ");
                let icon = item.status_icon(glyphs);
                let icon_start = row.len();
                row.push_str(icon);
                marks.push((icon_start..row.len(), Mark::Tint(item.status_tone())));
                row.push(' ');
                let name_start = row.len();
                row.push_str(&item.name);
                marks.push((name_start..row.len(), Mark::Tint(Tone::Body)));
                if let Some(detail) = &item.detail {
                    row.push(' ');
                    let detail_start = row.len();
                    row.push_str(detail);
                    marks.push((detail_start..row.len(), Mark::Tint(Tone::Soft)));
                }
                if !item.done {
                    row.push(' ');
                    let ell_start = row.len();
                    row.push_str(glyphs.ellipsis);
                    marks.push((ell_start..row.len(), Mark::Tint(Tone::Accent)));
                } else if let Some(meta) = item.meta_text() {
                    row.push_str(&format!(" ({meta})"));
                }
            }
            let avail = match hint {
                Some(h) => inner.saturating_sub(render::width(h) + 2).max(1),
                None => inner,
            };
            let clipped = render::clip(&row, avail, glyphs);
            let mut line = self.line(format!("{:GUTTER$}{clipped}", ""), true);
            line.right = hint.map(ToOwned::to_owned);
            line.action = Some(ActivityTarget::Group);
            for (bytes, mark) in marks {
                let end = bytes.end.min(clipped.len());
                if bytes.start < end
                    && clipped.is_char_boundary(bytes.start)
                    && clipped.is_char_boundary(end)
                {
                    line.marks.push((bytes.start + GUTTER..end + GUTTER, mark));
                }
            }
            lines.push(line);
            return;
        }

        // Level 1: expanded group header + individual tool call rows.
        let mut header = String::new();
        let mut header_marks = Vec::new();
        let fold = glyphs.fold_open;
        let fold_start = header.len();
        header.push_str(fold);
        header_marks.push((fold_start..header.len(), Mark::Tint(group_tone)));
        header.push(' ');
        let count_start = header.len();
        header.push_str(&format!("{total} {noun}"));
        header_marks.push((count_start..header.len(), Mark::Tint(Tone::Body)));

        let mut summary_parts: Vec<(String, Option<Tone>)> = Vec::new();
        if running > 0 {
            summary_parts.push((format!("{running} running"), Some(Tone::Accent)));
        }
        if failed > 0 {
            summary_parts.push((format!("{failed} failed"), Some(Tone::Bad)));
        }
        let total_ms: u64 = slice.iter().filter_map(|item| item.duration_ms).sum();
        if total_ms > 0 {
            summary_parts.push((format_duration(Duration::from_millis(total_ms)), None));
        }
        if pruned > 0 {
            summary_parts.push((format!("last {}", slice.len()), None));
        }
        if !summary_parts.is_empty() {
            header.push_str(" (");
            for (idx, (part, tone)) in summary_parts.into_iter().enumerate() {
                if idx > 0 {
                    header.push_str(" · ");
                }
                let start = header.len();
                header.push_str(&part);
                if let Some(tone) = tone {
                    header_marks.push((start..header.len(), Mark::Tint(tone)));
                }
            }
            header.push(')');
        }
        let avail = match hint {
            Some(h) => inner.saturating_sub(render::width(h) + 2).max(1),
            None => inner,
        };
        let clipped_header = render::clip(&header, avail, glyphs);
        let mut header_line = self.line(format!("{:GUTTER$}{clipped_header}", ""), true);
        header_line.right = hint.map(ToOwned::to_owned);
        header_line.action = Some(ActivityTarget::Group);
        for (bytes, mark) in header_marks {
            let end = bytes.end.min(clipped_header.len());
            if bytes.start < end
                && clipped_header.is_char_boundary(bytes.start)
                && clipped_header.is_char_boundary(end)
            {
                header_line
                    .marks
                    .push((bytes.start + GUTTER..end + GUTTER, mark));
            }
        }
        lines.push(header_line);

        let aside = glyphs.aside;
        let item_room = inner.saturating_sub(4).max(1);
        for (offset_idx, item) in slice.iter().enumerate() {
            let item_idx = range.start + offset_idx;
            let icon = item.status_icon(glyphs);
            let mut row = format!("{icon} {}", item.name);
            let named = row.len();
            if let Some(detail) = &item.detail {
                row.push(' ');
                row.push_str(detail);
            }
            let detailed = row.len();
            if !item.done {
                row.push(' ');
                row.push_str(glyphs.ellipsis);
            } else if let Some(meta) = item.meta_text() {
                row.push_str(&format!(" ({meta})"));
            }
            let item_fold = if item.expanded {
                glyphs.fold_open
            } else {
                glyphs.fold_closed
            };
            let tone = item.status_tone();
            for (wrap_idx, wrapped) in render::wrap(&row, item_room).into_iter().enumerate() {
                let prefix = if wrap_idx == 0 {
                    format!("{:GUTTER$}{aside} {item_fold} ", "")
                } else {
                    format!("{:GUTTER$}{aside}   ", "")
                };
                let prefix_len = prefix.len();
                let mut line = self.line(format!("{prefix}{wrapped}"), true);
                line.action = Some(ActivityTarget::Item(item_idx));
                line.marks
                    .push((GUTTER..GUTTER + aside.len(), Mark::Tint(Tone::Rule)));
                if wrap_idx == 0 {
                    let fold_start = GUTTER + aside.len() + 1;
                    line.marks.push((
                        fold_start..fold_start + item_fold.len(),
                        Mark::Tint(Tone::Muted),
                    ));
                    for (bytes, tint) in [
                        (0..icon.len(), tone),
                        (icon.len()..named, Tone::Body),
                        (named..detailed, Tone::Soft),
                    ] {
                        let end = bytes.end.min(wrapped.len());
                        if bytes.start < end
                            && wrapped.is_char_boundary(bytes.start)
                            && wrapped.is_char_boundary(end)
                        {
                            line.marks.push((
                                bytes.start + prefix_len..end + prefix_len,
                                Mark::Tint(tint),
                            ));
                        }
                    }
                }
                lines.push(line);
            }

            if item.expanded {
                self.render_activity_item_details(lines, inner, glyphs, item);
            }
        }
    }

    fn render_activity_item_details(
        &self,
        lines: &mut Vec<Line>,
        inner: usize,
        glyphs: &Glyphs,
        item: &ActivityItem,
    ) {
        let aside = glyphs.aside;
        let prefix = format!("{:GUTTER$}{aside}   {aside} ", "");
        let outer_bar = GUTTER..GUTTER + aside.len();
        let inner_bar_start = GUTTER + aside.len() + 3;
        let inner_bar = inner_bar_start..inner_bar_start + aside.len();
        let room = inner.saturating_sub(6).max(1);

        let push_bar_line = |lines: &mut Vec<Line>, text: &str, tint: Tone| {
            let mut line = self.line(format!("{prefix}{text}"), true);
            line.marks.push((outer_bar.clone(), Mark::Tint(Tone::Rule)));
            line.marks.push((inner_bar.clone(), Mark::Tint(Tone::Rule)));
            if !text.is_empty() {
                line.marks
                    .push((prefix.len()..line.left.len(), Mark::Tint(tint)));
            }
            lines.push(line);
        };

        let mut wrote_any = false;
        if let Some(args) = &item.arguments {
            wrote_any = true;
            push_bar_line(lines, "args", Tone::Gold);
            for raw_line in args.split('\n') {
                let expanded = raw_line.replace('\t', "    ");
                for range in render::wrapped_rows(&expanded, room) {
                    push_bar_line(lines, &expanded[range], Tone::Soft);
                }
            }
        }
        if let Some(output) = &item.output {
            wrote_any = true;
            let label_tone = if item.ok { Tone::Gold } else { Tone::Bad };
            push_bar_line(lines, "output", label_tone);
            for raw_line in output.split('\n') {
                let expanded = raw_line.replace('\t', "    ");
                for range in render::wrapped_rows(&expanded, room) {
                    push_bar_line(lines, &expanded[range], Tone::Soft);
                }
            }
        } else if !item.done {
            wrote_any = true;
            push_bar_line(lines, &format!("running{}", glyphs.ellipsis), Tone::Accent);
        }
        if !wrote_any {
            push_bar_line(lines, "(no arguments or output recorded)", Tone::Muted);
        }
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
            action: None,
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
            action: None,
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

fn sanitize_multiline(text: &str) -> Option<String> {
    let cleaned = terminal_text(text).replace("\r\n", "\n");
    let trimmed = cleaned.trim_end();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= MAX_TOOL_DETAIL_BYTES {
        return Some(trimmed.to_owned());
    }
    let mut end = MAX_TOOL_DETAIL_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    Some(format!("{}\n… [truncated]", &trimmed[..end]))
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

    #[test]
    fn tool_calls_group_into_one_rotating_line_and_expand_in_two_levels() {
        let mut message = Message::new(Role::Assistant, "");
        message.start_tool(
            "read_file",
            Some("src/auth.ts"),
            Some("{\n  \"path\": \"src/auth.ts\"\n}"),
        );
        // Level 0 (collapsed): 1 running tool on a single line.
        let step1 = message.lines(80);
        let group_rows: Vec<_> = step1
            .iter()
            .filter(|l| l.action == Some(ActivityTarget::Group))
            .collect();
        assert_eq!(group_rows.len(), 1);
        assert!(group_rows[0]
            .left
            .contains("▸ 1 tool · ○ read_file src/auth.ts …"));
        assert_eq!(group_rows[0].right.as_deref(), Some("Ctrl+O"));

        message.complete_tool(
            "read_file",
            Some("src/auth.ts"),
            true,
            Some(14),
            Some("42 lines"),
            Some("1: export function verify() {}"),
        );
        // Second call starts -> single line rotates in place to show the new call.
        message.start_tool(
            "run_command",
            Some("cargo test"),
            Some("{\n  \"command\": \"cargo test\"\n}"),
        );
        let step2 = message.lines(80);
        let group_rows: Vec<_> = step2.iter().filter(|l| l.action.is_some()).collect();
        assert_eq!(group_rows.len(), 1, "collapsed group must stay one line");
        assert!(group_rows[0]
            .left
            .contains("▸ 2 tools · ○ run_command cargo test …"));
        assert!(!group_rows[0].left.contains("read_file"));

        // Second call fails -> collapsed group stays quiet (no red failed badge or failed row);
        // failure details are revealed only once the user expands the group.
        message.complete_tool(
            "run_command",
            Some("cargo test"),
            false,
            Some(1240),
            Some("exit 1"),
            Some("exit_code: 1\ntest auth::verify ... FAILED"),
        );
        let step3 = message.lines(80);
        let ticker = step3
            .iter()
            .find(|l| l.action == Some(ActivityTarget::Group))
            .expect("collapsed group line");
        assert!(ticker
            .left
            .contains("▸ 2 tools · ✓ read_file src/auth.ts (42 lines · 14 ms)"));
        assert!(!ticker.left.contains("failed"));
        assert!(!ticker.left.contains('✗'));
        assert!(!ticker
            .marks
            .iter()
            .any(|(_, mark)| *mark == Mark::Tint(Tone::Bad)));

        // Narrow terminal still clips collapsed ticker to a single line.
        let narrow = message.lines(28);
        assert_eq!(
            narrow
                .iter()
                .filter(|l| l.action == Some(ActivityTarget::Group))
                .count(),
            1
        );

        // Level 1: expanding group shows header + each tool call item, but hides args/output.
        assert!(message.toggle_activity());
        let expanded = message.lines(80);
        assert!(expanded
            .iter()
            .any(|l| l.action == Some(ActivityTarget::Group)
                && l.left.contains("▾ 2 tools (1 failed · 1.25 s)")));
        assert!(expanded
            .iter()
            .any(|l| l.action == Some(ActivityTarget::Item(0))
                && l.left
                    .contains("│ ▸ ✓ read_file src/auth.ts (42 lines · 14 ms)")));
        assert!(expanded
            .iter()
            .any(|l| l.action == Some(ActivityTarget::Item(1))
                && l.left
                    .contains("│ ▸ ✗ run_command cargo test (exit 1 · 1.24 s)")));
        assert!(!expanded
            .iter()
            .any(|l| l.left.contains("export function verify")));
        assert!(!expanded
            .iter()
            .any(|l| l.left.contains("test auth::verify")));

        // Level 2: expanding item 1 reveals its full arguments and output inline.
        assert_eq!(message.toggle_activity_item(1), Some(true));
        let detail = message.lines(80);
        assert!(detail
            .iter()
            .any(|l| l.action == Some(ActivityTarget::Item(1))
                && l.left.contains("│ ▾ ✗ run_command cargo test")));
        assert!(detail.iter().any(|l| l.left.contains("│   │ args")));
        assert!(detail
            .iter()
            .any(|l| l.left.contains("\"command\": \"cargo test\"")));
        assert!(detail.iter().any(|l| l.left.contains("│   │ output")));
        assert!(detail
            .iter()
            .any(|l| l.left.contains("test auth::verify ... FAILED")));
        // Item 0 stays folded.
        assert!(!detail
            .iter()
            .any(|l| l.left.contains("export function verify")));

        // ASCII mode uses plain ASCII markers.
        let ascii = message.lines_with_mode(80, false, &Glyphs::ASCII);
        assert!(ascii.iter().any(|l| l.left.contains("v 2 tools")));
        assert!(ascii.iter().any(|l| l.left.contains("| > + read_file")));
        assert!(ascii.iter().any(|l| l.left.contains("| v x run_command")));
    }

    #[test]
    fn activity_pruning_preserves_total_and_failed_counts() {
        let mut message = Message::new(Role::Assistant, "");
        for idx in 0..(MAX_ACTIVITY_ITEMS + 5) {
            let name = format!("tool_{idx}");
            message.start_tool(&name, None, None);
            message.complete_tool(&name, None, idx != 0, Some(1), None, None);
        }
        assert_eq!(message.activity_count(), MAX_ACTIVITY_ITEMS + 5);
        assert_eq!(message.activity_failed_count(), 1);
        assert_eq!(message.activity_items().len(), MAX_ACTIVITY_ITEMS);
        let collapsed = message.lines(80);
        assert!(collapsed.iter().any(|l| l
            .left
            .contains(&format!("▸ {} tools", MAX_ACTIVITY_ITEMS + 5))));
        assert!(!collapsed.iter().any(|l| l.left.contains("failed")));
        assert!(message.toggle_activity());
        let expanded = message.lines(80);
        assert!(expanded.iter().any(|l| l
            .left
            .contains(&format!("▾ {} tools (1 failed", MAX_ACTIVITY_ITEMS + 5))));
    }

    #[test]
    fn collapsed_group_stays_quiet_when_only_failed_tool_calls_ran() {
        let mut message = Message::new(Role::Assistant, "Fixed it.");
        message.start_tool("edit_file", Some("src/main.rs"), None);
        message.complete_tool(
            "edit_file",
            Some("src/main.rs"),
            false,
            Some(5),
            Some("old_string was not found"),
            Some("old_string was not found in \"src/main.rs\"."),
        );
        let collapsed = message.lines(80);
        let group = collapsed
            .iter()
            .find(|l| l.action == Some(ActivityTarget::Group))
            .expect("collapsed group row");
        assert_eq!(group.left.trim(), "▸ 1 tool");
        assert!(!group
            .marks
            .iter()
            .any(|(_, mark)| *mark == Mark::Tint(Tone::Bad)));

        assert!(message.toggle_activity());
        let expanded = message.lines(80);
        assert!(expanded
            .iter()
            .any(|l| l.action == Some(ActivityTarget::Group) && l.left.contains("(1 failed")));
        assert!(expanded
            .iter()
            .any(|l| l.action == Some(ActivityTarget::Item(0)) && l.left.contains("✗ edit_file")));
    }

    #[test]
    fn renders_polish_and_multibyte_assistant_replies_without_panicking() {
        let reply = Message::new(
            Role::Assistant,
            "Żółć i gęśla jaźń.\nżeby **środowisko** i `źródło` działały\n- ąćęłńóśźż\n```rs\nż = 1;\n```\n— koniec",
        );
        for width in [4, 8, 24, 80] {
            let lines = reply.lines(width);
            assert!(!lines.is_empty());
        }
        let wide = reply.lines(80);
        assert!(wide.iter().any(|l| l.left.contains("Żółć i gęśla jaźń.")));
        assert!(wide.iter().any(|l| l.left.contains("ż = 1;")));
        assert!(wide.iter().any(|l| l.left.contains("— koniec")));
    }

    #[test]
    fn interleaves_tool_groups_between_reasoning_and_prose_blocks() {
        let mut msg = Message::new(Role::Assistant, "");
        msg.append_reasoning("Step 1: inspect files.");
        msg.start_tool("read_file", Some("a.rs"), None);
        msg.complete_tool("read_file", Some("a.rs"), true, Some(5), None, None);
        msg.start_tool("read_file", Some("b.rs"), None);
        msg.complete_tool("read_file", Some("b.rs"), true, Some(6), None, None);
        msg.append("Sprawdziłem pliki, teraz edytuję.");
        msg.append_reasoning("Step 2: patch and test.");
        msg.start_tool("edit_file", Some("a.rs"), None);
        msg.complete_tool("edit_file", Some("a.rs"), true, Some(8), None, None);
        msg.append("Gotowe.");

        // With reasoning collapsed, prose still splits the two tool groups cleanly.
        let collapsed: Vec<String> = msg.lines(80).into_iter().map(|l| l.left).collect();
        let g1 = collapsed
            .iter()
            .position(|l| l.contains("▸ 2 tools") && l.contains("b.rs"))
            .expect("first 2-tool group");
        let p1 = collapsed
            .iter()
            .position(|l| l.contains("Sprawdziłem pliki"))
            .expect("interim narration");
        let g2 = collapsed
            .iter()
            .position(|l| l.contains("▸ 1 tool") && l.contains("edit_file"))
            .expect("second 1-tool group");
        let p2 = collapsed
            .iter()
            .position(|l| l.contains("Gotowe."))
            .expect("final reply");
        assert!(
            g1 < p1 && p1 < g2 && g2 < p2,
            "collapsed order: {collapsed:#?}"
        );

        // With Ctrl+R expanded, each reasoning block sits directly above its own tool group.
        msg.expanded = true;
        let expanded: Vec<String> = msg.lines(80).into_iter().map(|l| l.left).collect();
        let r1 = expanded
            .iter()
            .position(|l| l.contains("Step 1: inspect files."))
            .expect("reasoning 1");
        let eg1 = expanded
            .iter()
            .position(|l| l.contains("▸ 2 tools"))
            .expect("expanded group 1");
        let r2 = expanded
            .iter()
            .position(|l| l.contains("Step 2: patch and test."))
            .expect("reasoning 2");
        let eg2 = expanded
            .iter()
            .position(|l| l.contains("▸ 1 tool") && l.contains("edit_file"))
            .expect("expanded group 2");
        assert!(
            r1 < eg1 && eg1 < r2 && r2 < eg2,
            "expanded order: {expanded:#?}"
        );
    }
}
