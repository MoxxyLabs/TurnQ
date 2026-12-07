use super::transcript::Link;
use super::{
    Chat, Glyphs, GoalBanner, Header, Modal, Overlay, Phase, Role, OPENING_MARK,
    OPENING_MARK_COMPACT,
};
use crate::config::Thinking;
use crate::events::terminal_text;
use crossterm::cursor::{Hide, MoveTo, MoveToColumn, Show};
use crossterm::queue;
use crossterm::style::{
    Attribute, Color, Print, SetAttribute, SetBackgroundColor, SetForegroundColor,
};
use crossterm::terminal::{BeginSynchronizedUpdate, Clear, ClearType, EndSynchronizedUpdate};
use std::io::{self, Write};
use std::ops::Range;
use std::sync::{Mutex, PoisonError};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

mod setup_view;
pub(crate) use setup_view::SetupView;

const MAX_FRAME_WIDTH: usize = 108;
const INK: Color = rgb(23, 20, 17);
const SURFACE: Color = rgb(36, 31, 27);
const RAISED: Color = rgb(58, 46, 37);
const PAPER: Color = rgb(246, 239, 226);
const SOFT: Color = rgb(190, 174, 158);
const MUTED: Color = rgb(154, 138, 121);
const RULE: Color = rgb(73, 58, 48);
const TANGERINE: Color = rgb(255, 133, 71);
const GOLD: Color = rgb(255, 196, 107);
const SAGE: Color = rgb(163, 190, 140);
const CORAL: Color = rgb(238, 108, 94);
const IRIS: Color = rgb(165, 160, 215);
const SELECTION: Color = rgb(70, 64, 108);
const METER_CELLS: usize = 10;
const GOAL_METER_CELLS: usize = 5;

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::Rgb { r, g, b }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tone {
    Accent,
    Body,
    Soft,
    Muted,
    Rule,
    Gold,
    Good,
    Bad,
    Think,
    /// A step on the way from ember (0) to gold (255).
    Warm(u8),
}

impl Tone {
    fn color(self) -> Color {
        match self {
            Self::Accent => TANGERINE,
            Self::Body => PAPER,
            Self::Soft => SOFT,
            Self::Muted => MUTED,
            Self::Rule => RULE,
            Self::Gold => GOLD,
            Self::Good => SAGE,
            Self::Bad => CORAL,
            Self::Think => IRIS,
            Self::Warm(step) => {
                let blend = |from: u8, to: u8| {
                    (u16::from(from) + (u16::from(to) - u16::from(from)) * u16::from(step) / 255)
                        as u8
                };
                rgb(255, blend(98, 196), blend(64, 107))
            }
        }
    }
}

/// How a run of a row differs from the rest of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mark {
    Strong,
    Italic,
    Tint(Tone),
    /// Marked by dragging the mouse over it.
    Selected,
}

/// The background a row or a panel is drawn on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ground {
    Ink,
    Surface,
    Raised,
}

impl Ground {
    fn color(self) -> Color {
        match self {
            Self::Ink => INK,
            Self::Surface => SURFACE,
            Self::Raised => RAISED,
        }
    }
}

/// The linked and styled byte ranges of one row of text.
#[derive(Clone, Copy, Default)]
struct Spans<'a> {
    links: &'a [Link],
    marks: &'a [(Range<usize>, Mark)],
}

impl<'a> Spans<'a> {
    fn of(line: &'a super::transcript::Line) -> Self {
        Self {
            links: &line.links,
            marks: &line.marks,
        }
    }

    fn marked(marks: &'a [(Range<usize>, Mark)]) -> Self {
        Self { links: &[], marks }
    }
}

// What the terminal shows now. A frame repaints only the rows that differ from it,
// so a streaming reply does not clear and redraw the whole screen 30 times a second.
static PAINTED: Mutex<Option<Painted>> = Mutex::new(None);

/// Forgets what the terminal shows. Call when something else has drawn on it.
pub(super) fn invalidate() {
    *PAINTED.lock().unwrap_or_else(PoisonError::into_inner) = None;
}

#[derive(PartialEq)]
struct Painted {
    size: (usize, usize),
    color: bool,
    lines: Vec<Vec<u8>>,
    caret: Option<(u16, u16)>,
}

impl Painted {
    fn repaint(&self, shown: Option<&Self>) -> io::Result<Vec<u8>> {
        let shown = shown.filter(|shown| shown.size == self.size && shown.color == self.color);
        let mut out = Vec::new();
        if shown == Some(self) {
            return Ok(out);
        }
        queue!(out, BeginSynchronizedUpdate, Hide)?;
        self.base_style(&mut out)?;
        if shown.is_none() {
            queue!(out, Clear(ClearType::All))?;
        }
        for (row, line) in self.lines.iter().enumerate() {
            match shown {
                Some(shown) if shown.lines[row] == *line => continue,
                Some(_) => {
                    queue!(out, MoveTo(0, row as u16))?;
                    self.base_style(&mut out)?;
                    queue!(out, Clear(ClearType::CurrentLine))?;
                }
                None if line.is_empty() => continue,
                None => queue!(out, MoveTo(0, row as u16))?,
            }
            out.extend_from_slice(line);
        }
        queue!(out, SetAttribute(Attribute::Reset))?;
        if let Some((x, y)) = self.caret {
            queue!(out, MoveTo(x, y), Show)?;
        }
        queue!(out, EndSynchronizedUpdate)?;
        Ok(out)
    }

    fn base_style(&self, out: &mut Vec<u8>) -> io::Result<()> {
        queue!(out, SetAttribute(Attribute::Reset))?;
        if self.color {
            queue!(out, SetBackgroundColor(INK), SetForegroundColor(PAPER))?;
        }
        Ok(())
    }
}

struct Frame {
    lines: Vec<Vec<u8>>,
    cols: usize,
    rows: usize,
    left: usize,
    width: usize,
    color: bool,
    ground: Ground,
}

impl Frame {
    fn new((cols, rows): (usize, usize), color: bool) -> Self {
        let width = frame_width(cols);
        Self {
            lines: vec![Vec::new(); rows],
            cols,
            rows,
            left: cols.saturating_sub(width) / 2,
            width,
            color,
            ground: Ground::Ink,
        }
    }

    /// Draws what follows on this background, until it is set again.
    fn on(&mut self, ground: Ground) {
        self.ground = ground;
    }

    /// Paints cells of a row with the current background.
    fn fill(&mut self, x: usize, y: usize, cells: usize) -> io::Result<()> {
        if !self.color || x >= self.width || y >= self.rows || self.left + x >= self.cols {
            return Ok(());
        }
        let cells = cells.min(self.width - x).min(self.cols - self.left - x);
        queue!(
            self.lines[y],
            MoveToColumn((self.left + x) as u16),
            SetAttribute(Attribute::Reset),
            SetBackgroundColor(self.ground.color()),
            Print(" ".repeat(cells))
        )
    }

    fn write(
        &mut self,
        x: usize,
        y: usize,
        text: &str,
        tone: Tone,
        bold: bool,
        glyphs: &Glyphs,
    ) -> io::Result<()> {
        self.write_parts((x, y), text, tone, bold, glyphs, Spans::default())
    }

    fn write_parts(
        &mut self,
        (x, y): (usize, usize),
        text: &str,
        tone: Tone,
        bold: bool,
        glyphs: &Glyphs,
        Spans { links, marks }: Spans,
    ) -> io::Result<()> {
        if x >= self.width || y >= self.rows || self.left + x >= self.cols || text.is_empty() {
            return Ok(());
        }
        let limit = (self.width - x).min(self.cols.saturating_sub(self.left + x));
        let text = clip(text, limit, glyphs);
        if text.is_empty() {
            return Ok(());
        }
        let ground = self.ground.color();
        let out = &mut self.lines[y];
        queue!(
            out,
            MoveToColumn((self.left + x) as u16),
            SetAttribute(Attribute::Reset)
        )?;
        let color = self.color.then_some(tone.color());
        if let Some(color) = color {
            queue!(out, SetBackgroundColor(ground), SetForegroundColor(color))?;
        }
        if bold {
            queue!(out, SetAttribute(Attribute::Bold))?;
        }
        if links.is_empty() && marks.is_empty() {
            return queue!(out, Print(text));
        }
        // Clipping can replace the last grapheme, so a range may end past the text
        // or inside the marker. Only cuts that still index the text are used.
        let mut cuts: Vec<usize> = links
            .iter()
            .map(|link| &link.bytes)
            .chain(marks.iter().map(|(bytes, _)| bytes))
            .flat_map(|bytes| [bytes.start, bytes.end])
            .filter(|cut| *cut < text.len() && text.is_char_boundary(*cut))
            .chain([0, text.len()])
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        let slanted = marks.iter().any(|(_, mark)| *mark == Mark::Italic);
        let selecting = marks.iter().any(|(_, mark)| *mark == Mark::Selected);
        for cut in cuts.windows(2) {
            let (start, end) = (cut[0], cut[1]);
            let within = |bytes: &Range<usize>| bytes.start <= start && end <= bytes.end;
            let marked = |wanted| {
                marks
                    .iter()
                    .any(|(bytes, mark)| *mark == wanted && within(bytes))
            };
            if !bold {
                let weight = if marked(Mark::Strong) {
                    Attribute::Bold
                } else {
                    Attribute::NormalIntensity
                };
                queue!(out, SetAttribute(weight))?;
            }
            if slanted {
                let slant = if marked(Mark::Italic) {
                    Attribute::Italic
                } else {
                    Attribute::NoItalic
                };
                queue!(out, SetAttribute(slant))?;
            }
            if selecting {
                let selected = marked(Mark::Selected);
                match color {
                    Some(_) if selected => queue!(out, SetBackgroundColor(SELECTION))?,
                    Some(_) => queue!(out, SetBackgroundColor(ground))?,
                    None if selected => queue!(out, SetAttribute(Attribute::Reverse))?,
                    None => queue!(out, SetAttribute(Attribute::NoReverse))?,
                }
            }
            if let Some(color) = color {
                let tint = marks.iter().rev().find_map(|(bytes, mark)| match mark {
                    Mark::Tint(tone) if within(bytes) => Some(tone.color()),
                    _ => None,
                });
                queue!(out, SetForegroundColor(tint.unwrap_or(color)))?;
            }
            match links.iter().find(|link| within(&link.bytes)) {
                Some(link) => crate::reply_links::write_link(out, &link.target, &text[start..end])?,
                None => queue!(out, Print(&text[start..end]))?,
            }
        }
        Ok(())
    }

    fn flush(self, caret: Option<(usize, usize)>) -> io::Result<()> {
        let caret = caret
            .filter(|_| self.rows > 0 && self.cols > 0)
            .map(|(x, y)| {
                (
                    (self.left + x).min(self.cols - 1) as u16,
                    y.min(self.rows - 1) as u16,
                )
            });
        let next = Painted {
            size: (self.cols, self.rows),
            color: self.color,
            lines: self.lines,
            caret,
        };
        let mut painted = PAINTED.lock().unwrap_or_else(PoisonError::into_inner);
        let out = next.repaint(painted.as_ref())?;
        *painted = Some(next);
        if out.is_empty() {
            return Ok(());
        }
        let mut stdout = io::stdout().lock();
        stdout.write_all(&out)?;
        stdout.flush()
    }

    fn write_header(&mut self, row: usize, chat: &Chat) -> io::Result<()> {
        let glyphs = &chat.glyphs;
        let stage = chat.active_stage_label().map(|label| {
            if chat.phase == Phase::Streaming {
                label
            } else {
                format!("{} {label}", chat.spinner())
            }
        });
        let detail = HeaderDetail::new(&chat.header, stage.as_deref(), self.width, glyphs);
        let mut x = 0;
        if detail.brand {
            let brand = format!("{} TurnQ", glyphs.mark);
            self.write(0, row, &brand, Tone::Accent, true, glyphs)?;
            x = width(&brand) + 2;
        }
        self.write(x, row, &detail.names, Tone::Soft, false, glyphs)?;
        let mut x = self.width - detail.right_width();
        if !detail.stage.is_empty() {
            let spinner = chat.spinner().len();
            let marks = [(0..spinner, Mark::Tint(Tone::Accent))];
            let spans = match chat.phase {
                Phase::Streaming => Spans::default(),
                _ => Spans::marked(&marks),
            };
            let at = x.saturating_sub(width(&detail.stage) + 3);
            self.write_parts((at, row), &detail.stage, Tone::Soft, false, glyphs, spans)?;
        }
        self.write(x, row, detail.label, Tone::Muted, false, glyphs)?;
        x += width(detail.label);
        if detail.show_meter {
            let level = match chat.header.context.percent() {
                0..=59 => Tone::Good,
                60..=84 => Tone::Gold,
                _ => Tone::Bad,
            };
            // Colour tells used from free. Without it the glyph has to.
            let free = if self.color {
                glyphs.filled
            } else {
                glyphs.empty
            };
            let used = glyphs.filled.repeat(detail.filled);
            self.write(x, row, &used, level, false, glyphs)?;
            let free = free.repeat(METER_CELLS - detail.filled);
            self.write(x + detail.filled, row, &free, Tone::Rule, false, glyphs)?;
            x += METER_CELLS + 1;
        }
        self.write(x, row, &detail.percent, Tone::Soft, false, glyphs)
    }

    fn write_goal_bar(
        &mut self,
        row: usize,
        banner: &GoalBanner,
        glyphs: &Glyphs,
    ) -> io::Result<()> {
        self.on(Ground::Surface);
        self.fill(0, row, self.width)?;

        let (status_tone, status_icon, status_tag) = match banner.status.as_str() {
            "" | "running" => (Tone::Accent, None, None),
            "done" => (
                Tone::Good,
                Some(glyphs.ok),
                (banner.total == 0).then_some("done"),
            ),
            "paused" => (Tone::Gold, None, Some("paused")),
            "budget_exceeded" => (Tone::Bad, Some(glyphs.fail), Some("budget")),
            other => (Tone::Bad, Some(glyphs.fail), Some(other)),
        };

        let count_str = (banner.total > 0).then(|| format!("{}/{}", banner.done, banner.total));
        let count_tone = if banner.total > 0 && banner.done >= banner.total {
            Tone::Good
        } else {
            Tone::Gold
        };
        let show_meter = banner.total > 0 && self.width >= 84;
        let hint = if self.width >= 72 {
            Some("/goal status")
        } else if self.width >= 48 {
            Some("/goal")
        } else {
            None
        };

        let meter_w = if show_meter { GOAL_METER_CELLS + 1 } else { 0 };
        let count_w = count_str.as_deref().map_or(0, width);
        let sep_w = if count_w > 0 && hint.is_some() {
            width(" · ")
        } else {
            0
        };
        let hint_w = hint.map_or(0, width);
        let right_width = meter_w + count_w + sep_w + hint_w;
        let right_x = if right_width > 0 {
            self.width.saturating_sub(right_width + 1)
        } else {
            self.width.saturating_sub(1)
        };

        // Left accent rail grounds the strip visually without repeating the header's ◆ brand mark.
        self.write(0, row, glyphs.bar, status_tone, false, glyphs)?;
        let mut x = 2;
        let badge = match status_icon {
            Some(icon) => format!("{icon} Goal"),
            None => "Goal".to_owned(),
        };
        self.write(x, row, &badge, status_tone, true, glyphs)?;
        x += width(&badge);

        if let Some(tag) = status_tag {
            let tag_sep = " · ";
            let needed = width(tag_sep) + width(tag);
            if x + needed + 2 < right_x {
                self.write(x, row, tag_sep, Tone::Rule, false, glyphs)?;
                x += width(tag_sep);
                self.write(x, row, tag, status_tone, false, glyphs)?;
                x += width(tag);
            }
        }

        let summary_start = x + 2;
        let summary_room = right_x.saturating_sub(summary_start + 2);
        if summary_room >= 6 {
            let active_step = banner
                .current_step
                .as_deref()
                .filter(|step| !step.is_empty() && banner.status == "running");
            if let Some(step) = active_step {
                let sep = format!(" {} ", glyphs.chevron);
                let sep_cells = width(&sep);
                let obj_cells = width(&banner.objective);
                let step_cells = width(step);
                if obj_cells + sep_cells + step_cells <= summary_room {
                    self.write(
                        summary_start,
                        row,
                        &banner.objective,
                        Tone::Soft,
                        false,
                        glyphs,
                    )?;
                    let sep_x = summary_start + obj_cells;
                    self.write(sep_x, row, &sep, Tone::Muted, false, glyphs)?;
                    self.write(sep_x + sep_cells, row, step, Tone::Body, false, glyphs)?;
                } else if summary_room >= sep_cells + 10 {
                    let max_step = (summary_room - sep_cells) / 2;
                    let step_budget = step_cells.min(max_step.max(6));
                    let obj_budget = summary_room.saturating_sub(sep_cells + step_budget);
                    let obj_text = clip(&banner.objective, obj_budget, glyphs);
                    let step_text = clip(step, step_budget, glyphs);
                    self.write(summary_start, row, &obj_text, Tone::Soft, false, glyphs)?;
                    let sep_x = summary_start + width(&obj_text);
                    self.write(sep_x, row, &sep, Tone::Muted, false, glyphs)?;
                    self.write(
                        sep_x + sep_cells,
                        row,
                        &step_text,
                        Tone::Body,
                        false,
                        glyphs,
                    )?;
                } else {
                    let combined = format!("{}{sep}{step}", banner.objective);
                    self.write(
                        summary_start,
                        row,
                        &clip(&combined, summary_room, glyphs),
                        Tone::Body,
                        false,
                        glyphs,
                    )?;
                }
            } else {
                self.write(
                    summary_start,
                    row,
                    &clip(&banner.objective, summary_room, glyphs),
                    Tone::Body,
                    false,
                    glyphs,
                )?;
            }
        }

        if right_width > 0 && right_x > x {
            let mut rx = right_x;
            if show_meter {
                let filled = if banner.done >= banner.total {
                    GOAL_METER_CELLS
                } else if banner.done == 0 {
                    0
                } else {
                    ((banner.done * GOAL_METER_CELLS + banner.total / 2) / banner.total)
                        .clamp(1, GOAL_METER_CELLS - 1)
                };
                let free_glyph = if self.color {
                    glyphs.filled
                } else {
                    glyphs.empty
                };
                if filled > 0 {
                    let used = glyphs.filled.repeat(filled);
                    self.write(rx, row, &used, count_tone, false, glyphs)?;
                }
                if filled < GOAL_METER_CELLS {
                    let rest = free_glyph.repeat(GOAL_METER_CELLS - filled);
                    self.write(rx + filled, row, &rest, Tone::Rule, false, glyphs)?;
                }
                rx += GOAL_METER_CELLS + 1;
            }
            if let Some(ref count) = count_str {
                self.write(rx, row, count, count_tone, true, glyphs)?;
                rx += count_w;
            }
            if sep_w > 0 {
                self.write(rx, row, " · ", Tone::Rule, false, glyphs)?;
                rx += sep_w;
            }
            if let Some(hint) = hint {
                let marks = [(0.."/goal".len(), Mark::Tint(Tone::Accent))];
                self.write_parts(
                    (rx, row),
                    hint,
                    Tone::Muted,
                    false,
                    glyphs,
                    Spans::marked(&marks),
                )?;
            }
        }
        self.on(Ground::Ink);
        Ok(())
    }

    fn write_plan_dock(
        &mut self,
        rows: Range<usize>,
        items: &[crate::todo::TodoItem],
        glyphs: &Glyphs,
    ) -> io::Result<()> {
        if rows.is_empty() || items.is_empty() {
            return Ok(());
        }
        self.on(Ground::Surface);
        for y in rows.clone() {
            self.fill(0, y, self.width)?;
        }

        let done = items
            .iter()
            .filter(|i| i.status == crate::todo::TodoStatus::Done)
            .count();
        let total = items.len();
        let all_done = done == total;
        let focus = items
            .iter()
            .find(|i| i.status == crate::todo::TodoStatus::InProgress)
            .or_else(|| {
                items
                    .iter()
                    .find(|i| i.status == crate::todo::TodoStatus::Pending)
            });

        let hint = if self.width >= 58 {
            "/tasks to view"
        } else {
            "/tasks"
        };
        let hint_w = width(hint);
        let right_x = self.width.saturating_sub(hint_w + 1);

        let top_y = rows.start;
        let mut x = 1;
        let (icon, icon_tone) = if all_done {
            (glyphs.ok, Tone::Good)
        } else {
            (glyphs.fold_closed, Tone::Accent)
        };
        let lead = format!("{icon} ");
        self.write(x, top_y, &lead, icon_tone, true, glyphs)?;
        x += width(&lead);

        let count_text = if all_done {
            format!("{done}/{total} done")
        } else {
            format!("{done}/{total}")
        };
        let count_tone = if all_done { Tone::Good } else { Tone::Gold };
        self.write(x, top_y, &count_text, count_tone, true, glyphs)?;
        x += width(&count_text);

        if !all_done {
            let room = right_x.saturating_sub(x + 3);
            if let (Some(step), true) = (focus, room >= 6) {
                let active_label = format!(" [{}]", step.title);
                self.write(
                    x,
                    top_y,
                    &clip(&active_label, room, glyphs),
                    Tone::Body,
                    false,
                    glyphs,
                )?;
            }
        }
        if right_x > x {
            let marks = [(0.."/tasks".len(), Mark::Tint(Tone::Accent))];
            self.write_parts(
                (right_x, top_y),
                hint,
                Tone::Muted,
                false,
                glyphs,
                Spans::marked(&marks),
            )?;
        }

        if rows.len() == 1 {
            self.on(Ground::Ink);
            return Ok(());
        }

        let step_slots = rows.len().saturating_sub(1);
        let focus_idx = items
            .iter()
            .position(|i| i.status == crate::todo::TodoStatus::InProgress)
            .or_else(|| {
                items
                    .iter()
                    .position(|i| i.status == crate::todo::TodoStatus::Pending)
            })
            .unwrap_or(0);
        let start_idx = if focus_idx > 0 && step_slots >= 2 {
            (focus_idx - 1).min(items.len().saturating_sub(step_slots))
        } else {
            focus_idx.min(items.len().saturating_sub(step_slots))
        };
        let end_idx = (start_idx + step_slots).min(items.len());
        let hidden = items.len().saturating_sub(end_idx);

        for (slot, item) in items[start_idx..end_idx].iter().enumerate() {
            let y = top_y + 1 + slot;
            let (step_icon, step_icon_tone, text_tone, bold) = match item.status {
                crate::todo::TodoStatus::Done => (glyphs.ok, Tone::Good, Tone::Muted, false),
                crate::todo::TodoStatus::InProgress => {
                    (glyphs.fold_closed, Tone::Accent, Tone::Body, true)
                }
                crate::todo::TodoStatus::Pending => (glyphs.hollow, Tone::Muted, Tone::Soft, false),
            };
            self.write(3, y, step_icon, step_icon_tone, bold, glyphs)?;
            let is_last_slot = slot + 1 == end_idx - start_idx;
            let more_tag = if is_last_slot && hidden > 0 {
                format!("+{hidden} more")
            } else {
                String::new()
            };
            let more_w = width(&more_tag);
            let text_limit = if more_w > 0 && self.width > more_w + 10 {
                self.width.saturating_sub(5 + more_w + 2)
            } else {
                self.width.saturating_sub(6)
            };
            self.write(
                5,
                y,
                &clip(&item.title, text_limit, glyphs),
                text_tone,
                bold,
                glyphs,
            )?;
            if more_w > 0 && self.width > more_w + 10 {
                self.write(
                    self.width.saturating_sub(more_w + 1),
                    y,
                    &more_tag,
                    Tone::Muted,
                    false,
                    glyphs,
                )?;
            }
        }
        self.on(Ground::Ink);
        Ok(())
    }

    fn write_queue_dock(
        &mut self,
        rows: Range<usize>,
        items: &[crate::queue::QueuedMessage],
        paused: bool,
        glyphs: &Glyphs,
    ) -> io::Result<()> {
        if rows.is_empty() || items.is_empty() {
            return Ok(());
        }
        self.on(Ground::Surface);
        for y in rows.clone() {
            self.fill(0, y, self.width)?;
        }

        let rail_tone = if paused { Tone::Gold } else { Tone::Think };
        let hint = if self.width >= 60 {
            "/queue to edit"
        } else if self.width >= 42 {
            "/queue"
        } else {
            ""
        };
        let hint_w = width(hint);
        let right_x = if hint_w > 0 {
            self.width.saturating_sub(hint_w + 1)
        } else {
            self.width.saturating_sub(1)
        };

        let top_y = rows.start;
        self.write(0, top_y, glyphs.bar, rail_tone, false, glyphs)?;
        let mut x = 2;
        let badge = format!("Queue {}", items.len());
        self.write(x, top_y, &badge, rail_tone, true, glyphs)?;
        x += width(&badge);

        if paused {
            let tag = " · paused";
            if x + width(tag) + 2 < right_x {
                self.write(x, top_y, " · ", Tone::Rule, false, glyphs)?;
                x += width(" · ");
                self.write(x, top_y, "paused", Tone::Gold, false, glyphs)?;
                x += width("paused");
            }
        }

        let summary_start = x + 2;
        let summary_room = right_x.saturating_sub(summary_start + 2);
        if rows.len() == 1 {
            if summary_room >= 6 {
                let first = items[0].preview();
                let summary = if items.len() > 1 {
                    format!("{first} (+{} more)", items.len() - 1)
                } else {
                    first
                };
                self.write(
                    summary_start,
                    top_y,
                    &clip(&summary, summary_room, glyphs),
                    Tone::Body,
                    false,
                    glyphs,
                )?;
            }
        } else if summary_room >= 12 {
            let subtitle = if paused {
                "use /queue send to run"
            } else {
                "will steer next step"
            };
            self.write(
                summary_start,
                top_y,
                &clip(subtitle, summary_room, glyphs),
                Tone::Muted,
                false,
                glyphs,
            )?;
        }

        if hint_w > 0 && right_x > x {
            let marks = [(0.."/queue".len(), Mark::Tint(Tone::Accent))];
            self.write_parts(
                (right_x, top_y),
                hint,
                Tone::Muted,
                false,
                glyphs,
                Spans::marked(&marks),
            )?;
        }

        if rows.len() == 1 {
            self.on(Ground::Ink);
            return Ok(());
        }

        let preview_slots = rows.len().saturating_sub(1);
        let shown = items.len().min(preview_slots);
        let hidden = items.len().saturating_sub(shown);
        for (slot, item) in items[..shown].iter().enumerate() {
            let y = top_y + 1 + slot;
            self.write(0, y, glyphs.bar, rail_tone, false, glyphs)?;
            let idx_label = format!("{}. ", slot + 1);
            let idx_w = width(&idx_label);
            self.write(2, y, &idx_label, Tone::Muted, false, glyphs)?;
            let is_last = slot + 1 == shown;
            let more_tag = if is_last && hidden > 0 {
                format!("+{hidden} more")
            } else {
                String::new()
            };
            let more_w = width(&more_tag);
            let text_x = 2 + idx_w;
            let text_limit = if more_w > 0 && self.width > text_x + more_w + 4 {
                self.width.saturating_sub(text_x + more_w + 3)
            } else {
                self.width.saturating_sub(text_x + 1)
            };
            let text_tone = if slot == 0 { Tone::Body } else { Tone::Soft };
            self.write(
                text_x,
                y,
                &clip(&item.preview(), text_limit, glyphs),
                text_tone,
                false,
                glyphs,
            )?;
            if more_w > 0 && self.width > text_x + more_w + 4 {
                self.write(
                    self.width.saturating_sub(more_w + 1),
                    y,
                    &more_tag,
                    Tone::Muted,
                    false,
                    glyphs,
                )?;
            }
        }
        self.on(Ground::Ink);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Layout {
    header: usize,
    body: usize,
    overlay: usize,
    overlay_end: usize,
    goal_bar: Option<usize>,
    plan_bar: Option<(usize, usize)>,
    queue_bar: Option<(usize, usize)>,
    /// The rule above the input, or the top of its box.
    top: usize,
    input: usize,
    footer: usize,
}

impl Layout {
    fn new(
        rows: usize,
        draft: usize,
        overlay: usize,
        boxed: bool,
        has_goal: bool,
        plan_rows: usize,
        queue_rows: usize,
    ) -> Self {
        let roomy = rows >= 12;
        let header = usize::from(roomy);
        let body = if roomy { header + 3 } else { header + 1 };
        let footer = rows.saturating_sub(1);
        let input = footer.saturating_sub(draft.max(1) + usize::from(boxed));
        let top = input.saturating_sub(1);

        // Dock live progress (goal bar, task checklist, and message queue) above the composer
        // so the top header stays clean and calm.
        let mut cursor = top;
        let min_dock = body + 2;

        // 1. Message queue sits closest to the composer (with 1-row gap above boxed composer).
        let queue_bar = if queue_rows > 0 && cursor > min_dock {
            let room = cursor - min_dock;
            let bottom_gap = usize::from(boxed && room >= 2);
            let used = queue_rows.min(room - bottom_gap);
            if used > 0 {
                let end = cursor - bottom_gap;
                let start = end - used;
                cursor = start;
                Some((start, end))
            } else {
                None
            }
        } else {
            None
        };

        // 2. Plan dock sits above the queue (or directly above composer when queue is empty).
        // Goal Mode and Tasks are mutually exclusive: never render both docks together.
        let plan_bar = if !has_goal && plan_rows > 0 && cursor > min_dock {
            let room = cursor - min_dock;
            let sep_gap = usize::from(boxed && queue_bar.is_some() && room >= 2);
            let used = plan_rows.min(room - sep_gap);
            if used > 0 {
                let end = cursor - sep_gap;
                let start = end - used;
                cursor = start;
                Some((start, end))
            } else {
                None
            }
        } else {
            None
        };

        // 3. Goal bar sits at the top of the dock with a 1-row gap below it when boxed.
        let goal_bar = if has_goal && cursor > min_dock {
            let room = cursor - min_dock;
            let below_gap = usize::from(boxed && room >= 2);
            let row = cursor - 1 - below_gap;
            cursor = row;
            Some(row)
        } else {
            None
        };

        let dock_top = cursor;
        let has_framed_dock = goal_bar.is_some() || queue_bar.is_some();
        let overlay_gap =
            usize::from(boxed && has_framed_dock && overlay > 0 && dock_top > body + 1);
        let overlay_end = dock_top.saturating_sub(overlay_gap);
        Self {
            header,
            body,
            overlay: overlay_end.saturating_sub(overlay),
            overlay_end,
            goal_bar,
            plan_bar,
            queue_bar,
            top,
            input,
            footer,
        }
    }

    fn dock_top(&self) -> usize {
        self.goal_bar
            .or_else(|| self.plan_bar.map(|(start, _)| start))
            .or_else(|| self.queue_bar.map(|(start, _)| start))
            .unwrap_or(self.top)
    }
}

struct ComposerRow {
    text: String,
    marks: Vec<(Range<usize>, Mark)>,
    /// `(cell_end, source_byte_start)` for each grapheme placed on this row.
    cells: Vec<(usize, usize)>,
    start_byte: usize,
    end_byte: usize,
}

impl ComposerRow {
    fn new(start_byte: usize) -> Self {
        Self {
            text: String::new(),
            marks: Vec::new(),
            cells: Vec::new(),
            start_byte,
            end_byte: start_byte,
        }
    }

    fn byte_at_column(&self, col: usize) -> usize {
        for &(cell_end, byte_start) in &self.cells {
            if col < cell_end {
                return byte_start;
            }
        }
        self.end_byte
    }
}

/// Where the parts of the chat screen go.
struct Arrangement<'a> {
    boxed: bool,
    composer_x: usize,
    draft: Vec<ComposerRow>,
    caret_row: usize,
    caret_col: usize,
    visible_draft: usize,
    draft_start: usize,
    palette: Option<Overlay<'a>>,
    choices_shown: usize,
    picker_controls: usize,
    layout: Layout,
}

impl Arrangement<'_> {
    /// The rows of the conversation.
    fn body(&self) -> Range<usize> {
        // A boxed composer keeps one empty row between itself and the transcript.
        let base_end = self
            .layout
            .dock_top()
            .saturating_sub(usize::from(self.boxed));
        let end = self.layout.overlay.min(base_end);
        self.layout.body..end.max(self.layout.body)
    }
}

fn arrange(chat: &Chat, width: usize) -> Arrangement<'_> {
    let rows = chat.dimensions.1;
    let boxed = rows >= 14 && width >= 24;
    let mut composer_x = match width {
        _ if boxed => 4,
        16.. => 3,
        _ => 0,
    };
    composer_x = composer_x.min(width.saturating_sub(1));
    let composer_width = width
        .saturating_sub(composer_x + 1 + usize::from(boxed))
        .max(1);
    let chips = chat.editor.chip_ranges();
    let selection = chat.editor.selection();
    let (draft, caret_row, caret_col) = composer_with_chips(
        chat.editor.text(),
        chat.editor.cursor(),
        &chips,
        selection,
        composer_width,
    );
    let max_draft = if rows >= 14 { 3 } else { 1 };
    let visible_draft = draft.len().min(max_draft);
    let draft_start = caret_row
        .saturating_sub(visible_draft - 1)
        .min(draft.len() - visible_draft);
    let palette = chat.current_overlay();
    let has_goal = chat.header.goal.is_some();
    let todo_items = chat.todo_items();
    let plan_rows = if has_goal {
        0
    } else {
        desired_plan_rows(&todo_items, rows, palette.is_some())
    };
    let queue_items = chat.queue_items();
    let queue_rows = desired_queue_rows(&queue_items, rows, palette.is_some());
    let preliminary = Layout::new(
        rows,
        visible_draft,
        0,
        boxed,
        has_goal,
        plan_rows,
        queue_rows,
    );
    let overlay_gap =
        usize::from(boxed && (preliminary.goal_bar.is_some() || preliminary.queue_bar.is_some()));
    let overlay_room = preliminary
        .dock_top()
        .saturating_sub(preliminary.body + overlay_gap);
    let picker_controls = usize::from(overlay_room >= 3);
    let max_choices = if rows < 6 {
        0
    } else {
        (rows / 3)
            .clamp(1, 7)
            .min(overlay_room.saturating_sub(1 + picker_controls))
    };
    let choices_shown = palette
        .as_ref()
        .map_or(0, |view| view.choices.len().max(1).min(max_choices));
    let overlay_height = if choices_shown == 0 {
        0
    } else {
        choices_shown + 1 + picker_controls
    };
    Arrangement {
        boxed,
        composer_x,
        draft,
        caret_row,
        caret_col,
        visible_draft,
        draft_start,
        palette,
        choices_shown,
        picker_controls,
        layout: Layout::new(
            rows,
            visible_draft,
            overlay_height,
            boxed,
            has_goal,
            plan_rows,
            queue_rows,
        ),
    }
}

fn desired_plan_rows(items: &[crate::todo::TodoItem], rows: usize, overlay_open: bool) -> usize {
    if items.is_empty() {
        return 0;
    }
    let all_done = items
        .iter()
        .all(|i| i.status == crate::todo::TodoStatus::Done);
    if all_done || overlay_open || rows < 18 {
        1
    } else {
        1 + items.len().min(3)
    }
}

fn desired_queue_rows(
    items: &[crate::queue::QueuedMessage],
    rows: usize,
    overlay_open: bool,
) -> usize {
    if items.is_empty() {
        return 0;
    }
    if items.len() == 1 || overlay_open || rows < 18 {
        1
    } else {
        1 + items.len().min(3)
    }
}

/// Where the conversation sits on the screen.
pub(super) struct Body {
    /// The screen column of the first cell of every row.
    pub left: usize,
    pub width: usize,
    /// The screen rows it is drawn on.
    pub rows: Range<usize>,
}

/// `None` while there is no conversation to point at.
pub(super) fn body(chat: &Chat) -> Option<Body> {
    let (cols, rows) = chat.dimensions;
    if rows < 3 || cols < 8 || chat.messages.is_empty() {
        return None;
    }
    let frame = Frame::new(chat.dimensions, false);
    let rows = arrange(chat, frame.width).body();
    (!rows.is_empty()).then_some(Body {
        left: frame.left,
        width: frame.width,
        rows,
    })
}

/// Where the input composer sits on the screen.
pub(super) struct ComposerArea {
    pub rows: Range<usize>,
}

pub(super) fn composer_area(chat: &Chat) -> Option<ComposerArea> {
    let (cols, rows) = chat.dimensions;
    if rows < 3 || cols < 8 {
        return None;
    }
    let frame = Frame::new(chat.dimensions, false);
    let arr = arrange(chat, frame.width);
    let start = arr.layout.input;
    let end = start + arr.visible_draft.max(1);
    Some(ComposerArea { rows: start..end })
}

/// Maps a screen position to a byte offset in the composer text.
pub(super) fn composer_byte_at(chat: &Chat, column: u16, row: u16) -> Option<usize> {
    let (cols, rows) = chat.dimensions;
    if rows < 3 || cols < 8 {
        return None;
    }
    let frame = Frame::new(chat.dimensions, false);
    let arr = arrange(chat, frame.width);
    let area_left = frame.left + arr.composer_x;
    let start_row = arr.layout.input;
    let end_row = start_row + arr.visible_draft.max(1);
    let screen_row = usize::from(row);
    let screen_col = usize::from(column);
    if arr.draft.is_empty() {
        return Some(0);
    }
    let draft_index = if screen_row < start_row {
        arr.draft_start.saturating_sub(1)
    } else if screen_row >= end_row {
        (arr.draft_start + arr.visible_draft).min(arr.draft.len() - 1)
    } else {
        (arr.draft_start + (screen_row - start_row)).min(arr.draft.len() - 1)
    };
    let line = &arr.draft[draft_index];
    if screen_row < start_row {
        return Some(line.start_byte);
    }
    if screen_row >= end_row {
        return Some(line.end_byte);
    }
    let col = screen_col.saturating_sub(area_left);
    Some(line.byte_at_column(col))
}

pub(super) fn draw(chat: &Chat) -> io::Result<()> {
    let (cols, rows) = chat.dimensions;
    if rows < 3 || cols < 8 {
        return Ok(());
    }
    let glyphs = &chat.glyphs;
    let mut frame = Frame::new(chat.dimensions, chat.color);
    let arrangement = arrange(chat, frame.width);
    let body = arrangement.body();
    let Arrangement {
        boxed,
        composer_x,
        draft,
        caret_row,
        caret_col,
        visible_draft,
        draft_start,
        palette,
        choices_shown,
        picker_controls,
        layout,
    } = arrangement;

    frame.write_header(layout.header, chat)?;
    let rule = glyphs.line.repeat(frame.width);
    let rule_row = layout.header + 1;
    if rows >= 12 && rule_row < layout.dock_top() {
        frame.write(0, rule_row, &rule, Tone::Rule, false, glyphs)?;
    }

    if !body.is_empty() {
        draw_body(&mut frame, chat, body.start, body.end)?;
        if let Some(modal) = &chat.modal {
            draw_modal(&mut frame, chat, modal, body.clone())?;
        }
    }

    if let Some(palette) = palette.filter(|_| choices_shown > 0) {
        let border_row = layout.overlay;
        let overlay_end = layout.overlay_end;
        frame.on(Ground::Surface);
        for y in border_row..overlay_end {
            frame.fill(0, y, frame.width)?;
        }
        frame.write(0, border_row, &rule, Tone::Rule, false, glyphs)?;
        let title = format!(" {} ", palette.title);
        frame.write(1, border_row, &title, Tone::Accent, true, glyphs)?;
        let option_row = border_row + 1;
        if palette.choices.is_empty() {
            frame.write(
                1,
                option_row,
                "No matching commands",
                Tone::Muted,
                false,
                glyphs,
            )?;
        } else {
            let offset = selection_offset(palette.selected, palette.choices.len(), choices_shown);
            let name_col = if frame.width >= 24 { 3 } else { 1 };
            let desc_col = if frame.width >= 45 {
                (frame.width * 4 / 10).clamp(17, 33)
            } else {
                frame.width
            };
            for (index, choice) in palette
                .choices
                .iter()
                .enumerate()
                .skip(offset)
                .take(choices_shown)
            {
                let y = option_row + index - offset;
                let active = index == palette.selected;
                let tone = if active { Tone::Accent } else { Tone::Body };
                if active {
                    frame.on(Ground::Raised);
                    frame.fill(0, y, frame.width)?;
                    frame.write(0, y, glyphs.chevron, tone, true, glyphs)?;
                }
                let name_limit = if choice.detail.is_empty() {
                    frame.width
                } else {
                    desc_col
                };
                let remaining = name_limit.saturating_sub(name_col + 1).max(1);
                frame.write(
                    name_col,
                    y,
                    &clip(&choice.label, remaining, glyphs),
                    tone,
                    active,
                    glyphs,
                )?;
                let detail = if active { Tone::Soft } else { Tone::Muted };
                frame.write(desc_col, y, &choice.detail, detail, false, glyphs)?;
                frame.on(Ground::Surface);
            }
        }
        if picker_controls != 0 {
            let controls = if chat.overlay.is_some() {
                if frame.width >= 43 {
                    "↑/↓ choose   Enter select   Esc close"
                } else {
                    "Enter select · Esc close"
                }
            } else if frame.width >= 55 {
                "↑/↓ choose   Enter run   Tab complete   Esc close"
            } else if frame.width >= 31 {
                "Enter run · Tab complete · Esc"
            } else {
                "Enter · Tab · Esc"
            };
            write_keys(&mut frame, 1, option_row + choices_shown, controls, glyphs)?;
        }
        frame.on(Ground::Ink);
    }

    if let (Some(bar_row), Some(banner)) = (layout.goal_bar, chat.header.goal.as_ref()) {
        frame.write_goal_bar(bar_row, banner, glyphs)?;
    }

    if let Some((plan_start, plan_end)) = layout.plan_bar {
        let items = chat.todo_items();
        if !items.is_empty() {
            frame.write_plan_dock(plan_start..plan_end, &items, glyphs)?;
        }
    }

    if let Some((queue_start, queue_end)) = layout.queue_bar {
        let items = chat.queue_items();
        if !items.is_empty() {
            frame.write_queue_dock(
                queue_start..queue_end,
                &items,
                chat.is_queue_paused(),
                glyphs,
            )?;
        }
    }

    // The box is brightest when it is the user's turn to write.
    let edge = if chat.phase == Phase::Ready {
        Tone::Muted
    } else {
        Tone::Rule
    };
    if boxed {
        let [top_left, top_right, bottom_left, bottom_right] = glyphs.corners;
        let span = glyphs.line.repeat(frame.width - 2);
        let top = format!("{top_left}{span}{top_right}");
        frame.write(0, layout.top, &top, edge, false, glyphs)?;
        for y in layout.input..layout.footer - 1 {
            frame.write(0, y, glyphs.aside, edge, false, glyphs)?;
            frame.write(frame.width - 1, y, glyphs.aside, edge, false, glyphs)?;
        }
        let bottom = format!("{bottom_left}{span}{bottom_right}");
        frame.write(0, layout.footer - 1, &bottom, edge, false, glyphs)?;
    } else if layout.input > 0 {
        frame.write(0, layout.top, &rule, Tone::Rule, false, glyphs)?;
    }
    if composer_x > 0 {
        let x = if boxed { 2 } else { 0 };
        frame.write(x, layout.input, glyphs.chevron, Tone::Accent, true, glyphs)?;
    }
    if chat.editor.text().is_empty() {
        let placeholder = if chat.phase == Phase::Ready {
            "Message TurnQ"
        } else if frame.width >= 48 {
            "Queue a message to steer next step…"
        } else {
            "Queue a message…"
        };
        frame.write(
            composer_x,
            layout.input,
            placeholder,
            Tone::Muted,
            false,
            glyphs,
        )?;
    } else {
        for (index, row) in draft
            .iter()
            .skip(draft_start)
            .take(visible_draft)
            .enumerate()
        {
            frame.write_parts(
                (composer_x, layout.input + index),
                &row.text,
                Tone::Body,
                false,
                glyphs,
                Spans::marked(&row.marks),
            )?;
        }
    }
    let (status, status_marks) = status_fields(&chat.header, chat.running_bg_count());
    let keys = keybindings(chat, frame.width);
    let inset = usize::from(boxed);
    let both = width(&status) + width(keys) + 3 + 2 * inset <= frame.width;
    if both || chat.phase == Phase::Ready {
        frame.write_parts(
            (inset, layout.footer),
            &status,
            Tone::Muted,
            false,
            glyphs,
            Spans::marked(&status_marks),
        )?;
    }
    if both || chat.phase != Phase::Ready {
        let x = frame.width.saturating_sub(width(keys) + inset);
        write_keys(&mut frame, x, layout.footer, keys, glyphs)?;
    }
    let caret = if chat.overlay.is_some() || chat.modal.is_some() {
        None
    } else {
        Some((
            composer_x + caret_col,
            layout.input + caret_row - draft_start,
        ))
    };
    frame.flush(caret)
}

/// What the next message will run with, and the runs that hold the values. The
/// context meter sits in the header.
fn status_fields(header: &Header, running_processes: usize) -> (String, Vec<(Range<usize>, Mark)>) {
    let mut text = String::from("Thinking ");
    let mut marks = Vec::new();
    let mut value = |text: &mut String, value: &str, tone: Tone| {
        let start = text.len();
        text.push_str(value);
        marks.push((start..text.len(), Mark::Tint(tone)));
    };
    let thinking = if header.thinking == Thinking::Off {
        Tone::Soft
    } else {
        Tone::Think
    };
    value(&mut text, header.thinking.label(), thinking);
    if let Some(speed) = header.speed {
        text.push_str(" · ");
        let speed = if speed < 10.0 {
            format!("{speed:.1}")
        } else {
            format!("{speed:.0}")
        };
        value(&mut text, &speed, Tone::Gold);
        text.push_str(" tok/s");
    }
    if header.adapter != "off" {
        text.push_str(" · LoRA ");
        value(&mut text, &header.adapter, Tone::Soft);
    }
    if header.computer_control {
        text.push_str(" · Computer ");
        value(&mut text, "on", Tone::Good);
    }
    if header.yolo {
        text.push_str(" · YOLO ");
        value(&mut text, "on", Tone::Gold);
    }
    if running_processes > 0 {
        text.push_str(" · ");
        let label = if running_processes == 1 {
            "1 process".to_owned()
        } else {
            format!("{running_processes} processes")
        };
        value(&mut text, &label, Tone::Good);
    }
    (text, marks)
}

fn keybindings(chat: &Chat, width: usize) -> &'static str {
    if let Some(modal) = &chat.modal {
        if modal.refresh_command.is_some() {
            if width >= 38 {
                return "↑/↓ scroll · r refresh · Esc close";
            }
            return "r refresh · Esc close";
        }
        if width >= 26 {
            return "↑/↓ scroll · Esc close";
        }
        return "Esc close";
    }
    if chat.input_copied || (chat.selection.is_some() && chat.drag.is_none()) {
        "Copied to clipboard"
    } else if chat.editor.selection().is_some() && chat.input_drag.is_none() {
        if width >= 44 {
            "Ctrl+C copy · Backspace delete · Esc clear"
        } else {
            "Ctrl+C copy · Del"
        }
    } else if chat.phase != Phase::Ready {
        if width >= 54 {
            "Enter queue · Ctrl+C cancel · / live"
        } else if width >= 34 {
            "Enter queue · Ctrl+C cancel"
        } else if width < 16 {
            "^C cancel"
        } else {
            "Ctrl+C cancel"
        }
    } else if chat.scroll > 0 {
        "PgUp/PgDn scroll · End latest"
    } else if width >= 78 {
        "Enter send · / commands · Ctrl+T thinking"
    } else if width >= 40 {
        "Enter send · / commands"
    } else {
        "/ commands"
    }
}

/// Writes key hints with each key brighter than what it does.
fn write_keys(
    frame: &mut Frame,
    x: usize,
    y: usize,
    hints: &str,
    glyphs: &Glyphs,
) -> io::Result<()> {
    let separator = if hints.contains("   ") { "   " } else { " · " };
    let mut marks = Vec::new();
    let mut offset = 0;
    for hint in hints.split(separator) {
        let key = hint.find(' ').unwrap_or(hint.len());
        marks.push((offset..offset + key, Mark::Tint(Tone::Soft)));
        offset += hint.len() + separator.len();
    }
    frame.write_parts(
        (x, y),
        hints,
        Tone::Muted,
        false,
        glyphs,
        Spans::marked(&marks),
    )
}

pub(super) fn frame_width(cols: usize) -> usize {
    let margin = match cols {
        0..=19 => 0,
        20..=59 => 1,
        60..=89 => 2,
        _ => 3,
    };
    cols.saturating_sub(2 * margin).clamp(1, MAX_FRAME_WIDTH)
}

const MODAL_MAX_WIDTH: usize = 92;

struct ModalLayout {
    box_x: usize,
    box_w: usize,
    box_top: usize,
    box_h: usize,
    pad_x: usize,
    pad_y: usize,
    viewport: usize,
    lines: Vec<String>,
}

fn modal_wrapped_lines(clean_trimmed: &str, inner_width: usize) -> Vec<String> {
    if clean_trimmed.is_empty() {
        return vec![String::new()];
    }
    let lines = wrap(clean_trimmed, inner_width);
    if lines.is_empty() {
        vec![String::new()]
    } else {
        lines
    }
}

fn modal_layout(modal: &Modal, frame_w: usize, body: Range<usize>) -> Option<ModalLayout> {
    let body_h = body.len();
    if body_h == 0 || frame_w < 6 {
        return None;
    }

    let max_box_w = if frame_w >= 36 {
        frame_w.saturating_sub(4).min(MODAL_MAX_WIDTH)
    } else {
        frame_w
    };
    let pad_x = if max_box_w >= 18 { 2 } else { 1 };
    let clean = terminal_text(&modal.body);
    let trimmed = clean.trim_end_matches(['\n', '\r']);
    let raw_max_w = trimmed.lines().map(width).max().unwrap_or(0);

    let title_need = width(&modal.title) + 6;
    let hint_need = if modal.refresh_command.is_some() {
        width(" r refresh · Esc close ") + 4
    } else {
        width(" Esc close ") + 4
    };
    let min_box_w = title_need.max(hint_need).clamp(24, max_box_w);
    let natural_box_w = raw_max_w.saturating_add(2 + 2 * pad_x);
    let box_w = natural_box_w.clamp(min_box_w, max_box_w);
    let inner_w = box_w.saturating_sub(2 + 2 * pad_x).max(1);
    let lines = modal_wrapped_lines(trimmed, inner_w);

    let (box_top, box_h, pad_y, viewport) = if body_h < 3 {
        (body.start, body_h, 0, body_h.saturating_sub(1).max(1))
    } else {
        let max_box_h = if body_h >= 12 {
            body_h.saturating_sub(2)
        } else {
            body_h
        };
        let desired_pad_y = usize::from(max_box_h >= 5);
        let desired_h = 2 + 2 * desired_pad_y + lines.len().max(1);
        let box_h = desired_h.min(max_box_h).max(3);
        let pad_y = usize::from(box_h >= 5);
        let viewport = box_h.saturating_sub(2 + 2 * pad_y).max(1);
        let box_top = body.start + body_h.saturating_sub(box_h) / 2;
        (box_top, box_h, pad_y, viewport)
    };

    let box_x = frame_w.saturating_sub(box_w) / 2;
    Some(ModalLayout {
        box_x,
        box_w,
        box_top,
        box_h,
        pad_x,
        pad_y,
        viewport,
        lines,
    })
}

pub(super) fn modal_bounds(chat: &Chat) -> Option<(usize, usize)> {
    let modal = chat.modal.as_ref()?;
    let (cols, rows) = chat.dimensions;
    if rows < 3 || cols < 8 {
        return None;
    }
    let frame = Frame::new(chat.dimensions, false);
    let body = arrange(chat, frame.width).body();
    let layout = modal_layout(modal, frame.width, body)?;
    Some((layout.lines.len(), layout.viewport))
}

fn write_modal_line(
    frame: &mut Frame,
    x: usize,
    y: usize,
    text: &str,
    max_w: usize,
    glyphs: &Glyphs,
) -> io::Result<()> {
    let clipped = clip(text, max_w, glyphs);
    if clipped.is_empty() {
        return Ok(());
    }
    let trimmed = clipped.trim_start();
    let lead = clipped.len() - trimmed.len();

    // Subtle key-value table rows like `  Model    kern-35b` or `  Context  ...`.
    if lead == 2 && !trimmed.starts_with(['$', '[', '✓', '✗', '●', '○', '▸', '-', '•'])
    {
        if let Some(gap) = trimmed.find("  ") {
            let label = &trimmed[..gap];
            if !label.is_empty() && label.len() <= 16 && trimmed[gap..].trim_start() != "" {
                let marks = [(lead..lead + gap, Mark::Tint(Tone::Muted))];
                return frame.write_parts(
                    (x, y),
                    &clipped,
                    Tone::Body,
                    false,
                    glyphs,
                    Spans::marked(&marks),
                );
            }
        }
    }

    // Status bullets / checkmarks: tint the indicator without washing out the text.
    for (prefix, icon_tone, text_tone) in [
        ("[x]", Tone::Good, Tone::Soft),
        ("✓", Tone::Good, Tone::Body),
        ("●", Tone::Good, Tone::Body),
        ("[!]", Tone::Bad, Tone::Body),
        ("✗", Tone::Bad, Tone::Body),
        ("[~]", Tone::Accent, Tone::Body),
        ("▸", Tone::Accent, Tone::Body),
        ("[ ]", Tone::Muted, Tone::Soft),
        ("○", Tone::Muted, Tone::Soft),
    ] {
        if trimmed.starts_with(prefix) {
            let marks = [(lead..lead + prefix.len(), Mark::Tint(icon_tone))];
            return frame.write_parts(
                (x, y),
                &clipped,
                text_tone,
                false,
                glyphs,
                Spans::marked(&marks),
            );
        }
    }

    // Shell command lines (`$ ...`)
    if trimmed.starts_with("$ ") {
        let marks = [(lead..lead + 1, Mark::Tint(Tone::Muted))];
        return frame.write_parts(
            (x, y),
            &clipped,
            Tone::Gold,
            false,
            glyphs,
            Spans::marked(&marks),
        );
    }

    // Footer tip lines (`Use /...`)
    if trimmed.starts_with("Use /") {
        let mut marks = Vec::new();
        let mut offset = 0;
        for part in clipped.split(' ') {
            if part.starts_with('/') {
                let end = part.trim_end_matches([',', '.', ';', ')']).len();
                if end > 1 {
                    marks.push((offset..offset + end, Mark::Tint(Tone::Accent)));
                }
            }
            offset += part.len() + 1;
        }
        return frame.write_parts(
            (x, y),
            &clipped,
            Tone::Muted,
            false,
            glyphs,
            Spans::marked(&marks),
        );
    }

    frame.write(x, y, &clipped, Tone::Body, false, glyphs)
}

fn draw_modal(frame: &mut Frame, chat: &Chat, modal: &Modal, body: Range<usize>) -> io::Result<()> {
    let glyphs = &chat.glyphs;
    let Some(layout) = modal_layout(modal, frame.width, body) else {
        return Ok(());
    };
    let ModalLayout {
        box_x,
        box_w,
        box_top,
        box_h,
        pad_x,
        pad_y,
        viewport,
        lines,
    } = layout;
    let bottom = box_top + box_h - 1;
    let scrollable = lines.len() > viewport;
    let max_scroll = lines.len().saturating_sub(viewport);
    let scroll = modal.scroll.min(max_scroll);

    frame.on(Ground::Surface);
    for y in box_top..box_top + box_h {
        frame.fill(box_x, y, box_w)?;
    }

    if box_h < 3 {
        let header = format!(" {} ", clip(&modal.title, box_w.saturating_sub(2), glyphs));
        frame.write(box_x, box_top, &header, Tone::Accent, true, glyphs)?;
        if box_h == 2 {
            let line = lines.get(scroll).map(String::as_str).unwrap_or("");
            frame.write(
                box_x + 1,
                box_top + 1,
                &clip(line, box_w.saturating_sub(2), glyphs),
                Tone::Body,
                false,
                glyphs,
            )?;
        }
        frame.on(Ground::Ink);
        return Ok(());
    }

    let [top_left, top_right, bottom_left, bottom_right] = glyphs.corners;
    let span = glyphs.line.repeat(box_w.saturating_sub(2));
    let top_bar = format!("{top_left}{span}{top_right}");
    frame.write(box_x, box_top, &top_bar, Tone::Muted, false, glyphs)?;

    let counter = if scrollable {
        let first = scroll + 1;
        let last = (scroll + viewport).min(lines.len());
        Some(format!(" {first}-{last}/{} ", lines.len()))
    } else {
        None
    };
    let counter_w = counter.as_deref().map_or(0, width);
    let title_room = box_w.saturating_sub(6 + counter_w).max(1);
    let title = format!(" {} ", clip(&modal.title, title_room, glyphs));
    frame.write(box_x + 2, box_top, &title, Tone::Accent, true, glyphs)?;
    if let Some(counter) = counter {
        if counter_w + width(&title) + 5 <= box_w {
            let cx = box_x + box_w.saturating_sub(counter_w + 2);
            frame.write(cx, box_top, &counter, Tone::Soft, false, glyphs)?;
        }
    }

    // Draw side borders for every interior row (including top & bottom padding rows).
    for y in (box_top + 1)..bottom {
        frame.write(box_x, y, glyphs.aside, Tone::Muted, false, glyphs)?;
        frame.write(
            box_x + box_w - 1,
            y,
            glyphs.aside,
            Tone::Muted,
            false,
            glyphs,
        )?;
    }

    let text_x = box_x + 1 + pad_x;
    let inner_w = box_w.saturating_sub(2 + 2 * pad_x).max(1);
    for row_idx in 0..viewport {
        let y = box_top + 1 + pad_y + row_idx;
        if let Some(text) = lines.get(scroll + row_idx) {
            write_modal_line(frame, text_x, y, text, inner_w, glyphs)?;
        }
    }

    let bottom_bar = format!("{bottom_left}{span}{bottom_right}");
    frame.write(box_x, bottom, &bottom_bar, Tone::Muted, false, glyphs)?;
    let hint = match (scrollable, modal.refresh_command.is_some()) {
        (true, true) if box_w >= 42 => "↑/↓ scroll · r refresh · Esc close",
        (true, true) if box_w >= 28 => "r refresh · Esc close",
        (false, true) if box_w >= 28 => "r refresh · Esc close",
        (true, false) if box_w >= 30 => "↑/↓ scroll · Esc close",
        _ => "Esc close",
    };
    let hint_w = width(hint);
    if hint_w + 6 <= box_w {
        frame.write(box_x + 2, bottom, " ", Tone::Muted, false, glyphs)?;
        write_keys(frame, box_x + 3, bottom, hint, glyphs)?;
        frame.write(box_x + 3 + hint_w, bottom, " ", Tone::Muted, false, glyphs)?;
    }
    frame.on(Ground::Ink);
    Ok(())
}

fn draw_body(frame: &mut Frame, chat: &Chat, start: usize, end: usize) -> io::Result<()> {
    let content_width = frame.width;
    if chat.messages.is_empty() {
        return welcome(frame, chat, start, end - start);
    }
    for (index, line) in chat.visible(content_width, end - start).iter().enumerate() {
        let y = start + index;
        // The user's words and fenced code sit on a panel.
        let panel = match line.role {
            Role::User => Some(0),
            _ if line.code => Some(2),
            _ => None,
        };
        if let Some(x) = panel {
            frame.on(Ground::Surface);
            frame.fill(x, y, content_width.saturating_sub(x))?;
        }
        let tone = match (line.role, line.heading) {
            (Role::Assistant, true) => Tone::Accent,
            _ if line.muted || line.role == Role::Notice => Tone::Muted,
            _ if line.code => Tone::Soft,
            _ => Tone::Body,
        };
        let mut spans = Spans::of(line);
        let marks;
        if let Some(bytes) = chat.selected(line).filter(|bytes| !bytes.is_empty()) {
            marks = [line.marks.as_slice(), &[(bytes, Mark::Selected)]].concat();
            spans.marks = &marks;
        }
        frame.write_parts(
            (0, y),
            &clip(&line.left, content_width, &chat.glyphs),
            tone,
            line.heading,
            &chat.glyphs,
            spans,
        )?;
        if let Some(duration) = &line.right {
            let duration = clip(duration, content_width, &chat.glyphs);
            frame.write(
                content_width.saturating_sub(width(&duration)),
                y,
                &duration,
                Tone::Muted,
                false,
                &chat.glyphs,
            )?;
        }
        frame.on(Ground::Ink);
    }
    Ok(())
}

/// The one header row: brand and names on the left, then the stage, then the
/// context meter. The meter and its percentage outlast everything else.
struct HeaderDetail {
    brand: bool,
    names: String,
    stage: String,
    label: &'static str,
    show_meter: bool,
    filled: usize,
    percent: String,
}

impl HeaderDetail {
    fn new(header: &Header, stage: Option<&str>, limit: usize, glyphs: &Glyphs) -> Self {
        let percent = clip(&format!("{}%", header.context.percent()), limit, glyphs);
        let show_meter = METER_CELLS + 1 + width(&percent) <= limit;
        let label = if limit >= 64 { "context " } else { "" };
        let mut detail = Self {
            brand: false,
            names: String::new(),
            stage: String::new(),
            label,
            show_meter,
            filled: header.context.rounded(METER_CELLS),
            percent,
        };
        let mut room = limit.saturating_sub(detail.right_width() + 2);
        let brand = width(glyphs.mark) + width(" TurnQ");
        if room >= brand {
            detail.brand = true;
            room = room.saturating_sub(brand + 2);
        }
        if let Some(stage) = stage.filter(|_| room >= 11) {
            detail.stage = clip(stage, room - 3, glyphs);
            room -= width(&detail.stage) + 3;
        }
        let cells = room.saturating_sub(width(" · "));
        if cells >= 6 {
            let model_width = width(&header.model);
            let provider_limit = if model_width <= cells / 2 {
                cells - model_width
            } else {
                cells / 2
            };
            let provider = clip(&header.provider, provider_limit, glyphs);
            let model = clip(&header.model, cells - width(&provider), glyphs);
            detail.names = format!("{model} · {provider}");
        }
        detail
    }

    fn right_width(&self) -> usize {
        let meter = if self.show_meter { METER_CELLS + 1 } else { 0 };
        width(self.label) + meter + width(&self.percent)
    }
}

fn welcome(frame: &mut Frame, chat: &Chat, start: usize, height: usize) -> io::Result<()> {
    let glyphs = &chat.glyphs;
    let loading = chat.prewarm_last.is_some();
    let art = if frame.width >= 64 && height >= OPENING_MARK.len() + 2 {
        OPENING_MARK
    } else if frame.width >= 32 && height >= OPENING_MARK_COMPACT.len() {
        OPENING_MARK_COMPACT
    } else {
        &[]
    };
    let art_width = art.iter().map(|row| width(row)).max().unwrap_or(0);
    let gap = if art.is_empty() { 0 } else { art_width + 3 };
    let room = frame.width.saturating_sub(gap);
    let model = &chat.header.model;
    let title = if loading {
        format!("Loading {model}{}", glyphs.ellipsis)
    } else {
        format!("{model} is ready")
    };
    let title = clip(&title, room, glyphs);
    let hints: &[&str] = match (loading, room >= 52) {
        (true, true) => &[
            "The model is loading into memory. You can type now.",
            "/think switches reasoning · /model changes the model",
        ],
        (false, true) => &[
            "Runs on this machine. Ask anything or describe a task.",
            "/think switches reasoning · /model changes the model",
        ],
        (true, false) => &["You can type now.", "/help lists the commands"],
        (false, false) => &["Runs on this machine.", "/help lists the commands"],
    };
    let mut hint_lines: Vec<String> = hints.iter().map(|s| (*s).to_owned()).collect();
    let computer_hint = if chat.header.computer_control {
        "Computer control: on (/computer off to disable)"
    } else {
        "Computer control: off (/computer on to enable)"
    };
    hint_lines.push(clip(computer_hint, room, glyphs));
    if let Some(instructions) = &chat.header.instructions {
        hint_lines.push(clip(&format!("Instructions: {instructions}"), room, glyphs));
    }
    let text_width = hint_lines
        .iter()
        .map(|hint| width(hint))
        .chain([width(&title)])
        .max()
        .unwrap_or(0)
        .min(room);
    let left = frame.width.saturating_sub(gap + text_width) / 2;
    let top = start + height.saturating_sub(art.len().max(3)) * 2 / 5;
    let orbit = loading.then_some(chat.spinner_tick);
    draw_mark_at(frame, (left, top), art, glyphs, orbit)?;
    let x = left + gap;
    let y = top + art.len().saturating_sub(3) / 2;
    frame.write(x, y, &title, Tone::Body, true, glyphs)?;
    for (index, hint) in hint_lines.iter().enumerate() {
        if y + 1 + index >= start + height {
            break;
        }
        // Commands stand out from the sentence around them.
        let mut marks = Vec::new();
        if let Some(rest) = hint.strip_prefix("Instructions: ") {
            let start = "Instructions: ".len();
            marks.push((start..start + rest.len(), Mark::Tint(Tone::Soft)));
        } else if let Some(rest) = hint.strip_prefix("Computer control: ") {
            let start = "Computer control: ".len();
            if rest.starts_with("on") {
                marks.push((start..start + 2, Mark::Tint(Tone::Good)));
            } else if rest.starts_with("off") {
                marks.push((start..start + 3, Mark::Tint(Tone::Soft)));
            }
        } else {
            let mut offset = 0;
            for word in hint.split(' ') {
                if word.starts_with('/') {
                    marks.push((offset..offset + word.len(), Mark::Tint(Tone::Accent)));
                }
                offset += word.len() + 1;
            }
        }
        frame.write_parts(
            (x, y + 1 + index),
            hint,
            Tone::Muted,
            false,
            glyphs,
            Spans::marked(&marks),
        )?;
    }
    Ok(())
}

fn draw_mark(frame: &mut Frame, top: usize, artwork: &[&str], glyphs: &Glyphs) -> io::Result<()> {
    draw_mark_at(frame, (0, top), artwork, glyphs, None)
}

/// Draws the mark. With `orbit`, a bright run circles the ring: the engine is
/// still starting.
fn draw_mark_at(
    frame: &mut Frame,
    (left, top): (usize, usize),
    artwork: &[&str],
    glyphs: &Glyphs,
    orbit: Option<usize>,
) -> io::Result<()> {
    let cells = |wanted: char| {
        artwork.iter().enumerate().flat_map(move |(y, row)| {
            row.char_indices()
                .filter(move |(_, cell)| *cell == wanted)
                .map(move |(x, _)| (x, y))
        })
    };
    let mut ring: Vec<(usize, usize)> = cells('o').collect();
    let centre_x = ring.iter().map(|(x, _)| *x).max().unwrap_or(0) as f32 / 2.0;
    let centre_y = artwork.len().saturating_sub(1) as f32 / 2.0;
    // A cell is about twice as tall as it is wide.
    let angle = |&(x, y): &(usize, usize)| ((y as f32 - centre_y) * 2.0).atan2(x as f32 - centre_x);
    ring.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    // Start after the ring's opening, so the colours run from one end to the other.
    let opening = (0..ring.len())
        .max_by(|&a, &b| {
            let gap = |index: usize| {
                let next = angle(&ring[(index + 1) % ring.len()]) - angle(&ring[index]);
                next.rem_euclid(std::f32::consts::TAU)
            };
            gap(a).total_cmp(&gap(b))
        })
        .map_or(0, |index| index + 1);
    let count = ring.len();
    ring.rotate_left(opening % count.max(1));
    for (index, (x, y)) in ring.into_iter().enumerate() {
        let (glyph, tone) = match orbit {
            None => {
                let step = index * 255 / count.saturating_sub(1).max(1);
                (glyphs.dot, Tone::Warm(step as u8))
            }
            Some(tick) => match (tick % count + count - index) % count {
                0 => (glyphs.dot, Tone::Body),
                1..=2 => (glyphs.dot, Tone::Gold),
                3..=5 => (glyphs.dot, Tone::Accent),
                _ => (glyphs.hollow, Tone::Rule),
            },
        };
        frame.write(left + x, top + y, glyph, tone, true, glyphs)?;
    }
    for (x, y) in cells('#') {
        frame.write(left + x, top + y, glyphs.mark, Tone::Body, true, glyphs)?;
    }
    Ok(())
}

pub(super) fn selection_offset(selected: usize, count: usize, visible: usize) -> usize {
    if visible == 0 {
        return 0;
    }
    selected
        .saturating_sub(visible.saturating_sub(1) / 2)
        .min(count.saturating_sub(visible))
}

pub(super) fn width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// The byte where the grapheme over a cell starts, or the length of the text.
pub(super) fn byte_at(text: &str, cell: usize) -> usize {
    let mut cells = 0;
    for (index, grapheme) in text.grapheme_indices(true) {
        cells += width(grapheme);
        if cells > cell {
            return index;
        }
    }
    text.len()
}

pub(super) fn clip(text: &str, max_width: usize, glyphs: &Glyphs) -> String {
    if max_width == 0 {
        return String::new();
    }
    if width(text) <= max_width {
        return text.to_owned();
    }
    let suffix = if width(glyphs.ellipsis) <= max_width {
        glyphs.ellipsis
    } else {
        ""
    };
    let available = max_width - width(suffix);
    let mut size = 0;
    let mut clipped = String::new();
    for grapheme in text.graphemes(true) {
        size += width(grapheme);
        if size > available {
            break;
        }
        clipped.push_str(grapheme);
    }
    clipped.push_str(suffix);
    clipped
}

pub(super) fn wrap(text: &str, limit: usize) -> Vec<String> {
    text.split('\n')
        .flat_map(|line| {
            let line = line.replace('\t', "    ");
            wrapped_rows(&line, limit)
                .into_iter()
                .map(move |row| line[row].to_owned())
        })
        .collect()
}

// Byte ranges into a single, tab-expanded paragraph. Keeping offsets lets a
// hyperlink retain its destination on every wrapped row.
pub(super) fn wrapped_rows(line: &str, limit: usize) -> Vec<std::ops::Range<usize>> {
    let limit = limit.max(1);
    let mut rows = Vec::new();
    let mut offset = 0;
    loop {
        let rest = &line[offset..];
        let mut used = 0;
        let mut boundary = rest.len();
        let mut word_break = None;
        for (index, grapheme) in rest.grapheme_indices(true) {
            used += width(grapheme);
            if used > limit && index > 0 {
                boundary = if grapheme == " " {
                    index + 1
                } else {
                    word_break.unwrap_or(index)
                };
                break;
            }
            if index > 0 && grapheme == " " && !rest[..index].trim().is_empty() {
                word_break = Some(index + 1);
            }
        }
        let visible = rest[..boundary].trim_end_matches(' ').len();
        rows.push(offset..offset + visible);
        offset += boundary;
        if offset == line.len() {
            return rows;
        }
    }
}

pub(super) fn composer(text: &str, cursor: usize, limit: usize) -> (Vec<String>, usize, usize) {
    let (rows, row, col) = composer_with_chips(text, cursor, &[], None, limit);
    (rows.into_iter().map(|r| r.text).collect(), row, col)
}

fn composer_with_chips(
    text: &str,
    cursor: usize,
    chips: &[Range<usize>],
    selection: Option<Range<usize>>,
    limit: usize,
) -> (Vec<ComposerRow>, usize, usize) {
    let limit = limit.max(1);
    let mut lines = vec![ComposerRow::new(0)];
    let mut column = 0;
    let mut caret = (0, 0);
    let in_chip = |index: usize| chips.iter().any(|range| range.contains(&index));
    let in_selection = |index: usize| {
        selection
            .as_ref()
            .is_some_and(|range| index >= range.start && index < range.end)
    };
    for (index, raw) in text.grapheme_indices(true) {
        if raw == "\n" {
            if index == cursor {
                caret = (lines.len() - 1, column);
            }
            if let Some(last) = lines.last_mut() {
                last.end_byte = index;
            }
            lines.push(ComposerRow::new(index + raw.len()));
            column = 0;
            continue;
        }
        let grapheme = if raw == "\t" { "    " } else { raw };
        let cells = width(grapheme);
        if column > 0 && column + cells > limit {
            if let Some(last) = lines.last_mut() {
                last.end_byte = index;
            }
            lines.push(ComposerRow::new(index));
            column = 0;
        }
        if index == cursor {
            caret = (lines.len() - 1, column);
        }
        let row = lines.last_mut().expect("composer always has a line");
        let start = row.text.len();
        row.text.push_str(grapheme);
        let end = row.text.len();
        if in_chip(index) {
            extend_chip_marks(&mut row.marks, start..end);
        }
        if in_selection(index) {
            extend_mark(&mut row.marks, start..end, Mark::Selected);
        }
        column += cells;
        row.cells.push((column, index));
        row.end_byte = index + raw.len();
    }
    if cursor == text.len() {
        if column >= limit {
            lines.push(ComposerRow::new(text.len()));
            column = 0;
        }
        caret = (lines.len() - 1, column);
    }
    (lines, caret.0, caret.1)
}

fn extend_mark(marks: &mut Vec<(Range<usize>, Mark)>, span: Range<usize>, kind: Mark) {
    if let Some((range, mark)) = marks.last_mut() {
        if *mark == kind && range.end == span.start {
            range.end = span.end;
            return;
        }
    }
    marks.push((span, kind));
}

fn extend_chip_marks(marks: &mut Vec<(Range<usize>, Mark)>, span: Range<usize>) {
    let len = marks.len();
    if len >= 2 {
        let can_merge = matches!(&marks[len - 2], (r, Mark::Tint(Tone::Gold)) if r.end == span.start)
            && matches!(&marks[len - 1], (r, Mark::Strong) if r.end == span.start);
        if can_merge {
            marks[len - 2].0.end = span.end;
            marks[len - 1].0.end = span.end;
            return;
        }
    }
    marks.push((span.clone(), Mark::Tint(Tone::Gold)));
    marks.push((span, Mark::Strong));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Thinking;

    #[test]
    fn assistant_links_survive_wrapping_and_close_before_other_cells() {
        let message = super::super::transcript::Message::new(
            Role::Assistant,
            "See [chart](https://example.org/a.png).",
        );
        let mut frame = Frame::new((30, 20), false);
        let mut linked_rows = 0;
        for (row, line) in message.lines(10).into_iter().enumerate() {
            if !line.links.is_empty() {
                linked_rows += 1;
            }
            frame
                .write_parts(
                    (0, row),
                    &line.left,
                    Tone::Body,
                    false,
                    &Glyphs::UNICODE,
                    Spans::of(&line),
                )
                .unwrap();
        }
        let output = String::from_utf8(frame.lines.concat()).unwrap();
        assert!(linked_rows >= 3);
        assert_eq!(
            output
                .matches("\x1b]8;;https://example.org/a.png\x1b\\")
                .count(),
            linked_rows
        );
        assert_eq!(output.matches("\x1b]8;;\x1b\\").count(), linked_rows);
        let user = super::super::transcript::Message::new(Role::User, "https://example.org");
        assert!(user.lines(20).iter().all(|line| line.links.is_empty()));
    }

    #[test]
    fn replies_show_markdown_as_bold_text_tinted_code_and_indented_code_blocks() {
        let message = super::super::transcript::Message::new(
            Role::Assistant,
            "## Plan\nRun **cargo test** and `ls`.\n```rust\nfn main() {}\n```\nRead **[the docs](https://example.org/d)** now.",
        );
        let lines = message.lines(60);
        let shown: Vec<&str> = lines.iter().map(|line| line.left.as_str()).collect();
        assert_eq!(
            shown,
            [
                "◆ TurnQ",
                "  Plan",
                "  Run cargo test and `ls`.",
                "",
                "    rust",
                "    fn main() {}",
                "    ",
                "",
                "  Read [the docs](https://example.org/d) now.",
            ]
        );
        assert!(lines[5].code && lines[4].code && lines[4].muted && lines[6].code);
        assert!(!lines[3].code && !lines[7].code);

        let mut frame = Frame::new((80, 20), true);
        for (row, line) in lines.iter().enumerate() {
            frame
                .write_parts(
                    (0, row),
                    &line.left,
                    Tone::Body,
                    false,
                    &Glyphs::UNICODE,
                    Spans::of(line),
                )
                .unwrap();
        }
        let row = |index: usize| String::from_utf8(frame.lines[index].clone()).unwrap();
        let (bold, plain) = ("\x1b[1m", "\x1b[22m");
        let tint = "\x1b[38;2;255;196;107m";
        let body = "\x1b[38;2;246;239;226m";
        assert!(
            row(1).contains(&format!("{plain}{body}  {bold}{tint}Plan")),
            "{:?}",
            row(1)
        );
        assert!(
            row(2).contains(&format!(
                "{plain}{body}  Run {bold}{body}cargo test{plain}{body} and {plain}{tint}`ls`{plain}{body}."
            )),
            "{:?}",
            row(2)
        );
        assert!(
            row(8).contains(&format!(
                "{plain}{body}  Read {bold}{body}\x1b]8;;https://example.org/d\x1b\\[the docs](https://example.org/d)\x1b]8;;\x1b\\{plain}{body} now."
            )),
            "{:?}",
            row(8)
        );
    }

    #[test]
    fn selected_text_gets_its_own_background_or_reverse_video_without_colour() {
        let marks = [(2..5, Mark::Selected)];
        let draw = |color| {
            let mut frame = Frame::new((30, 4), color);
            frame
                .write_parts(
                    (0, 0),
                    "a bcd e",
                    Tone::Body,
                    false,
                    &Glyphs::UNICODE,
                    Spans::marked(&marks),
                )
                .unwrap();
            String::from_utf8(frame.lines.concat()).unwrap()
        };
        let plain = draw(false);
        assert!(
            plain.contains("\x1b[27ma \x1b[22m\x1b[7mbcd\x1b[22m\x1b[27m e"),
            "{plain:?}"
        );
        let body = "\x1b[38;2;246;239;226m";
        let coloured = draw(true);
        assert!(
            coloured.contains(&format!(
                "\x1b[48;2;70;64;108m{body}bcd\x1b[22m\x1b[48;2;23;20;17m{body} e"
            )),
            "{coloured:?}"
        );

        // A wide character covers two cells and a cell past the text is its end.
        assert_eq!(
            [0, 1, 2, 3, 4, 9].map(|cell| byte_at("a界b", cell)),
            [0, 1, 1, 4, 5, 5]
        );
    }

    #[test]
    fn a_frame_repaints_only_the_rows_that_changed() {
        let paint = |rows: [&str; 3], caret| Painted {
            size: (20, 3),
            color: false,
            lines: rows.iter().map(|row| row.as_bytes().to_vec()).collect(),
            caret,
        };
        let first = paint(["header", "reply", ""], None);
        let full = String::from_utf8(first.repaint(None).unwrap()).unwrap();
        assert!(full.contains("\x1b[2J") && full.contains("header") && full.contains("reply"));

        let next = paint(["header", "reply grows", ""], None);
        let update = String::from_utf8(next.repaint(Some(&first)).unwrap()).unwrap();
        assert!(
            update.contains("\x1b[2;1H\x1b[0m\x1b[2Kreply grows"),
            "{update:?}"
        );
        assert!(!update.contains("header") && !update.contains("\x1b[2J"));
        assert!(update.starts_with("\x1b[?2026h") && update.ends_with("\x1b[?2026l"));

        // A row that emptied is erased, and an unchanged frame writes nothing.
        let cleared = paint(["header", "", ""], None);
        let erase = String::from_utf8(cleared.repaint(Some(&next)).unwrap()).unwrap();
        assert!(
            erase.contains("\x1b[2;1H\x1b[0m\x1b[2K\x1b[0m"),
            "{erase:?}"
        );
        assert!(cleared.repaint(Some(&cleared)).unwrap().is_empty());

        // Moving only the caret, or resizing, is still painted.
        let moved = paint(["header", "", ""], Some((4, 2)));
        let caret = String::from_utf8(moved.repaint(Some(&cleared)).unwrap()).unwrap();
        assert!(caret.contains("\x1b[3;5H") && !caret.contains("header"));
        let resized = Painted {
            size: (30, 3),
            ..paint(["header", "", ""], None)
        };
        assert!(String::from_utf8(resized.repaint(Some(&cleared)).unwrap())
            .unwrap()
            .contains("\x1b[2J"));
    }

    #[test]
    fn wraps_at_words_and_measures_graphemes_in_terminal_cells() {
        assert_eq!(
            wrap("short words wrap\n  indented code\n", 11),
            ["short words", "wrap", "  indented", "code", ""]
        );
        let (lines, row, col) = composer("A你好👩‍💻", "A你好".len(), 5);
        assert_eq!(lines, ["A你好", "👩‍💻"]);
        assert_eq!((row, col), (1, 0));
        assert_eq!(clip("Hello 🌻 wide", 8, &Glyphs::UNICODE), "Hello …");
    }

    #[test]
    fn compact_layout_reserves_composer_and_scrolls_choices() {
        let layout = Layout::new(8, 1, 3, false, false, 0, 0);
        assert!(layout.overlay < layout.input && layout.input < layout.footer);
        assert!(layout.goal_bar.is_none());
        assert!(layout.plan_bar.is_none());
        assert!(layout.queue_bar.is_none());
        let boxed = Layout::new(30, 2, 0, true, false, 0, 0);
        assert_eq!((boxed.top, boxed.input, boxed.footer), (25, 26, 29));
        let with_goal = Layout::new(30, 2, 0, true, true, 0, 0);
        // Goal docks above the composer with a 1-row breathing gap and never pushes the header/body top.
        assert_eq!(with_goal.body, boxed.body);
        assert_eq!(with_goal.goal_bar, Some(boxed.top - 2));
        // Goal and Tasks are mutually exclusive: when Goal is active, plan_bar stays hidden.
        let with_goal_and_plan = Layout::new(30, 2, 0, true, true, 3, 0);
        assert!(with_goal_and_plan.plan_bar.is_none());
        assert_eq!(with_goal_and_plan.goal_bar, Some(boxed.top - 2));
        let with_goal_and_overlay = Layout::new(30, 2, 5, true, true, 0, 0);
        assert_eq!(
            with_goal_and_overlay.overlay_end,
            with_goal_and_overlay.goal_bar.unwrap() - 1
        );
        let with_plan = Layout::new(30, 2, 0, true, false, 3, 0);
        assert_eq!(with_plan.plan_bar, Some((boxed.top - 3, boxed.top)));
        let with_queue = Layout::new(30, 2, 0, true, false, 0, 2);
        assert_eq!(with_queue.queue_bar, Some((boxed.top - 3, boxed.top - 1)));
        let with_all_three = Layout::new(30, 2, 0, true, true, 2, 1);
        assert_eq!(
            with_all_three.queue_bar,
            Some((boxed.top - 2, boxed.top - 1))
        );
        assert!(with_all_three.plan_bar.is_none());
        assert_eq!(with_all_three.goal_bar, Some(boxed.top - 4));
        let compact_goal = Layout::new(10, 1, 0, false, true, 0, 0);
        assert_eq!(compact_goal.goal_bar, Some(compact_goal.top - 1));
        assert_eq!(selection_offset(7, 9, 4), 5);
        assert_eq!(selection_offset(0, 9, 4), 0);
    }

    #[test]
    fn queue_dock_renders_single_and_multi_item_views() {
        let q = crate::queue::MessageQueue::default();
        q.push(crate::images::PromptInput::text_only(
            "Use vitest instead of jest",
        ));
        let one = q.snapshot();
        let mut frame = Frame::new((90, 10), false);
        frame
            .write_queue_dock(4..5, &one, false, &Glyphs::UNICODE)
            .unwrap();
        let row = String::from_utf8(frame.lines[4].clone()).unwrap();
        assert!(row.contains("▌"), "{row:?}");
        assert!(row.contains("Queue 1"), "{row:?}");
        assert!(row.contains("Use vitest instead of jest"), "{row:?}");
        assert!(row.contains("/queue"), "{row:?}");

        q.push(crate::images::PromptInput::text_only("Update README too"));
        let two = q.snapshot();
        let mut frame2 = Frame::new((90, 10), false);
        frame2
            .write_queue_dock(3..6, &two, true, &Glyphs::UNICODE)
            .unwrap();
        let header = String::from_utf8(frame2.lines[3].clone()).unwrap();
        let first = String::from_utf8(frame2.lines[4].clone()).unwrap();
        let second = String::from_utf8(frame2.lines[5].clone()).unwrap();
        assert!(
            header.contains("Queue 2") && header.contains("paused"),
            "{header:?}"
        );
        assert!(
            first.contains("1. ") && first.contains("Use vitest"),
            "{first:?}"
        );
        assert!(
            second.contains("2. ") && second.contains("Update README"),
            "{second:?}"
        );
    }

    #[test]
    fn goal_bar_uses_accent_rail_keeps_step_visible_and_renders_progress_meter() {
        let banner = GoalBanner {
            objective: "Refactor the entire authentication middleware across all services".into(),
            status: "running".into(),
            done: 3,
            total: 5,
            current_step: Some("Run integration tests".into()),
        };
        let mut frame = Frame::new((96, 10), false);
        frame.write_goal_bar(4, &banner, &Glyphs::UNICODE).unwrap();
        let row = String::from_utf8(frame.lines[4].clone()).unwrap();
        assert!(row.contains("▌"), "{row:?}");
        assert!(row.contains("Goal"), "{row:?}");
        assert!(
            !row.contains("◆"),
            "should not reuse header brand mark: {row:?}"
        );
        assert!(row.contains("›"), "{row:?}");
        assert!(row.contains("Run integration tests"), "{row:?}");
        assert!(row.contains("━━━") && row.contains("┄┄"), "{row:?}");
        assert!(row.contains("3/5"), "{row:?}");
        assert!(row.contains("/goal") && row.contains(" status"), "{row:?}");

        let done_banner = GoalBanner {
            objective: "Ship release".into(),
            status: "done".into(),
            done: 4,
            total: 4,
            current_step: None,
        };
        let mut done_frame = Frame::new((96, 10), false);
        done_frame
            .write_goal_bar(4, &done_banner, &Glyphs::UNICODE)
            .unwrap();
        let done_row = String::from_utf8(done_frame.lines[4].clone()).unwrap();
        assert!(done_row.contains("✓ Goal"), "{done_row:?}");
        assert!(done_row.contains("━━━━━"), "{done_row:?}");
        assert!(done_row.contains("4/4"), "{done_row:?}");

        let paused_banner = GoalBanner {
            objective: "Ship release".into(),
            status: "paused".into(),
            done: 1,
            total: 4,
            current_step: Some("Hidden while paused".into()),
        };
        let mut paused_frame = Frame::new((96, 10), false);
        paused_frame
            .write_goal_bar(4, &paused_banner, &Glyphs::UNICODE)
            .unwrap();
        let paused_row = String::from_utf8(paused_frame.lines[4].clone()).unwrap();
        assert!(paused_row.contains("paused"), "{paused_row:?}");
        assert!(
            !paused_row.contains("Hidden while paused"),
            "{paused_row:?}"
        );
    }

    fn test_header(model: &str, provider: &str, used: usize, limit: usize) -> Header {
        Header {
            model: model.into(),
            provider: provider.into(),
            adapter: "off".into(),
            context: crate::session::ContextUsage {
                used,
                limit,
                is_estimate: true,
            },
            thinking: Thinking::Off,
            vision: true,
            computer_control: false,
            yolo: false,
            bg_tasks: 0,
            goal: None,
            speed: None,
            instructions: None,
        }
    }

    /// The header row as a terminal without colour shows it.
    fn header_row(detail: &HeaderDetail, limit: usize, glyphs: &Glyphs) -> String {
        let mut left = String::new();
        if detail.brand {
            left = format!("{} TurnQ  ", glyphs.mark);
        }
        left.push_str(&detail.names);
        let mut right = detail.label.to_owned();
        if detail.show_meter {
            right.push_str(&glyphs.filled.repeat(detail.filled));
            right.push_str(&glyphs.empty.repeat(METER_CELLS - detail.filled));
            right.push(' ');
        }
        right.push_str(&detail.percent);
        if !detail.stage.is_empty() {
            right = format!("{}   {right}", detail.stage);
        }
        let gap = limit.saturating_sub(width(&left) + width(&right));
        format!("{left}{}{right}", " ".repeat(gap))
    }

    #[test]
    fn header_names_the_model_and_fills_exactly_ten_meter_cells() {
        for (used, percent, cells) in [
            (0, "0%", 0),
            (200, "20%", 2),
            (700, "70%", 7),
            (1000, "100%", 10),
            (2000, "100%", 10),
        ] {
            let header = test_header("qwen3", "llama.cpp", used, 1000);
            let detail = HeaderDetail::new(&header, None, 80, &Glyphs::UNICODE);
            assert_eq!(detail.filled, cells);
            let row = header_row(&detail, 80, &Glyphs::UNICODE);
            assert!(row.starts_with("◆ TurnQ  qwen3 · llama.cpp "), "{row}");
            let meter = format!("{}{}", "━".repeat(cells), "┄".repeat(10 - cells));
            assert!(
                row.ends_with(&format!("context {meter} {percent}")),
                "{row}"
            );
            assert_eq!(width(&row), 80);
        }
    }

    #[test]
    fn footer_names_thinking_speed_and_an_active_adapter() {
        let mut header = test_header("kern-27b", "llama.cpp", 0, 1000);
        assert_eq!(status_fields(&header, 0).0, "Thinking off");
        header.thinking = Thinking::Low;
        header.speed = Some(41.6);
        header.adapter = "auto · nextjs16 @ 1".into();
        let (text, marks) = status_fields(&header, 0);
        assert_eq!(text, "Thinking low · 42 tok/s · LoRA auto · nextjs16 @ 1");

        header.computer_control = true;
        assert_eq!(
            status_fields(&header, 0).0,
            "Thinking low · 42 tok/s · LoRA auto · nextjs16 @ 1 · Computer on"
        );
        // Active goal is docked above the input, not repeated in the footer.
        header.goal = Some(GoalBanner {
            objective: "Ship release".into(),
            status: "running".into(),
            done: 3,
            total: 5,
            current_step: Some("Run tests".into()),
        });
        assert_eq!(
            status_fields(&header, 1).0,
            "Thinking low · 42 tok/s · LoRA auto · nextjs16 @ 1 · Computer on · 1 process"
        );
        assert_eq!(
            status_fields(&header, 2).0,
            "Thinking low · 42 tok/s · LoRA auto · nextjs16 @ 1 · Computer on · 2 processes"
        );
        header.computer_control = false;
        header.yolo = true;
        assert_eq!(
            status_fields(&header, 0).0,
            "Thinking low · 42 tok/s · LoRA auto · nextjs16 @ 1 · YOLO on"
        );
        header.yolo = false;
        header.goal = None;
        let values: Vec<_> = marks
            .iter()
            .map(|(bytes, _)| &text[bytes.clone()])
            .collect();
        assert_eq!(values, ["low", "42", "auto · nextjs16 @ 1"]);
        header.thinking = Thinking::Auto;
        header.speed = Some(7.3);
        header.adapter = "off".into();
        assert_eq!(status_fields(&header, 0).0, "Thinking auto · 7.3 tok/s");
    }

    #[test]
    fn context_rounds_the_percent_and_segments_independently() {
        for (used, limit, percent, filled) in [
            (49, 1000, "5%", 0),
            (50, 1000, "5%", 1),
            (949, 1000, "95%", 9),
            (950, 1000, "95%", 10),
            (1, 0, "0%", 0),
            (usize::MAX, usize::MAX, "100%", 10),
        ] {
            let header = test_header("m", "p", used, limit);
            let detail = HeaderDetail::new(&header, None, 80, &Glyphs::UNICODE);
            assert_eq!(detail.percent, percent);
            assert_eq!(detail.filled, filled);
        }
    }

    #[test]
    fn header_elides_both_names_by_terminal_cells_at_narrow_width() {
        let header = test_header(
            "推理模型 👩‍💻 Extended model name",
            "供應商 · OpenAI-compatible",
            700,
            1000,
        );
        let cells = frame_width(40);
        let detail = HeaderDetail::new(&header, None, cells, &Glyphs::UNICODE);
        let row = header_row(&detail, cells, &Glyphs::UNICODE);
        assert!(row.starts_with("◆ TurnQ  推理… · 供應…"), "{row}");
        assert!(row.ends_with("  ━━━━━━━┄┄┄ 70%"), "{row}");
        assert_eq!(width(&row), cells);

        let header = test_header("short", "openai-compatible", 1000, 1000);
        let detail = HeaderDetail::new(&header, None, frame_width(40), &Glyphs::ASCII);
        assert_eq!(
            header_row(&detail, frame_width(40), &Glyphs::ASCII),
            "* TurnQ  short · o...  ########## 100%"
        );
    }

    #[test]
    fn tiny_header_keeps_the_percentage_and_then_the_meter_and_the_brand() {
        let header = test_header("model", "provider", 7, 10);
        let row = |limit| {
            let detail = HeaderDetail::new(&header, None, limit, &Glyphs::UNICODE);
            header_row(&detail, limit, &Glyphs::UNICODE)
        };
        assert_eq!(row(3), "70%");
        assert_eq!(row(10), "       70%");
        assert_eq!(row(17), "   ━━━━━━━┄┄┄ 70%");
        assert_eq!(row(23), "◆ TurnQ  ━━━━━━━┄┄┄ 70%");
    }

    #[test]
    fn modal_sizes_to_content_with_padding_and_caps_tall_content() {
        let short = Modal {
            title: "Tasks".into(),
            body: "Tasks (1/2 done):\n  [x] Inspect code\n  [~] Fix modal".into(),
            refresh_command: Some("/tasks".into()),
            scroll: 0,
        };
        let layout = modal_layout(&short, 100, 4..34).expect("modal fits");
        // Short 3-line modal should take 3 content lines + 2 padding rows + 2 borders = 7 rows (not 30).
        assert_eq!(layout.lines.len(), 3);
        assert_eq!(layout.pad_y, 1);
        assert_eq!(layout.box_h, 7);
        assert_eq!(layout.viewport, 3);
        // Should stay narrow to fit content + padding rather than stretching across all 100 cols.
        assert!(layout.box_w < 50, "got box_w={}", layout.box_w);
        assert!(layout.box_x > 0, "modal should be horizontally centered");
        assert!(layout.box_top > 4, "modal should be vertically centered");

        // Tall content caps cleanly below full body height with 1-row top/bottom margin and scrolls.
        let long_body = (1..=60)
            .map(|i| format!("Line {i}: sample log output line"))
            .collect::<Vec<_>>()
            .join("\n");
        let tall = Modal {
            title: "Logs".into(),
            body: long_body,
            refresh_command: None,
            scroll: 0,
        };
        let tall_layout = modal_layout(&tall, 100, 4..34).expect("tall modal fits");
        assert_eq!(tall_layout.box_h, 28); // body_h(30) - 2 margin
        assert_eq!(tall_layout.pad_y, 1);
        assert_eq!(tall_layout.viewport, 24); // 28 - 2 borders - 2 pad_y
        assert!(tall_layout.lines.len() > tall_layout.viewport);
    }

    #[test]
    fn header_gives_the_stage_room_before_the_names() {
        let header = test_header("kern-27b", "llama.cpp", 0, 1000);
        let stage = "⠙ Loading model weights into GPU/RAM…";
        let wide = HeaderDetail::new(&header, Some(stage), 100, &Glyphs::UNICODE);
        assert_eq!(wide.stage, stage);
        assert_eq!(wide.names, "kern-27b · llama.cpp");
        let narrow = HeaderDetail::new(&header, Some(stage), 60, &Glyphs::UNICODE);
        assert_eq!(narrow.stage, "⠙ Loading model weights into GPU…");
        assert!(narrow.names.is_empty());
        assert_eq!(width(&header_row(&narrow, 60, &Glyphs::UNICODE)), 60);
        let tiny = HeaderDetail::new(&header, Some(stage), 26, &Glyphs::UNICODE);
        assert!(tiny.stage.is_empty() && tiny.brand);
    }
}
