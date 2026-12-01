use super::panel::{Panel, RAIL_MIN_WIDTH};
use super::transcript::{format_duration, Link};
use super::{
    Chat, Choice, Glyphs, Header, Overlay, Phase, Role, OPENING_MARK, OPENING_MARK_COMPACT,
};
use crate::events::terminal_text;
use crate::session::ContextUsage;
use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::queue;
use crossterm::style::{
    Attribute, Color, Print, SetAttribute, SetBackgroundColor, SetForegroundColor,
};
use crossterm::terminal::{Clear, ClearType};
use std::io::{self, Write};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

mod session_picker;
pub(crate) use session_picker::matches_session_name;
mod setup_view;
mod tasklist;
pub(crate) use setup_view::SetupView;

const MAX_FRAME_WIDTH: usize = 108;
const INK: Color = rgb(23, 20, 17);
const PAPER: Color = rgb(246, 239, 226);
const SOFT: Color = rgb(190, 174, 158);
const MUTED: Color = rgb(154, 138, 121);
const TANGERINE: Color = rgb(255, 133, 71);
const RULE: Color = rgb(73, 58, 48);
const CONTEXT_CELLS: &str = "||||||||||";

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::Rgb { r, g, b }
}

#[derive(Clone, Copy)]
enum Tone {
    Accent,
    Body,
    Soft,
    Muted,
    Rule,
}

struct Frame {
    out: Vec<u8>,
    cols: usize,
    rows: usize,
    left: usize,
    width: usize,
    color: bool,
}

impl Frame {
    fn new((cols, rows): (usize, usize), color: bool) -> io::Result<Self> {
        let width = frame_width(cols);
        let left = cols.saturating_sub(width) / 2;
        let mut out = Vec::new();
        queue!(out, Hide, SetAttribute(Attribute::Reset))?;
        if color {
            queue!(out, SetBackgroundColor(INK), SetForegroundColor(PAPER))?;
        }
        queue!(out, Clear(ClearType::All))?;
        Ok(Self {
            out,
            cols,
            rows,
            left,
            width,
            color,
        })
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
        self.write_parts((x, y), text, tone, bold, glyphs, &[])
    }

    fn write_parts(
        &mut self,
        (x, y): (usize, usize),
        text: &str,
        tone: Tone,
        bold: bool,
        glyphs: &Glyphs,
        links: &[Link],
    ) -> io::Result<()> {
        if x >= self.width || y >= self.rows || self.left + x >= self.cols || text.is_empty() {
            return Ok(());
        }
        let limit = (self.width - x).min(self.cols.saturating_sub(self.left + x));
        let text = clip(text, limit, glyphs);
        if text.is_empty() {
            return Ok(());
        }
        queue!(
            self.out,
            MoveTo((self.left + x) as u16, y as u16),
            SetAttribute(Attribute::Reset)
        )?;
        if self.color {
            let color = match tone {
                Tone::Accent => TANGERINE,
                Tone::Body => PAPER,
                Tone::Soft => SOFT,
                Tone::Muted => MUTED,
                Tone::Rule => RULE,
            };
            queue!(self.out, SetBackgroundColor(INK), SetForegroundColor(color))?;
        }
        if bold {
            queue!(self.out, SetAttribute(Attribute::Bold))?;
        }
        if links.is_empty() {
            return queue!(self.out, Print(text));
        }
        let mut offset = 0;
        for link in links {
            // The one possible over-wide grapheme is replaced by the clipping
            // marker. Its byte offsets no longer index the visible text.
            let Some(label) = text.get(link.bytes.clone()) else {
                break;
            };
            queue!(self.out, Print(&text[offset..link.bytes.start]))?;
            crate::reply_links::write_link(&mut self.out, &link.target, label)?;
            offset = link.bytes.end;
        }
        queue!(self.out, Print(&text[offset..]))
    }

    fn flush(mut self, caret: Option<(usize, usize)>) -> io::Result<()> {
        queue!(self.out, SetAttribute(Attribute::Reset))?;
        if let Some((x, y)) = caret {
            if self.rows > 0 && self.cols > 0 {
                queue!(
                    self.out,
                    MoveTo(
                        (self.left + x).min(self.cols - 1) as u16,
                        y.min(self.rows - 1) as u16
                    ),
                    Show
                )?;
            }
        }
        let mut stdout = io::stdout().lock();
        stdout.write_all(&self.out)?;
        stdout.flush()
    }

    fn write_metadata(&mut self, row: usize, header: &Header, glyphs: &Glyphs) -> io::Result<()> {
        let detail = HeaderDetail::new(header, self.width, glyphs);
        queue!(
            self.out,
            MoveTo(self.left as u16, row as u16),
            SetAttribute(Attribute::Reset)
        )?;
        if self.color {
            queue!(self.out, SetBackgroundColor(INK), SetForegroundColor(SOFT))?;
        }
        queue!(self.out, Print(detail.names))?;
        if detail.show_meter {
            if self.color {
                let (used, remaining) = CONTEXT_CELLS.split_at(detail.filled);
                if !used.is_empty() {
                    queue!(self.out, SetForegroundColor(TANGERINE), Print(used))?;
                }
                if !remaining.is_empty() {
                    queue!(self.out, SetForegroundColor(MUTED), Print(remaining))?;
                }
                queue!(self.out, SetForegroundColor(SOFT))?;
            } else {
                queue!(self.out, Print(CONTEXT_CELLS))?;
            }
            queue!(self.out, Print(' '))?;
        }
        queue!(self.out, Print(detail.percent))
    }
}

#[derive(Clone, Copy)]
struct Layout {
    separator: usize,
    body: usize,
    overlay: usize,
    input: usize,
    footer: usize,
}

impl Layout {
    fn new(rows: usize, draft: usize, overlay: usize) -> Self {
        let separator = if rows >= 12 { 3 } else { 1 };
        let body = separator + usize::from(rows >= 12) + 1;
        let footer = rows.saturating_sub(1);
        let input = footer.saturating_sub(draft.max(1));
        let overlay = input.saturating_sub(1 + overlay);
        Self {
            separator,
            body,
            overlay,
            input,
            footer,
        }
    }
}

pub(super) fn draw(chat: &Chat) -> io::Result<()> {
    let (cols, rows) = chat.dimensions;
    if rows < 3 || cols < 8 {
        return Ok(());
    }
    let glyphs = &chat.glyphs;
    let mut frame = Frame::new(chat.dimensions, chat.color)?;
    let mut composer_x = if frame.width >= 16 { 3 } else { 0 };
    composer_x = composer_x.min(frame.width.saturating_sub(1));
    let composer_width = frame.width.saturating_sub(composer_x + 1).max(1);
    let (draft, caret_row, caret_col) =
        composer(chat.editor.text(), chat.editor.cursor(), composer_width);
    let max_draft = if rows >= 14 { 3 } else { 1 };
    let visible_draft = draft.len().min(max_draft);
    let draft_start = caret_row
        .saturating_sub(visible_draft - 1)
        .min(draft.len() - visible_draft);
    let palette = if chat.panel_focused() {
        None
    } else {
        chat.current_overlay()
    };
    let picker_rows = palette.as_ref().map_or_else(Vec::new, picker_rows);
    let preliminary = Layout::new(rows, visible_draft, 0);
    let overlay_room = preliminary.input.saturating_sub(preliminary.separator + 2);
    let picker_controls = usize::from(overlay_room >= 3);
    let note_limit = overlay_room.saturating_sub(2 + picker_controls).min(4);
    let note_lines = palette
        .as_ref()
        .and_then(|view| view.note)
        .map_or_else(Vec::new, |note| wrap(note, frame.width.saturating_sub(2)));
    let note_count = note_lines.len().min(note_limit);
    let max_choices = if rows < 6 {
        0
    } else {
        (rows / 3)
            .clamp(1, 7)
            .min(overlay_room.saturating_sub(1 + note_count + picker_controls))
    };
    let choices_shown = palette
        .as_ref()
        .map_or(0, |_| picker_rows.len().max(1).min(max_choices));
    let overlay_height = if choices_shown == 0 {
        0
    } else {
        choices_shown + note_count + 1 + picker_controls
    };
    let layout = Layout::new(rows, visible_draft, overlay_height);

    let title = if chat.mode != crate::session::WorkMode::Build || chat.tasklist.is_active() {
        format!("TurnQ · {}", chat.mode.label())
    } else {
        "TurnQ".to_owned()
    };
    let header_row = usize::from(rows >= 12);
    frame.write(0, header_row, &title, Tone::Accent, true, glyphs)?;
    let phase = match chat.phase {
        Phase::Ready => "",
        Phase::Working => "Working",
        Phase::Thinking => "Generating",
        Phase::Reasoning => "Thinking",
        Phase::Streaming => "Responding",
        Phase::Cancelling => "Cancelling",
    };
    let status = if phase.is_empty() {
        chat.header.identity.clone()
    } else {
        format!("{} · {phase}{}", chat.header.identity, glyphs.ellipsis)
    };
    let room = frame.width.saturating_sub(width(&title) + 2);
    let state = if width(&status) <= room || phase.is_empty() {
        clip(&status, room, glyphs)
    } else {
        clip(phase, room, glyphs)
    };
    let state_width = width(&state);
    if state_width + width(&title) + 2 <= frame.width {
        frame.write(
            frame.width - state_width,
            header_row,
            &state,
            Tone::Soft,
            false,
            glyphs,
        )?;
    }
    if rows >= 7 {
        let row = if rows >= 12 { 2 } else { 1 };
        frame.write_metadata(row, &chat.header, glyphs)?;
    }
    let rule = glyphs.line.repeat(frame.width);
    if rows >= 12 && layout.separator < layout.input.saturating_sub(1) {
        frame.write(0, layout.separator, &rule, Tone::Rule, false, glyphs)?;
    }

    let body_end = layout.overlay.min(layout.input.saturating_sub(1));
    if body_end > layout.body {
        draw_body(&mut frame, chat, layout.body, body_end)?;
    }

    if let Some(palette) = palette.filter(|_| choices_shown > 0) {
        let border_row = layout.overlay;
        frame.write(0, border_row, &rule, Tone::Rule, false, glyphs)?;
        let title = format!(" {} ", palette.title);
        frame.write(1, border_row, &title, Tone::Accent, true, glyphs)?;
        for (index, note) in note_lines.iter().take(note_count).enumerate() {
            frame.write(1, border_row + 1 + index, note, Tone::Soft, false, glyphs)?;
        }
        let option_row = border_row + 1 + note_count;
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
            let selected_row = picker_rows
                .iter()
                .position(
                    |row| matches!(row, PickerRow::Choice(index, _) if *index == palette.selected),
                )
                .unwrap_or(0);
            let offset = selection_offset(selected_row, picker_rows.len(), choices_shown);
            let name_col = if frame.width >= 24 { 3 } else { 1 };
            let desc_col = if frame.width >= 45 {
                (frame.width * 4 / 10).clamp(17, 33)
            } else {
                frame.width
            };
            for (row, item) in picker_rows
                .iter()
                .skip(offset)
                .take(choices_shown)
                .enumerate()
            {
                let y = option_row + row;
                match item {
                    PickerRow::Group(group) => {
                        frame.write(1, y, group, Tone::Muted, true, glyphs)?
                    }
                    PickerRow::Choice(index, choice) => {
                        let active = *index == palette.selected;
                        let tone = if active { Tone::Accent } else { Tone::Body };
                        if active {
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
                        frame.write(desc_col, y, &choice.detail, Tone::Muted, false, glyphs)?;
                    }
                }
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
            frame.write(
                1,
                option_row + choices_shown,
                controls,
                Tone::Muted,
                false,
                glyphs,
            )?;
        }
    }

    let show_statusline = chat.statusline.enabled && chat.statusline.has_fields();
    if layout.input > 0 {
        frame.write(0, layout.input - 1, &rule, Tone::Rule, false, glyphs)?;
        if show_statusline && chat.phase != Phase::Ready {
            let cancel = if frame.width >= 16 {
                " Ctrl+C cancel "
            } else {
                "^C cancel"
            };
            frame.write(
                frame.width.saturating_sub(width(cancel)),
                layout.input - 1,
                cancel,
                Tone::Muted,
                false,
                glyphs,
            )?;
        }
    }
    if composer_x > 0 {
        frame.write(0, layout.input, glyphs.chevron, Tone::Accent, true, glyphs)?;
    }
    if chat.editor.text().is_empty() {
        frame.write(
            composer_x,
            layout.input,
            "Message TurnQ",
            Tone::Muted,
            false,
            glyphs,
        )?;
    } else {
        for (index, text) in draft
            .iter()
            .skip(draft_start)
            .take(visible_draft)
            .enumerate()
        {
            frame.write(
                composer_x,
                layout.input + index,
                text,
                Tone::Body,
                false,
                glyphs,
            )?;
        }
    }
    if show_statusline {
        frame.write(
            0,
            layout.footer,
            &statusline(chat),
            Tone::Soft,
            false,
            glyphs,
        )?;
    } else {
        frame.write(
            0,
            layout.footer,
            keybindings(chat, frame.width),
            Tone::Muted,
            false,
            glyphs,
        )?;
    }
    let caret = if chat.overlay.is_some() || chat.panel_focused() {
        None
    } else {
        Some((
            composer_x + caret_col,
            layout.input + caret_row - draft_start,
        ))
    };
    frame.flush(caret)
}

fn keybindings(chat: &Chat, width: usize) -> &'static str {
    if chat.phase != Phase::Ready {
        if width < 16 {
            "^C cancel"
        } else {
            "Ctrl+C cancel   PgUp/PgDn scroll"
        }
    } else if width < 10 {
        "Enter"
    } else if chat.rail.is_some() && !chat.panel_focused() {
        "Enter send   / commands   Ctrl+F panel"
    } else if chat.scroll > 0 && !chat.panel_focused() {
        "PgUp/PgDn scroll   End latest"
    } else if width >= 65 {
        "Enter send   Alt+Enter newline   / commands   PgUp/PgDn scroll"
    } else if width >= 38 {
        "Enter send  / commands  Ctrl+P palette"
    } else if width >= 22 {
        "Enter send  / commands"
    } else {
        "Enter send"
    }
}

fn frame_width(cols: usize) -> usize {
    let margin = match cols {
        0..=19 => 0,
        20..=59 => 1,
        60..=89 => 2,
        _ => 3,
    };
    cols.saturating_sub(2 * margin).clamp(1, MAX_FRAME_WIDTH)
}

pub(super) fn rail_is_wide(cols: usize) -> bool {
    frame_width(cols) >= RAIL_MIN_WIDTH
}

pub(super) fn transcript_width(chat: &Chat) -> usize {
    let width = frame_width(chat.dimensions.0);
    if (chat.rail.is_some() || chat.tasklist.is_active()) && rail_is_wide(chat.dimensions.0) {
        width - rail_width(width) - 3
    } else {
        width
    }
}

fn rail_width(width: usize) -> usize {
    (width / 3).clamp(24, 35)
}

/// Keep the extension's heading, content and keyboard controls usable when it
/// shares the right column with live tasks. The task section comes first.
fn task_rail_rows(chat: &Chat, height: usize) -> usize {
    if !chat.tasklist.is_active() {
        return 0;
    }
    if chat.rail.is_none() {
        return height;
    }
    if height < 8 {
        return usize::from(height > 1 && !chat.rail_focused);
    }
    let desired = 3 + chat.tasklist.tasks.len() * 2;
    desired.min(height / 2).min(height - 5)
}

pub(super) fn panel_space(chat: &Chat, modal: bool) -> (usize, usize) {
    let frame_width = frame_width(chat.dimensions.0);
    let width = if !modal && rail_is_wide(chat.dimensions.0) {
        rail_width(frame_width)
    } else {
        frame_width.min(70).saturating_sub(2).max(1)
    };
    let rows = chat.dimensions.1;
    let composer_x = if frame_width >= 16 { 3 } else { 0 };
    let (draft, _, _) = composer(
        chat.editor.text(),
        chat.editor.cursor(),
        frame_width.saturating_sub(composer_x + 1),
    );
    let visible_draft = draft.len().min(if rows >= 14 { 3 } else { 1 });
    let layout = Layout::new(rows, visible_draft, 0);
    let mut rows = layout.overlay.saturating_sub(layout.body);
    if !modal && rail_is_wide(chat.dimensions.0) {
        rows -= task_rail_rows(chat, rows);
    }
    (width, rows.saturating_sub(4).max(1))
}

fn draw_body(frame: &mut Frame, chat: &Chat, start: usize, end: usize) -> io::Result<()> {
    let rail_wide = rail_is_wide(chat.dimensions.0);
    if let Some(panel) = chat.modal.as_ref().or_else(|| {
        if chat.rail_focused && !rail_wide {
            chat.rail.as_ref()
        } else {
            None
        }
    }) {
        let width = frame.width.min(70).saturating_sub(2).max(1);
        let x = frame.width.saturating_sub(width) / 2;
        return draw_panel(
            frame,
            panel,
            x,
            start,
            end,
            width,
            "Plugin view",
            true,
            &chat.glyphs,
        );
    }
    let content_width = transcript_width(chat);
    let transcript_end = if !rail_wide && chat.tasklist.is_active() {
        tasklist::draw_compact(frame, chat, start, end, content_width)?
    } else {
        end
    };
    if chat.messages.is_empty() {
        welcome(
            frame,
            content_width,
            start,
            transcript_end - start,
            &chat.glyphs,
        )?;
    } else {
        let content = chat.transcript(content_width);
        let height = transcript_end - start;
        let bottom = content
            .len()
            .saturating_sub(chat.scroll.min(content.len().saturating_sub(height)));
        let first = bottom.saturating_sub(height);
        for (index, line) in content[first..bottom].iter().enumerate() {
            let tone = match (line.role, line.heading) {
                (Role::Assistant, true) => Tone::Accent,
                (Role::User, true) => Tone::Soft,
                _ if line.muted || line.role == Role::Notice => Tone::Muted,
                _ => Tone::Body,
            };
            let y = start + index;
            frame.write_parts(
                (0, y),
                &clip(&line.left, content_width, &chat.glyphs),
                tone,
                line.heading,
                &chat.glyphs,
                &line.links,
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
        }
    }
    if rail_wide && (chat.rail.is_some() || chat.tasklist.is_active()) {
        let border = if chat.glyphs.line == "-" { "|" } else { "│" };
        for row in start..end {
            frame.write(
                content_width + 1,
                row,
                border,
                Tone::Rule,
                false,
                &chat.glyphs,
            )?;
        }
        let x = content_width + 3;
        let width = rail_width(frame.width);
        let task_rows = task_rail_rows(chat, end - start);
        if task_rows > 0 {
            let gap = usize::from(chat.rail.is_some() && task_rows > 3);
            tasklist::draw_rail(frame, chat, x, start, width, task_rows - gap)?;
        }
        if let Some(panel) = &chat.rail {
            draw_panel(
                frame,
                panel,
                x,
                start + task_rows,
                end,
                width,
                "Plugin context",
                chat.rail_focused,
                &chat.glyphs,
            )?;
        }
    }
    Ok(())
}

fn draw_panel(
    frame: &mut Frame,
    panel: &Panel,
    x: usize,
    start: usize,
    end: usize,
    width: usize,
    heading: &str,
    focused: bool,
    glyphs: &Glyphs,
) -> io::Result<()> {
    if heading == "Plugin view" && width > heading.len() + 4 {
        frame.write(
            x,
            start,
            &glyphs.line.repeat(width),
            Tone::Rule,
            false,
            glyphs,
        )?;
        let label = format!(" {heading} ");
        frame.write(x + 1, start, &label, Tone::Accent, true, glyphs)?;
    } else {
        frame.write(
            x,
            start,
            heading,
            if focused { Tone::Accent } else { Tone::Muted },
            true,
            glyphs,
        )?;
    }
    if end <= start + 1 {
        return Ok(());
    }
    frame.write(
        x,
        start + 1,
        &clip(
            &terminal_text(panel.title()).replace('\n', " "),
            width,
            glyphs,
        ),
        Tone::Body,
        true,
        glyphs,
    )?;
    let has_controls = focused && end > start + 2;
    let body_start = start + 3;
    let height = end.saturating_sub(body_start + usize::from(has_controls));
    let lines = panel.lines(width);
    let first = panel.scroll.min(lines.len().saturating_sub(height));
    for (index, (text, heading)) in lines.iter().skip(first).take(height).enumerate() {
        frame.write(
            x,
            body_start + index,
            &clip(text, width, glyphs),
            if *heading { Tone::Soft } else { Tone::Body },
            *heading,
            glyphs,
        )?;
    }
    if has_controls {
        let controls = if width >= 34 {
            "↑/↓ scroll   PgUp/PgDn   Esc back"
        } else if width >= 20 {
            "↑/↓ scroll  Esc back"
        } else {
            "Esc back"
        };
        frame.write(
            x,
            end - 1,
            &clip(controls, width, glyphs),
            Tone::Muted,
            false,
            glyphs,
        )?;
    }
    Ok(())
}

struct HeaderDetail {
    names: String,
    percent: String,
    filled: usize,
    show_meter: bool,
}

impl HeaderDetail {
    fn new(header: &Header, limit: usize, glyphs: &Glyphs) -> Self {
        let percent = format!("{}%", header.context.percent());
        let meter_width = CONTEXT_CELLS.len() + 1 + width(&percent);
        let name_cells = limit.saturating_sub(meter_width + width(" ·  | "));
        let names = match name_cells {
            0 | 1 => String::new(),
            _ => {
                let model_width = width(&header.model);
                let provider_limit = if model_width <= name_cells / 2 {
                    name_cells - model_width
                } else {
                    name_cells / 2
                };
                let provider = clip(&header.provider, provider_limit, glyphs);
                let model = clip(&header.model, name_cells - width(&provider), glyphs);
                format!("{model} · {provider} | ")
            }
        };
        Self {
            names,
            percent: clip(&percent, limit, glyphs),
            filled: header.context.rounded(CONTEXT_CELLS.len()),
            show_meter: meter_width <= limit,
        }
    }
}

fn context_label(context: &ContextUsage) -> String {
    let percent = context.percent();
    let estimate = if context.is_estimate { "~" } else { "" };
    format!("Context {estimate}{percent}%")
}

fn statusline(chat: &Chat) -> String {
    let preferences = &chat.statusline;
    let mut fields = Vec::new();
    if preferences.model {
        fields.push(format!("Model {}", chat.header.model));
    }
    if preferences.provider {
        fields.push(format!("Provider {}", chat.header.provider));
    }
    if preferences.adapter {
        fields.push(format!("LoRA {}", chat.header.adapter));
    }
    if preferences.context {
        fields.push(context_label(&chat.header.context));
    }
    if preferences.duration {
        fields.push(chat.last_duration.map_or_else(
            || "No completed turn".to_owned(),
            |duration| format!("Last completed {}", format_duration(duration)),
        ));
    }
    for segment in &preferences.segments {
        if let Ok(rendered) = crate::statusline::expand(segment, |key| match key {
            "directory" => chat.directory.clone(),
            "model" => chat.header.model.clone(),
            "provider" => chat.header.provider.clone(),
            "adapter" => chat.header.adapter.clone(),
            "context.used" => chat.header.context.used.to_string(),
            "context.limit" => chat.header.context.limit.to_string(),
            "context.percent" => chat.header.context.percent().to_string(),
            "usage.input" | "usage.output" | "usage.total" => {
                let usage = &chat.header.usage;
                let tokens = match key {
                    "usage.input" => usage.input,
                    "usage.output" => usage.output,
                    _ => usage.total,
                };
                tokens.map_or_else(|| "—".into(), |n| n.to_string())
            }
            "duration" => chat
                .last_duration
                .map(format_duration)
                .unwrap_or_else(|| "—".into()),
            "branch" => chat
                .repository
                .info
                .branch
                .clone()
                .unwrap_or_else(|| "—".into()),
            "pr" => chat
                .repository
                .info
                .pr
                .clone()
                .unwrap_or_else(|| "—".into()),
            rail => chat
                .rail
                .as_ref()
                .and_then(|panel| {
                    let label = rail.strip_prefix("rail.")?;
                    panel
                        .content
                        .fields
                        .iter()
                        .find(|field| field.label == label)
                })
                .map_or_else(|| "—".into(), |field| field.value.clone()),
        }) {
            fields.push(rendered);
        }
    }
    fields.join("  ·  ")
}

enum PickerRow<'a> {
    Group(&'a str),
    Choice(usize, &'a Choice),
}

fn picker_rows<'a>(palette: &Overlay<'a>) -> Vec<PickerRow<'a>> {
    let mut rows = Vec::new();
    let mut last_group = None;
    for (index, choice) in palette.choices.iter().enumerate() {
        if let Some(group) = choice.group().filter(|group| Some(*group) != last_group) {
            rows.push(PickerRow::Group(group));
        }
        rows.push(PickerRow::Choice(index, choice));
        last_group = choice.group();
    }
    rows
}

fn welcome(
    frame: &mut Frame,
    width_limit: usize,
    start: usize,
    height: usize,
    glyphs: &Glyphs,
) -> io::Result<()> {
    let art = if width_limit >= 64 && height >= OPENING_MARK.len() + 2 {
        OPENING_MARK
    } else if width_limit >= 32 && height >= OPENING_MARK_COMPACT.len() {
        OPENING_MARK_COMPACT
    } else {
        &[]
    };
    let art_width = art.iter().map(|row| width(row)).max().unwrap_or(0);
    let top = start + height.saturating_sub(art.len().max(3)) / 3;
    draw_mark(frame, top, art, glyphs)?;
    let x = if art.is_empty() { 0 } else { art_width + 3 };
    let y = top + art.len().saturating_sub(3) / 2;
    frame.write(x, y, "Start a conversation", Tone::Body, true, glyphs)?;
    if y + 1 < start + height {
        if width_limit.saturating_sub(x) >= 48 {
            frame.write(
                x,
                y + 1,
                "Choose a local or cloud profile with /provider.",
                Tone::Muted,
                false,
                glyphs,
            )?;
        } else {
            frame.write(
                x,
                y + 1,
                "Local and cloud profiles",
                Tone::Muted,
                false,
                glyphs,
            )?;
            if y + 2 < start + height {
                frame.write(x, y + 2, "/provider to switch", Tone::Muted, false, glyphs)?;
            }
        }
    }
    Ok(())
}

fn draw_mark(frame: &mut Frame, top: usize, artwork: &[&str], glyphs: &Glyphs) -> io::Result<()> {
    for (offset, line) in artwork.iter().enumerate() {
        for (x, cell) in line.char_indices().filter(|(_, cell)| *cell != ' ') {
            let tone = if cell == '#' {
                Tone::Accent
            } else {
                Tone::Body
            };
            frame.write(
                x,
                top + offset,
                cell.encode_utf8(&mut [0; 4]),
                tone,
                true,
                glyphs,
            )?;
        }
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
    let limit = limit.max(1);
    let mut lines = vec![String::new()];
    let mut column = 0;
    let mut caret = (0, 0);
    for (index, raw) in text.grapheme_indices(true) {
        if raw == "\n" {
            if index == cursor {
                caret = (lines.len() - 1, column);
            }
            lines.push(String::new());
            column = 0;
            continue;
        }
        let grapheme = if raw == "\t" { "    " } else { raw };
        let cells = width(grapheme);
        if column > 0 && column + cells > limit {
            lines.push(String::new());
            column = 0;
        }
        if index == cursor {
            caret = (lines.len() - 1, column);
        }
        lines
            .last_mut()
            .expect("composer always has a line")
            .push_str(grapheme);
        column += cells;
    }
    if cursor == text.len() {
        if column >= limit {
            lines.push(String::new());
            column = 0;
        }
        caret = (lines.len() - 1, column);
    }
    (lines, caret.0, caret.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assistant_links_survive_wrapping_and_close_before_other_cells() {
        let message = super::super::transcript::Message::new(
            Role::Assistant,
            "See [chart](https://example.org/a.png).",
        );
        let mut frame = Frame::new((30, 20), false).unwrap();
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
                    &line.links,
                )
                .unwrap();
        }
        let output = String::from_utf8(frame.out).unwrap();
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
        let layout = Layout::new(8, 1, 3);
        assert!(layout.overlay < layout.input && layout.input < layout.footer);
        assert_eq!(selection_offset(7, 9, 4), 5);
        assert_eq!(selection_offset(0, 9, 4), 0);
    }

    fn test_header(model: &str, provider: &str, used: usize, limit: usize) -> Header {
        Header {
            identity: "Local".into(),
            model: model.into(),
            provider: provider.into(),
            adapter: "off".into(),
            usage: Default::default(),
            context: ContextUsage {
                used,
                limit,
                is_estimate: true,
            },
        }
    }

    fn visible_detail(detail: &HeaderDetail) -> String {
        let meter = if detail.show_meter {
            format!("{CONTEXT_CELLS} ")
        } else {
            String::new()
        };
        format!("{}{meter}{}", detail.names, detail.percent)
    }

    #[test]
    fn compact_metadata_uses_real_names_and_exactly_ten_segments() {
        for (used, percent, cells) in [
            (0, "0%", 0),
            (200, "20%", 2),
            (700, "70%", 7),
            (1000, "100%", 10),
            (2000, "100%", 10),
        ] {
            let header = test_header("qwen3", "llama.cpp", used, 1000);
            let detail = HeaderDetail::new(&header, 80, &Glyphs::UNICODE);
            assert_eq!(detail.filled, cells);
            assert_eq!(
                visible_detail(&detail),
                format!("qwen3 · llama.cpp | |||||||||| {percent}")
            );
            assert_eq!(
                context_label(&header.context),
                format!("Context ~{percent}")
            );
        }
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
            let detail =
                HeaderDetail::new(&test_header("m", "p", used, limit), 80, &Glyphs::UNICODE);
            assert_eq!(detail.percent, percent);
            assert_eq!(detail.filled, filled);
        }
    }

    #[test]
    fn metadata_elides_both_names_by_terminal_cells_at_narrow_width() {
        let header = test_header(
            "推理模型 👩‍💻 Extended model name",
            "供應商 · OpenAI-compatible",
            700,
            1000,
        );
        let cells = frame_width(40);
        let detail = HeaderDetail::new(&header, cells, &Glyphs::UNICODE);
        let visible = visible_detail(&detail);
        assert!(visible.starts_with("推理模"), "{visible}");
        assert!(visible.contains(" · 供應商"), "{visible}");
        assert!(visible.ends_with(" | |||||||||| 70%"), "{visible}");
        assert!(width(&visible) <= cells, "{visible}");

        let header = test_header("short", "openai-compatible", 1000, 1000);
        let detail = HeaderDetail::new(&header, frame_width(40), &Glyphs::ASCII);
        assert_eq!(detail.names, "short · openai-co... | ");
        assert!(visible_detail(&detail).ends_with("|||||||||| 100%"));
    }

    #[test]
    fn tiny_metadata_preserves_the_percentage_and_full_meter_when_it_fits() {
        let header = test_header("model", "provider", 7, 10);
        let meter = HeaderDetail::new(&header, 17, &Glyphs::UNICODE);
        assert_eq!(visible_detail(&meter), "|||||||||| 70%");
        let percentage = HeaderDetail::new(&header, 10, &Glyphs::UNICODE);
        assert_eq!(visible_detail(&percentage), "70%");
        let short = HeaderDetail::new(&test_header("m", "p", 2, 10), 25, &Glyphs::UNICODE);
        assert_eq!(visible_detail(&short), "m · p | |||||||||| 20%");
    }
}
