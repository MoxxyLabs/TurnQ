use super::{Chat, Glyphs, Header, Phase, Role, OPENING_MARK, OPENING_MARK_COMPACT};
use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::queue;
use crossterm::style::{
    Attribute, Color, Print, SetAttribute, SetBackgroundColor, SetForegroundColor,
};
use crossterm::terminal::{Clear, ClearType};
use std::io::{self, Write};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

mod setup_view;
pub(crate) use setup_view::SetupView;

const MAX_FRAME_WIDTH: usize = 108;
const INK: Color = rgb(23, 20, 17);
const PAPER: Color = rgb(246, 239, 226);
const SOFT: Color = rgb(190, 174, 158);
const MUTED: Color = rgb(154, 138, 121);
const TANGERINE: Color = rgb(255, 133, 71);
const RULE: Color = rgb(73, 58, 48);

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
        let margin = match cols {
            0..=19 => 0,
            20..=59 => 1,
            60..=89 => 2,
            _ => 3,
        };
        let width = cols.saturating_sub(2 * margin).clamp(1, MAX_FRAME_WIDTH);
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
        queue!(self.out, Print(text))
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
    let palette = chat.current_overlay();
    let preliminary = Layout::new(rows, visible_draft, 0);
    let overlay_room = preliminary.input.saturating_sub(preliminary.separator + 2);
    let note_limit = overlay_room.saturating_sub(2).min(4);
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
            .min(overlay_room.saturating_sub(1 + note_count))
    };
    let choices_shown = palette
        .as_ref()
        .map_or(0, |palette| palette.choices.len().max(1).min(max_choices));
    let overlay_height = choices_shown + note_count + usize::from(choices_shown > 0);
    let layout = Layout::new(rows, visible_draft, overlay_height);

    let title = "TurnQ";
    let header_row = usize::from(rows >= 12);
    frame.write(0, header_row, title, Tone::Accent, true, glyphs)?;
    let phase = match chat.phase {
        Phase::Ready => "",
        Phase::Working => "Working",
        Phase::Thinking => "Generating",
        Phase::Streaming => "Responding",
        Phase::Cancelling => "Cancelling",
    };
    let status = if phase.is_empty() {
        chat.header.identity.clone()
    } else {
        format!("{} · {phase}{}", chat.header.identity, glyphs.ellipsis)
    };
    let room = frame.width.saturating_sub(width(title) + 2);
    let state = if width(&status) <= room || phase.is_empty() {
        clip(&status, room, glyphs)
    } else {
        clip(phase, room, glyphs)
    };
    let state_width = width(&state);
    if state_width + width(title) + 2 <= frame.width {
        frame.write(
            frame.width - state_width,
            header_row,
            &state,
            Tone::Soft,
            false,
            glyphs,
        )?;
    }
    if rows >= 12 {
        let detail = header_detail(&chat.header, frame.width, glyphs);
        frame.write(0, 2, &detail, Tone::Muted, false, glyphs)?;
    }
    let rule = glyphs.line.repeat(frame.width);
    if layout.separator < layout.input.saturating_sub(1) {
        frame.write(0, layout.separator, &rule, Tone::Rule, false, glyphs)?;
    }

    let body_end = layout.overlay.min(layout.input.saturating_sub(1));
    let body_height = body_end.saturating_sub(layout.body);
    if body_height > 0 {
        if chat.messages.is_empty() {
            welcome(&mut frame, layout.body, body_height, glyphs)?;
        } else {
            let content = chat.transcript(frame.width);
            let end = content
                .len()
                .saturating_sub(chat.scroll.min(content.len().saturating_sub(body_height)));
            let start = end.saturating_sub(body_height);
            for (index, (role, text, label)) in content[start..end].iter().enumerate() {
                let tone = match (*role, *label) {
                    (Role::Assistant, true) => Tone::Accent,
                    (Role::User, true) => Tone::Soft,
                    (Role::Notice, _) => Tone::Muted,
                    _ => Tone::Body,
                };
                frame.write(0, layout.body + index, text, tone, *label, glyphs)?;
            }
        }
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
                .skip(offset)
                .take(choices_shown)
                .enumerate()
            {
                let y = option_row + index;
                let active = index + offset == palette.selected;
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

    if layout.input > 0 {
        frame.write(0, layout.input - 1, &rule, Tone::Rule, false, glyphs)?;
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
    let hint = if chat.overlay.is_some() {
        if frame.width >= 43 {
            "↑/↓ choose   Enter select   Esc close"
        } else {
            "Enter choose · Esc close"
        }
    } else if chat.phase != Phase::Ready {
        "Ctrl+C cancel   PgUp/PgDn scroll"
    } else if choices_shown > 0 {
        "↑/↓ choose   Enter run   Tab complete   Esc close"
    } else if chat.scroll > 0 {
        "PgUp/PgDn scroll   End latest"
    } else if frame.width >= 65 {
        "Enter send   Alt+Enter newline   / commands   PgUp/PgDn scroll"
    } else {
        "Enter send   / commands   Ctrl+P palette"
    };
    frame.write(0, layout.footer, hint, Tone::Muted, false, glyphs)?;
    let caret = if chat.overlay.is_some() {
        None
    } else {
        Some((
            composer_x + caret_col,
            layout.input + caret_row - draft_start,
        ))
    };
    frame.flush(caret)
}

fn header_detail(header: &Header, limit: usize, glyphs: &Glyphs) -> String {
    let wide = format!(
        "Model: {}   ·   Provider: {}   ·   LoRA: {}",
        header.model, header.provider, header.adapter
    );
    if width(&wide) <= limit {
        return wide;
    }
    let provider = if header.provider == "openai-compatible" {
        "OpenAI API"
    } else {
        &header.provider
    };
    let provider = clip(provider, limit / 3, glyphs);
    let adapter = clip(
        &format!("LoRA {}", header.adapter),
        (limit / 3).max(5),
        glyphs,
    );
    let model = clip(
        &header.model,
        limit.saturating_sub(width(&provider) + width(&adapter) + 6),
        glyphs,
    );
    format!("{model} · {provider} · {adapter}")
}

fn welcome(frame: &mut Frame, start: usize, height: usize, glyphs: &Glyphs) -> io::Result<()> {
    let art = if frame.width >= 64 && height >= OPENING_MARK.len() + 2 {
        OPENING_MARK
    } else if frame.width >= 32 && height >= OPENING_MARK_COMPACT.len() {
        OPENING_MARK_COMPACT
    } else {
        &[]
    };
    let art_width = art.iter().map(|row| width(row)).max().unwrap_or(0);
    let top = start + height.saturating_sub(art.len().max(3)) / 3;
    for (offset, line) in art.iter().enumerate() {
        for (x, cell) in line.char_indices() {
            if cell == ' ' {
                continue;
            }
            let tone = if matches!(cell, 'O' | '>' | '@') {
                Tone::Accent
            } else {
                Tone::Soft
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
    let x = if art.is_empty() { 0 } else { art_width + 3 };
    let y = top + art.len().saturating_sub(3) / 2;
    frame.write(x, y, "Start a conversation", Tone::Body, true, glyphs)?;
    if y + 1 < start + height {
        if frame.width.saturating_sub(x) >= 48 {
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
    let limit = limit.max(1);
    let mut all = Vec::new();
    for line in text.split('\n') {
        let line = line.replace('\t', "    ");
        if line.is_empty() {
            all.push(String::new());
            continue;
        }
        let mut rest = line.as_str();
        while !rest.is_empty() {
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
            let (line, tail) = rest.split_at(boundary);
            all.push(line.trim_end_matches(' ').to_owned());
            rest = tail;
        }
    }
    all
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
}
