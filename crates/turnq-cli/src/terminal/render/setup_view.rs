use super::{clip, composer, selection_offset, wrap, Frame, Tone};
use crate::terminal::{
    active, color_enabled, control, terminal_size, Editor, Glyphs, RawTerminal,
    OPENING_MARK_COMPACT,
};
use crossterm::event::{self, Event, KeyCode};
use std::io;

pub(crate) struct SetupView {
    _raw: RawTerminal,
    action: &'static str,
}

impl SetupView {
    pub(crate) fn open(action: &'static str) -> io::Result<Self> {
        Ok(Self {
            _raw: RawTerminal::open(true)?,
            action,
        })
    }

    pub(crate) fn select(
        &self,
        title: &str,
        hint: &str,
        details: &[String],
        choices: &[&str],
    ) -> io::Result<Option<usize>> {
        if choices.is_empty() {
            return Ok(None);
        }
        let mut selected = 0;
        loop {
            let (mut frame, glyphs, body, footer) = self.page(title, hint)?;
            let menu_height = choices.len().min(footer.saturating_sub(body).max(1));
            let detail_budget = footer.saturating_sub(body + menu_height);
            let mut row = body;
            let columns = frame.width;
            for (index, detail) in details.iter().enumerate() {
                let reserved = details.len() - index - 1;
                let available = (body + detail_budget).saturating_sub(row);
                let lines = available.saturating_sub(reserved).max(1).min(available);
                for line in wrap(detail, columns).into_iter().take(lines) {
                    frame.write(0, row, &line, Tone::Soft, false, &glyphs)?;
                    row += 1;
                }
            }
            if !details.is_empty() && row < body + detail_budget {
                row += 1;
            }
            let first = selection_offset(selected, choices.len(), menu_height);
            for (index, choice) in choices.iter().enumerate().skip(first).take(menu_height) {
                let focused = index == selected;
                let lead = if focused { glyphs.chevron } else { " " };
                let tone = if focused { Tone::Accent } else { Tone::Body };
                frame.write(
                    0,
                    row + index - first,
                    &format!("{lead}  {choice}"),
                    tone,
                    focused,
                    &glyphs,
                )?;
            }
            let controls = if frame.width >= 58 {
                "Up/Down choose   Enter continue   Esc back   Ctrl+C cancel"
            } else {
                "Up/Down   Enter   Esc   Ctrl+C"
            };
            frame.write(0, footer, controls, Tone::Muted, false, &glyphs)?;
            frame.flush(None)?;

            if let Event::Key(key) = event::read()? {
                if !active(key) {
                    continue;
                }
                match key.code {
                    KeyCode::Up => selected = selected.saturating_sub(1),
                    KeyCode::Down => selected = (selected + 1).min(choices.len() - 1),
                    KeyCode::Home => selected = 0,
                    KeyCode::End => selected = choices.len() - 1,
                    KeyCode::Enter => return Ok(Some(selected)),
                    KeyCode::Esc => return Ok(None),
                    KeyCode::Char('c') if control(key) => {
                        return Err(io::ErrorKind::Interrupted.into())
                    }
                    _ => {}
                }
            }
        }
    }

    pub(crate) fn read_line(
        &self,
        title: &str,
        hint: &str,
        default: &str,
        error: Option<&str>,
    ) -> io::Result<Option<String>> {
        let mut editor = Editor::default();
        loop {
            let (mut frame, glyphs, body, footer) = self.page(title, hint)?;
            let body = body.min(footer.saturating_sub(1));
            let hint = error
                .map(str::to_owned)
                .or_else(|| (!default.is_empty()).then(|| format!("Default: {default}")));
            if let Some(hint) = hint.filter(|_| body + 1 < footer) {
                let tone = if error.is_some() {
                    Tone::Accent
                } else {
                    Tone::Muted
                };
                frame.write(0, body, &hint, tone, false, &glyphs)?;
            }
            let input_y = (body + 1).min(footer.saturating_sub(1));
            let width = frame.width.saturating_sub(3).max(1);
            let (lines, row, column) = composer(editor.text(), editor.cursor(), width);
            frame.write(0, input_y, glyphs.chevron, Tone::Accent, true, &glyphs)?;
            frame.write(2, input_y, &lines[row], Tone::Body, false, &glyphs)?;
            let controls = if frame.width >= 42 {
                "Enter continue   Esc back   Ctrl+C cancel"
            } else {
                "Enter continue   Esc   Ctrl+C"
            };
            frame.write(0, footer, controls, Tone::Muted, false, &glyphs)?;
            frame.flush(Some((2 + column, input_y)))?;

            match event::read()? {
                Event::Paste(text) => editor.paste(&text.replace(['\n', '\r'], " ")),
                Event::Key(key) if active(key) => match key.code {
                    KeyCode::Enter => return Ok(Some(editor.take(false))),
                    KeyCode::Esc => return Ok(None),
                    KeyCode::Char('c') if control(key) => {
                        return Err(io::ErrorKind::Interrupted.into())
                    }
                    _ => {
                        editor.edit(key, false);
                    }
                },
                _ => {}
            }
        }
    }

    fn page(&self, title: &str, hint: &str) -> io::Result<(Frame, Glyphs, usize, usize)> {
        let mut frame = Frame::new(terminal_size(), color_enabled())?;
        let glyphs = Glyphs::current();
        let footer = frame.rows.saturating_sub(1);
        let heading = if frame.rows >= 16 {
            for (row, line) in OPENING_MARK_COMPACT.iter().enumerate() {
                frame.write(0, row, line, Tone::Accent, true, &glyphs)?;
            }
            frame.write(14, 1, "TurnQ", Tone::Body, true, &glyphs)?;
            frame.write(14, 2, self.action, Tone::Soft, false, &glyphs)?;
            6
        } else {
            frame.write(
                0,
                0,
                &format!("TurnQ  /  {}", self.action),
                Tone::Accent,
                true,
                &glyphs,
            )?;
            2
        };
        frame.write(0, heading, title, Tone::Body, true, &glyphs)?;
        let hint_rows = if frame.rows >= 14 { 2 } else { 1 };
        let width = frame.width;
        let hints = wrap(hint, width);
        for (index, line) in hints.iter().take(hint_rows).enumerate() {
            frame.write(
                0,
                heading + index + 1,
                &clip(line, width, &glyphs),
                Tone::Muted,
                false,
                &glyphs,
            )?;
        }
        let body = heading + hints.len().min(hint_rows) + 2;
        Ok((frame, glyphs, body, footer))
    }
}
