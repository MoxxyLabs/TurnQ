//! Human input lives on the terminal thread and bypasses the transcript and event stream.
use super::{active, control, render};
use crate::interaction::{Prompt, Reply};
use crate::vault::Secret;
use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyModifiers,
};
use crossterm::terminal::{self, Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::{execute, queue};
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use unicode_segmentation::UnicodeSegmentation;
use zeroize::Zeroizing;

const MAX_ANSWER_BYTES: usize = 4096;

struct Dialog {
    own_terminal: bool,
}

impl Dialog {
    fn open() -> io::Result<Self> {
        let own_terminal = !terminal::is_raw_mode_enabled()?;
        if own_terminal {
            terminal::enable_raw_mode()?;
        }
        let dialog = Self { own_terminal };
        if own_terminal {
            execute!(io::stderr(), EnterAlternateScreen, EnableBracketedPaste)?;
        }
        Ok(dialog)
    }
}

impl Drop for Dialog {
    fn drop(&mut self) {
        let mut ui = io::stderr().lock();
        let _ = execute!(ui, Hide, Clear(ClearType::All), MoveTo(0, 0));
        if self.own_terminal {
            let _ = execute!(ui, DisableBracketedPaste, LeaveAlternateScreen, Show);
            let _ = terminal::disable_raw_mode();
        }
    }
}

pub(crate) fn read_prompt(prompt: &Prompt) -> io::Result<Reply> {
    read_prompt_until(prompt, &AtomicBool::new(false))
}

pub(super) fn read_prompt_until(prompt: &Prompt, cancel: &AtomicBool) -> io::Result<Reply> {
    if !io::stdin().is_terminal()
        || !io::stderr().is_terminal()
        || std::env::var_os("TERM").is_some_and(|term| term == "dumb")
    {
        return Ok(Reply::Unavailable);
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(Reply::Declined);
    }
    Ok(collect(prompt, cancel).unwrap_or(Reply::Unavailable))
}

fn collect(prompt: &Prompt, cancel: &AtomicBool) -> io::Result<Reply> {
    let _dialog = Dialog::open()?;
    let masked = matches!(prompt, Prompt::Secret { .. });
    let (limit, oversize) = if masked {
        (crate::vault::MAX_SECRET, "Secret exceeds 16 KiB.")
    } else {
        (MAX_ANSWER_BYTES, "Answer exceeds 4 KiB.")
    };
    let (heading, details) = match prompt {
        Prompt::Question { text } => (
            "Question",
            format!("{}\nYour answer will be sent to the model.", clean(text)),
        ),
        Prompt::Secret {
            name,
            reason,
            destination,
        } => (
            "Secret request",
            format!(
                "Name  {}\nDestination  {}\nReason  {}",
                clean(name),
                clean(destination),
                clean(reason)
            ),
        ),
    };
    // Preallocation avoids reallocating secret bytes during editing. Nothing in
    // this buffer is ever cloned into the chat, logger, or a terminal command.
    let mut typed = Zeroizing::new(String::with_capacity(limit));
    let mut caret = 0;
    let mut scroll: usize = 0;
    let mut notice = "";
    let mut ui = io::stderr().lock();
    loop {
        let (cols, rows) = terminal::size()?;
        let (cols, rows) = (usize::from(cols), usize::from(rows));
        if cols < 2 || rows < 4 {
            return Ok(Reply::Unavailable);
        }
        let room = cols.saturating_sub(1).max(1);
        let visible = rows.saturating_sub(4).max(1);
        let lines = render::wrap(&details, room);
        scroll = scroll.min(lines.len().saturating_sub(visible));
        queue!(ui, Hide, Clear(ClearType::All), MoveTo(0, 0))?;
        write!(
            ui,
            "{}",
            render::clip(heading, room, &super::Glyphs::current())
        )?;
        for (row, line) in lines.iter().skip(scroll).take(visible).enumerate() {
            queue!(ui, MoveTo(0, (row + 1) as u16))?;
            write!(ui, "{line}")?;
        }
        let input_row = rows.saturating_sub(2) as u16;
        let label = if masked { "Value  " } else { "Answer  " };
        let label = if room > label.len() { label } else { "" };
        let field_width = room.saturating_sub(label.len()).max(1);
        let (shown, column) = if masked {
            let mask = if typed.is_empty() { "" } else { "********" };
            let mask = &mask[..mask.len().min(field_width)];
            (mask.to_owned(), mask.len())
        } else {
            let (wrapped, current_line, column) = render::composer(&typed, caret, field_width);
            (
                wrapped.into_iter().nth(current_line).unwrap_or_default(),
                column,
            )
        };
        queue!(ui, MoveTo(0, input_row))?;
        write!(ui, "{label}{shown}")?;
        let controls = if !notice.is_empty() {
            notice
        } else if lines.len() > visible {
            "Enter submit · Esc decline · PgUp/PgDn read"
        } else {
            "Enter submit · Esc decline"
        };
        queue!(ui, MoveTo(0, rows.saturating_sub(1) as u16))?;
        write!(
            ui,
            "{}",
            render::clip(controls, room, &super::Glyphs::current())
        )?;
        queue!(
            ui,
            MoveTo((label.len() + column).min(room) as u16, input_row),
            Show
        )?;
        ui.flush()?;

        while !event::poll(Duration::from_millis(80))? {
            if cancel.load(Ordering::Relaxed) {
                return Ok(Reply::Declined);
            }
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(Reply::Declined);
        }
        notice = "";
        match event::read()? {
            Event::Paste(value) => {
                let value = Zeroizing::new(value);
                if value.chars().any(|c| c.is_control()) {
                    notice = "Paste one line without control characters.";
                } else if typed.len() + value.len() > limit {
                    notice = oversize;
                } else {
                    typed.insert_str(caret, &value);
                    caret += value.len();
                }
            }
            Event::Key(key) if active(key) => match key.code {
                KeyCode::Esc => return Ok(Reply::Declined),
                KeyCode::Char('c' | 'd') if control(key) => return Ok(Reply::Declined),
                KeyCode::Enter => {
                    if typed.is_empty() {
                        return Ok(Reply::Declined);
                    }
                    let value = std::mem::take(&mut *typed);
                    return Ok(if masked {
                        Reply::Secret(Secret::new(value))
                    } else {
                        Reply::Answer(value)
                    });
                }
                KeyCode::PageUp | KeyCode::Up => scroll = scroll.saturating_sub(visible),
                KeyCode::PageDown | KeyCode::Down => scroll = scroll.saturating_add(visible),
                KeyCode::Home => caret = 0,
                KeyCode::End => caret = typed.len(),
                KeyCode::Left | KeyCode::Backspace => {
                    let before = typed[..caret]
                        .grapheme_indices(true)
                        .next_back()
                        .map_or(0, |(i, _)| i);
                    if key.code == KeyCode::Backspace {
                        typed.replace_range(before..caret, "");
                    }
                    caret = before;
                }
                KeyCode::Right | KeyCode::Delete => {
                    let after = caret + typed[caret..].graphemes(true).next().map_or(0, str::len);
                    if key.code == KeyCode::Delete {
                        typed.replace_range(caret..after, "");
                    } else {
                        caret = after;
                    }
                }
                KeyCode::Char(ch)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
                        && !ch.is_control() =>
                {
                    if typed.len() + ch.len_utf8() <= limit {
                        typed.insert(caret, ch);
                        caret += ch.len_utf8();
                    } else {
                        notice = oversize;
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
}

fn clean(text: &str) -> String {
    text.chars()
        .filter(|&ch| {
            (!ch.is_control() || ch == '\n')
                && !matches!(ch, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
        })
        .collect()
}
