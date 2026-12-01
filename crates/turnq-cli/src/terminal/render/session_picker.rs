use super::{clip, composer, selection_offset, Frame, Tone};
use crate::snapshots::Entry;
use crate::terminal::{active, advance, control, Chat, Editor};
use crossterm::event::{self, Event, KeyCode};
use std::io;

const MAX_QUERY_BYTES: usize = 256;

pub(crate) fn matches_session_name(name: &str, query: &str) -> bool {
    query.is_empty()
        || name
            .as_bytes()
            .windows(query.len())
            .any(|part| part.eq_ignore_ascii_case(query.as_bytes()))
}

impl Chat {
    pub(crate) fn select_saved_session(&mut self, entries: &[Entry]) -> io::Result<Option<usize>> {
        let mut query = Editor::default();
        let mut matches: Vec<_> = (0..entries.len()).collect();
        let mut selected = 0;
        loop {
            let page = draw(self, entries, &matches, selected, &query)?;
            let previous_query = query.text().to_owned();
            let next_event = loop {
                if event::poll(std::time::Duration::from_millis(400))? {
                    break event::read()?;
                }
                // A PTY multiplexer may resize the terminal without delivering SIGWINCH.
                if let Ok((cols, rows)) = crossterm::terminal::size() {
                    if (usize::from(cols), usize::from(rows)) != self.dimensions {
                        break Event::Resize(cols, rows);
                    }
                }
            };
            match next_event {
                Event::Resize(cols, rows) => self.resize(cols, rows),
                Event::Paste(text) => {
                    // Names are at most 64 bytes; bound rendering work on clipboard text.
                    let pasted: String = text
                        .chars()
                        .take(MAX_QUERY_BYTES)
                        .filter(|c| !c.is_control())
                        .collect();
                    if query.text().len() + pasted.len() <= MAX_QUERY_BYTES {
                        query.paste(&pasted);
                    }
                }
                Event::Key(key) if active(key) => {
                    let end = matches.len().saturating_sub(1);
                    match key.code {
                        KeyCode::Esc => return Ok(None),
                        KeyCode::Char('c' | 'd') if control(key) => return Ok(None),
                        KeyCode::Enter => {
                            if let Some(&index) = matches.get(selected) {
                                return Ok(Some(index));
                            }
                            continue;
                        }
                        KeyCode::Up | KeyCode::BackTab => {
                            advance(&mut selected, matches.len(), false)
                        }
                        KeyCode::Down | KeyCode::Tab => advance(&mut selected, matches.len(), true),
                        KeyCode::PageUp => selected = selected.saturating_sub(page),
                        KeyCode::PageDown => selected = selected.saturating_add(page).min(end),
                        KeyCode::Home => selected = 0,
                        KeyCode::End => selected = end,
                        KeyCode::Char('u') if control(key) => query = Editor::default(),
                        _ => {
                            if let KeyCode::Char(ch) = key.code {
                                if !control(key)
                                    && query.text().len() + ch.len_utf8() > MAX_QUERY_BYTES
                                {
                                    continue;
                                }
                            }
                            if !query.edit(key, false) {
                                continue;
                            }
                        }
                    }
                }
                _ => continue,
            }
            if query.text() == previous_query {
                continue;
            }
            matches = entries
                .iter()
                .enumerate()
                .filter_map(|(index, entry)| {
                    matches_session_name(&entry.name, query.text()).then_some(index)
                })
                .collect();
            selected = 0;
        }
    }
}

/// Draw from the filtered indices so selecting a row always identifies its original entry.
fn draw(
    chat: &Chat,
    entries: &[Entry],
    matches: &[usize],
    selected: usize,
    query: &Editor,
) -> io::Result<usize> {
    let mut frame = Frame::new(chat.dimensions, chat.color)?;
    let glyphs = &chat.glyphs;
    let title_row = usize::from(frame.rows >= 12);
    if frame.rows >= 3 {
        frame.write(0, title_row, "Resume session", Tone::Accent, true, glyphs)?;
        let count = format!("{} / {}", matches.len(), entries.len());
        if frame.width >= 18 + count.len() {
            frame.write(
                frame.width - count.len(),
                title_row,
                &count,
                Tone::Muted,
                false,
                glyphs,
            )?;
        }
    }
    let search_row = title_row + usize::from(frame.rows >= 3) + usize::from(frame.rows >= 12);
    let prefix = if frame.width >= 15 { "Search  " } else { "/ " };
    let mut caret = None;
    if frame.rows >= 2 {
        frame.write(0, search_row, prefix, Tone::Soft, true, glyphs)?;
        let column = prefix.len().min(frame.width.saturating_sub(1));
        let search_width = frame.width.saturating_sub(column).max(1);
        let (wrapped, current_line, caret_column) =
            composer(query.text(), query.cursor(), search_width);
        let (text, tone) = if query.text().is_empty() {
            ("Type to filter by name", Tone::Muted)
        } else {
            (wrapped[current_line].as_str(), Tone::Body)
        };
        frame.write(column, search_row, text, tone, false, glyphs)?;
        caret = Some(((column + caret_column).min(frame.width - 1), search_row));
    }
    let stacked = frame.width < 37 && frame.rows >= 6;
    let date_col = frame.width.saturating_sub(20);
    let header_row = search_row + usize::from(frame.rows >= 2) + usize::from(frame.rows >= 12);
    let mut list_row = header_row;
    if frame.rows >= 8 {
        frame.write(2, header_row, "Session", Tone::Muted, true, glyphs)?;
        if !stacked {
            frame.write(
                date_col,
                header_row,
                "Saved (UTC)",
                Tone::Muted,
                true,
                glyphs,
            )?;
        }
        list_row += 1;
    }
    let footer_row = frame.rows.saturating_sub(1);
    let stride = if stacked { 2 } else { 1 };
    let rows = footer_row.saturating_sub(list_row);
    let page = (rows / stride).max(1);
    if matches.is_empty() {
        let message = if entries.is_empty() {
            "No saved sessions"
        } else {
            "No matching sessions"
        };
        frame.write(2, list_row, message, Tone::Muted, false, glyphs)?;
    }
    let first = selection_offset(selected, matches.len(), page);
    for (offset, &index) in matches.iter().skip(first).take(page).enumerate() {
        let entry = &entries[index];
        let row = list_row + offset * stride;
        let active = first + offset == selected;
        let tone = if active { Tone::Accent } else { Tone::Body };
        if active {
            frame.write(0, row, glyphs.chevron, tone, true, glyphs)?;
        }
        let name_width = if !stacked && date_col >= 5 {
            date_col - 3
        } else {
            frame.width.saturating_sub(2)
        };
        frame.write(
            2,
            row,
            &clip(&entry.name, name_width, glyphs),
            tone,
            active,
            glyphs,
        )?;
        if stacked {
            frame.write(2, row + 1, &entry.timestamp(), Tone::Soft, false, glyphs)?;
        } else if date_col >= 5 {
            frame.write(date_col, row, &entry.timestamp(), Tone::Soft, false, glyphs)?;
        }
    }
    if rows >= stride {
        let hint = if frame.width >= 62 {
            "↑/↓ choose   PgUp/PgDn scroll   Enter resume   Esc cancel"
        } else if frame.width >= 32 {
            "↑/↓ choose   Enter resume   Esc"
        } else {
            "Enter resume · Esc"
        };
        frame.write(0, footer_row, hint, Tone::Muted, false, glyphs)?;
    }
    frame.flush(caret)?;
    Ok(page)
}
