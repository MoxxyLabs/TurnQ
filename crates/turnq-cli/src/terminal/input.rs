//! Console events as the rest of the UI expects them.
//!
//! The Windows console differs from a Unix terminal in three ways that matter
//! here. Pasted text arrives as key presses, so a pasted line break would send
//! the message or pick a menu entry. AltGr, which types `ą`, `@` or `{` on many
//! layouts, reports as Ctrl+Alt. Caps Lock upper-cases the letter of a Ctrl
//! shortcut. `read` turns a run of text keys into one paste and reports the
//! other two as the keys they stand for.

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use std::collections::VecDeque;
use std::io;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

/// Text keys that arrive this close together were pasted, not typed.
const PASTE_GAP: Duration = Duration::from_millis(10);
/// After a line break the wait is longer: taking the rest of a paste for typing
/// would send what came before it.
const PASTE_GAP_AFTER_ENTER: Duration = Duration::from_millis(40);
/// Fewer keys than this in a run are fast typing.
const PASTE_MIN_KEYS: usize = 3;

static PENDING: Mutex<VecDeque<Event>> = Mutex::new(VecDeque::new());

fn pending() -> MutexGuard<'static, VecDeque<Event>> {
    PENDING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn poll(timeout: Duration) -> io::Result<bool> {
    if !pending().is_empty() {
        return Ok(true);
    }
    event::poll(timeout)
}

pub(crate) fn read() -> io::Result<Event> {
    loop {
        if let Some(event) = pending().pop_front() {
            return Ok(event);
        }
        let first = event::read()?;
        if !cfg!(windows) {
            return Ok(first);
        }
        let events = console_events(first, |after_enter| {
            let gap = if after_enter {
                PASTE_GAP_AFTER_ENTER
            } else {
                PASTE_GAP
            };
            if event::poll(gap)? {
                event::read().map(Some)
            } else {
                Ok(None)
            }
        })?;
        pending().extend(events);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Typed {
    Char(char),
    Enter,
    /// A pasted `\n`, which the console reports as Ctrl+Enter.
    LineFeed,
}

/// The events `first` stands for, together with any text keys that follow it
/// without a pause. `next(after_enter)` returns the next event when one arrives
/// in time.
fn console_events(
    first: Event,
    mut next: impl FnMut(bool) -> io::Result<Option<Event>>,
) -> io::Result<Vec<Event>> {
    let Some(first) = adapt(first) else {
        return Ok(Vec::new());
    };
    let Some(piece) = typed(&first) else {
        return Ok(vec![first]);
    };
    let mut pieces = vec![piece];
    let mut keys = vec![first];
    let mut after = None;
    while let Some(event) = next(is_break(&pieces))? {
        let Some(event) = adapt(event) else {
            continue;
        };
        if matches!(&event, Event::Key(key) if key.kind == KeyEventKind::Release) {
            continue;
        }
        match typed(&event) {
            Some(piece) => {
                pieces.push(piece);
                keys.push(event);
            }
            None => {
                after = Some(event);
                break;
            }
        }
    }
    let mut events = if pieces.len() >= PASTE_MIN_KEYS {
        vec![Event::Paste(pasted_text(&pieces))]
    } else {
        keys
    };
    events.extend(after);
    Ok(events)
}

fn is_break(pieces: &[Typed]) -> bool {
    matches!(pieces.last(), Some(Typed::Enter | Typed::LineFeed))
}

fn pasted_text(pieces: &[Typed]) -> String {
    let mut text = String::with_capacity(pieces.len());
    let mut previous = None;
    for &piece in pieces {
        match piece {
            Typed::Char(ch) => text.push(ch),
            Typed::Enter => text.push('\n'),
            // The second half of a CRLF.
            Typed::LineFeed if previous == Some(Typed::Enter) => {}
            Typed::LineFeed => text.push('\n'),
        }
        previous = Some(piece);
    }
    text
}

/// The key the user meant. `None` for AltGr on a key that types nothing with it,
/// which would otherwise run the Ctrl shortcut of that letter.
fn adapt(event: Event) -> Option<Event> {
    let Event::Key(mut key) = event else {
        return Some(event);
    };
    if let KeyCode::Char(ch) = key.code {
        let alt_gr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        if key.modifiers.contains(alt_gr) {
            if ch.is_ascii_alphanumeric() {
                return None;
            }
            key.modifiers.remove(alt_gr);
        } else if key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::SHIFT)
            && ch.is_uppercase()
        {
            let mut lower = ch.to_lowercase();
            if let (Some(lower), None) = (lower.next(), lower.next()) {
                key.code = KeyCode::Char(lower);
            }
        }
    }
    Some(Event::Key(key))
}

fn typed(event: &Event) -> Option<Typed> {
    let Event::Key(KeyEvent {
        code,
        modifiers,
        kind,
        ..
    }) = event
    else {
        return None;
    };
    if *kind == KeyEventKind::Release {
        return None;
    }
    let plain = modifiers.is_empty();
    match code {
        KeyCode::Char(ch) if (*modifiers - KeyModifiers::SHIFT).is_empty() => {
            Some(Typed::Char(*ch))
        }
        KeyCode::Tab if plain => Some(Typed::Char('\t')),
        KeyCode::Enter if plain => Some(Typed::Enter),
        KeyCode::Enter if *modifiers == KeyModifiers::CONTROL => Some(Typed::LineFeed),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press(code: KeyCode, modifiers: KeyModifiers) -> Event {
        Event::Key(KeyEvent::new(code, modifiers))
    }

    fn release(code: KeyCode) -> Event {
        Event::Key(KeyEvent::new_with_kind(
            code,
            KeyModifiers::NONE,
            KeyEventKind::Release,
        ))
    }

    fn ch(ch: char) -> Event {
        press(KeyCode::Char(ch), KeyModifiers::NONE)
    }

    /// Keys as the console sends pasted text: a press and a release for each.
    fn pasted(text: &str) -> Vec<Event> {
        let mut events = Vec::new();
        for ch in text.chars() {
            let (code, modifiers) = match ch {
                '\r' => (KeyCode::Enter, KeyModifiers::NONE),
                '\n' => (KeyCode::Enter, KeyModifiers::CONTROL),
                ch => (KeyCode::Char(ch), KeyModifiers::NONE),
            };
            events.push(press(code, modifiers));
            events.push(release(code));
        }
        events
    }

    fn read_all(mut events: Vec<Event>) -> Vec<Event> {
        let mut rest = events.split_off(1).into_iter();
        console_events(events.remove(0), |_| Ok(rest.next())).unwrap()
    }

    #[test]
    fn a_run_of_text_keys_is_one_paste_that_keeps_its_line_breaks() {
        assert_eq!(
            read_all(pasted("first line\r\nsecond \u{105}\u{2192}\rthird\n")),
            vec![Event::Paste(
                "first line\nsecond \u{105}\u{2192}\nthird\n".into()
            )]
        );
        // A line break at the end stays text, so a paste never sends or selects.
        assert_eq!(
            read_all(pasted("npm test\r")),
            vec![Event::Paste("npm test\n".into())]
        );
    }

    #[test]
    fn typing_stays_keys_and_other_keys_end_a_paste() {
        assert_eq!(read_all(vec![ch('y')]), vec![ch('y')]);
        let enter = press(KeyCode::Enter, KeyModifiers::NONE);
        assert_eq!(
            read_all(vec![ch('y'), release(KeyCode::Char('y')), enter.clone()]),
            vec![ch('y'), enter]
        );
        let up = press(KeyCode::Up, KeyModifiers::NONE);
        assert_eq!(read_all(vec![up.clone(), ch('a')]), vec![up.clone()]);
        let mut events = pasted("abc");
        events.push(up.clone());
        assert_eq!(read_all(events), vec![Event::Paste("abc".into()), up]);
    }

    #[test]
    fn alt_gr_types_its_character_and_caps_lock_keeps_ctrl_shortcuts() {
        let alt_gr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        assert_eq!(
            adapt(press(KeyCode::Char('\u{105}'), alt_gr)),
            Some(ch('\u{105}'))
        );
        assert_eq!(adapt(press(KeyCode::Char('@'), alt_gr)), Some(ch('@')));
        assert_eq!(
            adapt(press(
                KeyCode::Char('\u{104}'),
                alt_gr | KeyModifiers::SHIFT
            )),
            Some(press(KeyCode::Char('\u{104}'), KeyModifiers::SHIFT))
        );
        // AltGr+D types nothing on a Polish layout and must not act as Ctrl+D.
        assert_eq!(adapt(press(KeyCode::Char('d'), alt_gr)), None);
        assert_eq!(
            adapt(press(KeyCode::Char('C'), KeyModifiers::CONTROL)),
            Some(press(KeyCode::Char('c'), KeyModifiers::CONTROL))
        );
        let shifted = press(
            KeyCode::Char('C'),
            KeyModifiers::CONTROL | KeyModifiers::SHIFT,
        );
        assert_eq!(adapt(shifted.clone()), Some(shifted));
        assert_eq!(read_all(vec![press(KeyCode::Char('d'), alt_gr)]), vec![]);
    }
}
