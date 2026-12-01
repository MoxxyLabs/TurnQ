use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::collections::VecDeque;
use unicode_segmentation::UnicodeSegmentation;

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_HISTORY: usize = 40;

#[derive(Default)]
pub(super) struct Editor {
    text: String,
    cursor: usize,
    history: VecDeque<String>,
    history_index: Option<usize>,
    draft: Option<String>,
}

impl Editor {
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn replace(&mut self, text: String) {
        self.text = text;
        self.cursor = self.text.len();
        self.history_index = None;
    }

    pub fn take(&mut self, remember: bool) -> String {
        let text = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.history_index = None;
        self.draft = None;
        if remember && !text.trim().is_empty() && !text.starts_with('/') {
            self.history.retain(|entry| entry != &text);
            self.history.push_front(text.clone());
            self.history.truncate(MAX_HISTORY);
        }
        text
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
        self.history_index = None;
        self.draft = None;
    }

    pub fn insert(&mut self, text: &str) {
        let available = MAX_INPUT_BYTES.saturating_sub(self.text.len());
        let mut size = text.len().min(available);
        while !text.is_char_boundary(size) {
            size -= 1;
        }
        self.text.insert_str(self.cursor, &text[..size]);
        let end = self.cursor + size;
        self.cursor = self
            .text
            .grapheme_indices(true)
            .map(|(index, _)| index)
            .find(|&index| index >= end)
            .unwrap_or(self.text.len());
        self.history_index = None;
    }

    pub fn paste(&mut self, text: &str) {
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        let clean: String = text
            .chars()
            .filter(|ch| !ch.is_control() || matches!(ch, '\n' | '\t'))
            .collect();
        self.insert(&clean);
    }

    pub fn edit(&mut self, key: KeyEvent, allow_history: bool) -> bool {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Left => self.cursor = self.previous(),
            KeyCode::Right => self.cursor = self.next(),
            KeyCode::Home | KeyCode::Char('a') if control => self.cursor = 0,
            KeyCode::End | KeyCode::Char('e') if control => self.cursor = self.text.len(),
            KeyCode::Home => {
                self.cursor = self.text[..self.cursor]
                    .rfind('\n')
                    .map_or(0, |pos| pos + 1)
            }
            KeyCode::End => {
                self.cursor = self.text[self.cursor..]
                    .find('\n')
                    .map_or(self.text.len(), |pos| self.cursor + pos)
            }
            KeyCode::Backspace => {
                let begin = self.previous();
                self.text.replace_range(begin..self.cursor, "");
                self.cursor = begin;
                self.history_index = None;
            }
            KeyCode::Delete => {
                let end = self.next();
                self.text.replace_range(self.cursor..end, "");
                self.history_index = None;
            }
            KeyCode::Up if allow_history => self.recall(true),
            KeyCode::Down if allow_history => self.recall(false),
            KeyCode::Enter if alt || key.modifiers.contains(KeyModifiers::SHIFT) => {
                self.insert("\n")
            }
            KeyCode::Char(ch) if !control && !alt && !ch.is_control() => {
                self.insert(ch.encode_utf8(&mut [0; 4]))
            }
            _ => return false,
        }
        true
    }

    fn previous(&self) -> usize {
        self.text[..self.cursor]
            .grapheme_indices(true)
            .next_back()
            .map_or(0, |(index, _)| index)
    }

    fn next(&self) -> usize {
        self.text[self.cursor..]
            .graphemes(true)
            .next()
            .map_or(self.cursor, |next| self.cursor + next.len())
    }

    fn recall(&mut self, older: bool) {
        let index = match (self.history_index, older) {
            (None, true) if !self.history.is_empty() => {
                self.draft = Some(self.text.clone());
                Some(0)
            }
            (Some(index), true) if index + 1 < self.history.len() => Some(index + 1),
            (Some(index), false) if index > 0 => Some(index - 1),
            (Some(0), false) => None,
            _ => return,
        };
        self.text = match index {
            Some(index) => self.history[index].clone(),
            None => self.draft.take().unwrap_or_default(),
        };
        self.cursor = self.text.len();
        self.history_index = index;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_entire_graphemes_and_normalizes_pastes() {
        let mut editor = Editor::default();
        editor.paste("e\u{301}👩‍💻\r\nsecond\x1b");
        assert_eq!(editor.text(), "e\u{301}👩‍💻\nsecond");
        editor.edit(KeyEvent::new(KeyCode::Home, KeyModifiers::CONTROL), true);
        editor.edit(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE), true);
        assert_eq!(editor.cursor(), "e\u{301}".len());
        editor.edit(KeyEvent::new(KeyCode::Delete, KeyModifiers::NONE), true);
        assert_eq!(editor.text(), "e\u{301}\nsecond");
    }

    #[test]
    fn recalls_history_without_losing_current_draft() {
        let mut editor = Editor::default();
        editor.insert("first");
        assert_eq!(editor.take(true), "first");
        editor.insert("draft");
        editor.recall(true);
        assert_eq!(editor.text(), "first");
        editor.recall(false);
        assert_eq!(editor.text(), "draft");
    }
}
