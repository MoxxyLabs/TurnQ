use super::ChatInput;
use crate::images::ImageAttachment;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::collections::{BTreeSet, VecDeque};
use std::ops::Range;
use unicode_segmentation::UnicodeSegmentation;

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_HISTORY: usize = 40;

#[derive(Default)]
pub(super) struct Editor {
    text: String,
    cursor: usize,
    history: VecDeque<String>,
    history_index: Option<usize>,
    draft: Option<ChatInput>,
    images: Vec<InlineImage>,
}

struct InlineImage {
    range: Range<usize>,
    attachment: ImageAttachment,
}

// A pasted or typed literal marker must never acquire another marker's bytes.
fn unused_marker(text: &str) -> (usize, String) {
    let mut used = BTreeSet::new();
    for suffix in text.split("[Image#").skip(1) {
        let digits = suffix.bytes().take_while(u8::is_ascii_digit).count();
        if suffix[digits..].starts_with(']') {
            if let Ok(id) = suffix[..digits].parse::<usize>() {
                used.insert(id);
            }
        }
    }
    let id = (1..).find(|id| !used.contains(id)).unwrap();
    (id, format!("[Image#{id}]"))
}

impl Editor {
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn replace(&mut self, input: ChatInput) {
        self.text = input.text;
        self.images = input
            .images
            .into_iter()
            .map(|attachment| {
                let marker = format!("[Image#{}]", attachment.id);
                let start = self
                    .text
                    .find(&marker)
                    .expect("an attached image has a marker");
                InlineImage {
                    range: start..start + marker.len(),
                    attachment,
                }
            })
            .collect();
        self.images.sort_by_key(|image| image.range.start);
        self.cursor = self.text.len();
        self.history_index = None;
    }

    pub fn take(&mut self, remember: bool) -> ChatInput {
        let text = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.history_index = None;
        self.draft = None;
        if remember && self.images.is_empty() && !text.trim().is_empty() && !text.starts_with('/') {
            self.history.retain(|entry| entry != &text);
            self.history.push_front(text.clone());
            self.history.truncate(MAX_HISTORY);
        }
        ChatInput {
            text,
            images: self
                .images
                .drain(..)
                .map(|image| image.attachment)
                .collect(),
        }
    }

    pub fn insert(&mut self, text: &str) {
        // Marker renumbering can add at most four digits per image in a 256 KiB draft.
        let available = MAX_INPUT_BYTES.saturating_sub(self.text.len() + 4 * self.images.len());
        let mut size = text.len().min(available);
        while !text.is_char_boundary(size) {
            size -= 1;
        }
        let start = self.cursor;
        self.change(start..start, &text[..size]);
        // A combining character at the original cursor can join the inserted text.
        let limit = self
            .images
            .iter()
            .find(|image| image.range.start >= self.cursor)
            .map_or(self.text.len(), |image| image.range.start);
        self.cursor = self.text[..limit]
            .grapheme_indices(true)
            .map(|(index, _)| index)
            .find(|&index| index >= self.cursor)
            .unwrap_or(limit);
    }

    pub fn paste(&mut self, text: &str) {
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        let clean: String = text
            .chars()
            .filter(|ch| !ch.is_control() || matches!(ch, '\n' | '\t'))
            .collect();
        self.insert(&clean);
    }

    pub fn attach(&mut self, mime: &'static str, bytes: Vec<u8>) -> Result<(), String> {
        if self.images.len() >= 4 {
            return Err("You can attach up to four images per message.".into());
        }
        let (id, marker) = unused_marker(&self.text);
        if self.text.len() + marker.len() + 4 * (self.images.len() + 1) > MAX_INPUT_BYTES {
            return Err("The draft is full. Remove some text before attaching an image.".into());
        }
        let start = self.cursor;
        self.change(start..start, &marker);
        let index = self
            .images
            .partition_point(|image| image.range.start < start);
        self.images.insert(
            index,
            InlineImage {
                range: start..start + marker.len(),
                attachment: ImageAttachment { id, mime, bytes },
            },
        );
        Ok(())
    }

    fn change(&mut self, edit: Range<usize>, replacement: &str) {
        self.images.retain_mut(|image| {
            if image.range.end <= edit.start {
                return true;
            }
            if image.range.start < edit.end {
                return false;
            }
            image.range.start = image.range.start - edit.len() + replacement.len();
            image.range.end = image.range.end - edit.len() + replacement.len();
            true
        });
        self.cursor = edit.start + replacement.len();
        self.text.replace_range(edit, replacement);
        self.history_index = None;

        // Renumber the real marker if the edit created a matching literal elsewhere.
        for index in 0..self.images.len() {
            let range = self.images[index].range.clone();
            let marker = &self.text[range.clone()];
            if !self.text[..range.start].contains(marker)
                && !self.text[range.end..].contains(marker)
            {
                continue;
            }
            let (id, new_marker) = unused_marker(&self.text);
            self.text.replace_range(range.clone(), &new_marker);
            self.images[index].attachment.id = id;
            self.images[index].range.end = range.start + new_marker.len();
            if self.cursor >= range.end {
                self.cursor = self.cursor - range.len() + new_marker.len();
            }
            for later in &mut self.images[index + 1..] {
                later.range.start = later.range.start - range.len() + new_marker.len();
                later.range.end = later.range.end - range.len() + new_marker.len();
            }
        }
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
                self.change(begin..self.cursor, "");
            }
            KeyCode::Delete => {
                let end = self.next();
                self.change(self.cursor..end, "");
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
        let mut start = 0;
        if let Some(image) = self
            .images
            .iter()
            .rev()
            .find(|image| image.range.end <= self.cursor)
        {
            if image.range.end == self.cursor {
                return image.range.start;
            }
            start = image.range.end;
        }
        self.text[start..self.cursor]
            .grapheme_indices(true)
            .next_back()
            .map_or(start, |(index, _)| start + index)
    }

    fn next(&self) -> usize {
        let mut end = self.text.len();
        if let Some(image) = self
            .images
            .iter()
            .find(|image| image.range.start >= self.cursor)
        {
            if image.range.start == self.cursor {
                return image.range.end;
            }
            end = image.range.start;
        }
        self.text[self.cursor..end]
            .graphemes(true)
            .next()
            .map_or(self.cursor, |next| self.cursor + next.len())
    }

    fn recall(&mut self, older: bool) {
        let index = match (self.history_index, older) {
            (None, true) if !self.history.is_empty() => {
                self.draft = Some(ChatInput {
                    text: std::mem::take(&mut self.text),
                    images: self
                        .images
                        .drain(..)
                        .map(|image| image.attachment)
                        .collect(),
                });
                Some(0)
            }
            (Some(index), true) if index + 1 < self.history.len() => Some(index + 1),
            (Some(index), false) if index > 0 => Some(index - 1),
            (Some(0), false) => None,
            _ => return,
        };
        let input = match index {
            Some(index) => self.history[index].clone().into(),
            None => self.draft.take().unwrap_or_default(),
        };
        self.replace(input);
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
    fn inline_images_move_and_delete_as_units() {
        let mut editor = Editor::default();
        editor.insert("左→");
        editor.edit(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE), true);
        editor.attach("image/png", vec![1]).unwrap();
        editor.attach("image/jpeg", vec![2]).unwrap();
        assert_eq!(editor.text(), "左[Image#1][Image#2]→");
        editor.edit(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE), true);
        editor.edit(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE), true);
        assert_eq!(editor.text(), "左[Image#2]→");
        assert_eq!(editor.images.len(), 1);
        assert_eq!(editor.images[0].attachment.bytes, [2]);
        editor.edit(KeyEvent::new(KeyCode::Delete, KeyModifiers::NONE), true);
        editor.paste("[Image#1]");
        assert!(editor.take(true).images.is_empty());
    }

    #[test]
    fn typed_marker_before_attachment_keeps_its_own_position() {
        let mut editor = Editor::default();
        editor.attach("image/png", vec![7]).unwrap();
        editor.edit(KeyEvent::new(KeyCode::Home, KeyModifiers::NONE), true);
        editor.paste("[Image#1]");
        assert_eq!(editor.text(), "[Image#1][Image#2]");
        assert_eq!(editor.cursor(), "[Image#1]".len());
        for _ in "[Image#1]".chars() {
            editor.edit(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE), true);
        }
        let input = editor.take(true);
        assert_eq!(input.text, "[Image#2]");
        assert_eq!(input.images[0].id, 2);
        assert_eq!(input.images[0].bytes, [7]);
    }

    #[test]
    fn recalled_text_does_not_inherit_the_drafts_images() {
        let mut editor = Editor::default();
        editor.insert("old");
        editor.take(true);
        editor.attach("image/png", vec![1]).unwrap();
        editor.recall(true);
        assert!(editor.images.is_empty());
        editor.recall(false);
        assert_eq!(editor.text(), "[Image#1]");
        let submitted = editor.take(true);
        assert_eq!(submitted.images[0].bytes, [1]);
        editor.recall(true);
        assert_eq!(editor.text(), "old");
        assert!(editor.images.is_empty());
    }

    #[test]
    fn recalls_history_without_losing_current_draft() {
        let mut editor = Editor::default();
        editor.insert("first");
        assert_eq!(editor.take(true).text, "first");
        editor.insert("draft");
        editor.recall(true);
        assert_eq!(editor.text(), "first");
        editor.recall(false);
        assert_eq!(editor.text(), "draft");
    }
}
