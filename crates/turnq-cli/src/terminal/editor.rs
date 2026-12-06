use crate::images::{self, AttachedImage, ImageAttachment, PromptInput};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use unicode_segmentation::UnicodeSegmentation;

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_HISTORY: usize = 40;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Chip {
    id: u32,
    start: usize,
    end: usize,
}

pub(super) struct Editor {
    text: String,
    cursor: usize,
    chips: Vec<Chip>,
    images: BTreeMap<u32, ImageAttachment>,
    next_image_id: u32,
    history: VecDeque<String>,
    history_index: Option<usize>,
    draft: Option<PromptInput>,
}

impl Default for Editor {
    fn default() -> Self {
        Self {
            text: String::new(),
            cursor: 0,
            chips: Vec::new(),
            images: BTreeMap::new(),
            next_image_id: 1,
            history: VecDeque::new(),
            history_index: None,
            draft: None,
        }
    }
}

impl Editor {
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn chip_ranges(&self) -> Vec<Range<usize>> {
        self.chips.iter().map(|chip| chip.start..chip.end).collect()
    }

    #[cfg(test)]
    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    #[cfg(test)]
    pub fn has_image(&self, id: u32) -> bool {
        self.images.contains_key(&id)
    }

    pub fn replace(&mut self, text: String) {
        self.text = text;
        self.cursor = self.text.len();
        self.chips.clear();
        self.images.clear();
        self.next_image_id = 1;
        self.history_index = None;
    }

    pub fn replace_prompt(&mut self, prompt: PromptInput) {
        self.text = prompt.text;
        self.cursor = self.text.len();
        self.chips.clear();
        self.images.clear();
        let mut max_id = 0_u32;
        for attached in prompt.images {
            if attached.range.start < attached.range.end
                && attached.range.end <= self.text.len()
                && self.text.is_char_boundary(attached.range.start)
                && self.text.is_char_boundary(attached.range.end)
            {
                max_id = max_id.max(attached.id);
                self.chips.push(Chip {
                    id: attached.id,
                    start: attached.range.start,
                    end: attached.range.end,
                });
                self.images.insert(attached.id, attached.data);
            }
        }
        self.chips.sort_by_key(|chip| chip.start);
        self.next_image_id = max_id.saturating_add(1).max(1);
        self.history_index = None;
    }

    pub fn take_prompt(&mut self, remember: bool) -> PromptInput {
        let text = std::mem::take(&mut self.text);
        let chips = std::mem::take(&mut self.chips);
        let mut image_map = std::mem::take(&mut self.images);
        self.cursor = 0;
        self.next_image_id = 1;
        self.history_index = None;
        self.draft = None;
        if remember && !text.trim().is_empty() && !text.starts_with('/') {
            self.history.retain(|entry| entry != &text);
            self.history.push_front(text.clone());
            self.history.truncate(MAX_HISTORY);
        }
        let mut attached = Vec::with_capacity(chips.len());
        for chip in chips {
            if let Some(data) = image_map.remove(&chip.id) {
                attached.push(AttachedImage {
                    id: chip.id,
                    range: chip.start..chip.end,
                    data,
                });
            }
        }
        PromptInput {
            text,
            images: attached,
        }
    }

    pub fn take(&mut self, remember: bool) -> String {
        self.take_prompt(remember).text
    }

    /// Insert a single image attachment as an atomic `[Image#N]` chip at the cursor.
    pub fn insert_image(&mut self, image: ImageAttachment) -> Option<u32> {
        self.snap_cursor_out();
        let id = self.next_image_id;
        let label = images::chip_label(id);
        if self.text.len().saturating_add(label.len()) > MAX_INPUT_BYTES {
            return None;
        }
        let start = self.cursor;
        self.change(start..start, &label);
        let end = start + label.len();
        self.chips.push(Chip { id, start, end });
        self.chips.sort_by_key(|chip| chip.start);
        self.images.insert(id, image);
        self.next_image_id = id.saturating_add(1);
        Some(id)
    }

    /// Insert one or more images at the cursor, separating consecutive pasted chips with a space.
    pub fn insert_images(&mut self, list: Vec<ImageAttachment>) -> Vec<u32> {
        let mut ids = Vec::with_capacity(list.len());
        for (idx, image) in list.into_iter().enumerate() {
            if idx > 0 {
                self.insert(" ");
            }
            if let Some(id) = self.insert_image(image) {
                ids.push(id);
            }
        }
        ids
    }

    pub fn insert(&mut self, text: &str) {
        self.snap_cursor_out();
        let available = MAX_INPUT_BYTES.saturating_sub(self.text.len());
        let mut size = text.len().min(available);
        while !text.is_char_boundary(size) {
            size -= 1;
        }
        let start = self.cursor;
        self.change(start..start, &text[..size]);
        // A combining character at the original cursor can join the inserted text.
        self.cursor = self
            .text
            .grapheme_indices(true)
            .map(|(index, _)| index)
            .find(|&index| index >= self.cursor)
            .unwrap_or(self.text.len());
        self.snap_cursor_out();
    }

    pub fn paste(&mut self, text: &str) {
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        let clean: String = text
            .chars()
            .filter(|ch| !ch.is_control() || matches!(ch, '\n' | '\t'))
            .collect();
        self.insert(&clean);
    }

    fn change(&mut self, mut edit: Range<usize>, replacement: &str) {
        // Any edit that intersects a chip deletes the whole chip and immediately
        // drops its image bytes from memory.
        let mut removed_ids = Vec::new();
        for chip in &self.chips {
            if chip.end > edit.start && chip.start < edit.end {
                edit.start = edit.start.min(chip.start);
                edit.end = edit.end.max(chip.end);
                removed_ids.push(chip.id);
            }
        }
        if !removed_ids.is_empty() {
            for id in &removed_ids {
                self.images.remove(id);
            }
            self.chips.retain(|chip| !removed_ids.contains(&chip.id));
        }

        let removed_len = edit.end - edit.start;
        let added_len = replacement.len();
        for chip in &mut self.chips {
            if chip.start >= edit.end {
                chip.start = chip.start - removed_len + added_len;
                chip.end = chip.end - removed_len + added_len;
            }
        }

        self.cursor = edit.start + added_len;
        self.text.replace_range(edit, replacement);
        self.history_index = None;

        if self.chips.is_empty() {
            self.images.clear();
            self.next_image_id = 1;
        }
    }

    pub fn edit(&mut self, key: KeyEvent, allow_history: bool) -> bool {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let super_key = key.modifiers.contains(KeyModifiers::SUPER);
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
            KeyCode::Backspace if alt || control => {
                let begin = self.word_start();
                self.change(begin..self.cursor, "");
            }
            // iTerm2's Natural Text Editing preset sends Ctrl+W for Option+Backspace.
            KeyCode::Char('w') if control => {
                let begin = self.word_start();
                self.change(begin..self.cursor, "");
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
            KeyCode::Char(ch) if !control && !alt && !super_key && !ch.is_control() => {
                self.insert(ch.encode_utf8(&mut [0; 4]))
            }
            _ => return false,
        }
        true
    }

    fn snap_cursor_out(&mut self) {
        if let Some(chip) = self
            .chips
            .iter()
            .find(|chip| self.cursor > chip.start && self.cursor < chip.end)
        {
            self.cursor = chip.end;
        }
    }

    fn chip_ending_at(&self, pos: usize) -> Option<&Chip> {
        self.chips
            .iter()
            .find(|chip| chip.end == pos || (pos > chip.start && pos < chip.end))
    }

    fn chip_starting_at(&self, pos: usize) -> Option<&Chip> {
        self.chips
            .iter()
            .find(|chip| chip.start == pos || (pos > chip.start && pos < chip.end))
    }

    fn previous(&self) -> usize {
        if let Some(chip) = self.chip_ending_at(self.cursor) {
            return chip.start;
        }
        self.text[..self.cursor]
            .grapheme_indices(true)
            .next_back()
            .map_or(0, |(index, _)| index)
    }

    fn next(&self) -> usize {
        if let Some(chip) = self.chip_starting_at(self.cursor) {
            return chip.end;
        }
        self.text[self.cursor..]
            .graphemes(true)
            .next()
            .map_or(self.cursor, |next| self.cursor + next.len())
    }

    fn word_start(&self) -> usize {
        let word =
            |grapheme: &str| grapheme.starts_with(|ch: char| ch.is_alphanumeric() || ch == '_');
        let mut pos = self.cursor;
        // Skip trailing whitespace before checking whether a chip sits immediately to the left.
        for (index, grapheme) in self.text[..pos].grapheme_indices(true).rev() {
            if grapheme.trim().is_empty() {
                pos = index;
            } else {
                break;
            }
        }
        if let Some(chip) = self.chip_ending_at(pos) {
            return chip.start;
        }
        let mut start = pos;
        let mut kind = None;
        for (index, grapheme) in self.text[..pos].grapheme_indices(true).rev() {
            if let Some(chip) = self
                .chips
                .iter()
                .find(|chip| index >= chip.start && index < chip.end)
            {
                if kind.is_none() {
                    return chip.start;
                }
                break;
            }
            let blank = grapheme.trim().is_empty();
            match kind {
                None if blank => {}
                None => kind = Some(word(grapheme)),
                Some(kind) if blank || word(grapheme) != kind => break,
                Some(_) => {}
            }
            start = index;
        }
        start
    }

    fn recall(&mut self, older: bool) {
        let index = match (self.history_index, older) {
            (None, true) if !self.history.is_empty() => {
                let current = self.snapshot_prompt();
                self.draft = Some(current);
                Some(0)
            }
            (Some(index), true) if index + 1 < self.history.len() => Some(index + 1),
            (Some(index), false) if index > 0 => Some(index - 1),
            (Some(0), false) => None,
            _ => return,
        };
        match index {
            Some(index) => {
                let entry = self.history[index].clone();
                self.replace(entry);
            }
            None => {
                let draft = self.draft.take().unwrap_or_default();
                self.replace_prompt(draft);
            }
        }
        self.history_index = index;
    }

    fn snapshot_prompt(&self) -> PromptInput {
        let images = self
            .chips
            .iter()
            .filter_map(|chip| {
                self.images.get(&chip.id).map(|data| AttachedImage {
                    id: chip.id,
                    range: chip.start..chip.end,
                    data: data.clone(),
                })
            })
            .collect();
        PromptInput {
            text: self.text.clone(),
            images,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_png(tag: u8) -> ImageAttachment {
        ImageAttachment::new("image/png", vec![0x89, b'P', b'N', b'G', tag]).unwrap()
    }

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
    fn option_backspace_deletes_the_previous_word() {
        let alt_backspace = KeyEvent::new(KeyCode::Backspace, KeyModifiers::ALT);
        let mut editor = Editor::default();
        editor.insert("git commit --amend café  ");
        editor.edit(alt_backspace, true);
        assert_eq!(editor.text(), "git commit --amend ");
        editor.edit(alt_backspace, true);
        assert_eq!(editor.text(), "git commit --");
        editor.edit(
            KeyEvent::new(KeyCode::Char('w'), KeyModifiers::CONTROL),
            true,
        );
        assert_eq!(editor.text(), "git commit ");

        editor.replace("one e\u{301}te tail".to_owned());
        editor.cursor = "one e\u{301}te".len();
        editor.edit(alt_backspace, true);
        assert_eq!(editor.text(), "one  tail");
        assert_eq!(editor.cursor(), "one ".len());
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

    #[test]
    fn image_chips_insert_at_cursor_move_atomically_and_evict_memory_on_delete() {
        let mut editor = Editor::default();
        editor.insert("Sprawdz mi co jest na  i ");
        // Place cursor right after "na " (before " i ")
        editor.cursor = "Sprawdz mi co jest na ".len();
        let id1 = editor.insert_image(fake_png(1)).unwrap();
        assert_eq!(id1, 1);
        assert_eq!(editor.text(), "Sprawdz mi co jest na [Image#1] i ");

        // Move to the end and paste second image
        editor.edit(KeyEvent::new(KeyCode::End, KeyModifiers::CONTROL), true);
        let id2 = editor.insert_image(fake_png(2)).unwrap();
        assert_eq!(id2, 2);
        assert_eq!(editor.text(), "Sprawdz mi co jest na [Image#1] i [Image#2]");
        assert_eq!(editor.image_count(), 2);
        assert!(editor.has_image(1));
        assert!(editor.has_image(2));

        // Left arrow jumps across [Image#2] in one press
        editor.edit(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE), true);
        assert_eq!(editor.cursor(), "Sprawdz mi co jest na [Image#1] i ".len());

        // Delete removes [Image#2] atomically and frees image #2 from memory
        editor.edit(KeyEvent::new(KeyCode::Delete, KeyModifiers::NONE), true);
        assert_eq!(editor.text(), "Sprawdz mi co jest na [Image#1] i ");
        assert_eq!(editor.image_count(), 1);
        assert!(editor.has_image(1));
        assert!(!editor.has_image(2));

        // Move left over " i " so cursor sits right after [Image#1], then Backspace
        for _ in 0..3 {
            editor.edit(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE), true);
        }
        assert_eq!(editor.cursor(), "Sprawdz mi co jest na [Image#1]".len());
        editor.edit(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE), true);
        assert_eq!(editor.text(), "Sprawdz mi co jest na  i ");
        assert_eq!(editor.image_count(), 0);
        assert!(!editor.has_image(1));

        // With all images deleted, next paste resets numbering back to [Image#1]
        let id_reset = editor.insert_image(fake_png(3)).unwrap();
        assert_eq!(id_reset, 1);
        assert_eq!(editor.text(), "Sprawdz mi co jest na [Image#1] i ");
    }

    #[test]
    fn option_backspace_removes_chip_and_frees_image() {
        let alt_backspace = KeyEvent::new(KeyCode::Backspace, KeyModifiers::ALT);
        let mut editor = Editor::default();
        editor.insert("Check ");
        editor.insert_image(fake_png(9)).unwrap();
        editor.insert(" ");
        assert_eq!(editor.text(), "Check [Image#1] ");
        assert_eq!(editor.image_count(), 1);

        editor.edit(alt_backspace, true);
        assert_eq!(editor.text(), "Check ");
        assert_eq!(editor.image_count(), 0);
    }

    #[test]
    fn super_modified_keys_do_not_type_characters() {
        let mut editor = Editor::default();
        assert!(!editor.edit(KeyEvent::new(KeyCode::Char('v'), KeyModifiers::SUPER), true));
        assert_eq!(editor.text(), "");
    }
}
