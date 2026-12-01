use super::render;
use crate::events::terminal_text;
use crate::extensions::Presentation;
use crossterm::event::KeyCode;

pub(super) const RAIL_MIN_WIDTH: usize = 88;

pub(super) struct Panel {
    pub content: Presentation,
    pub scroll: usize,
}

impl Panel {
    pub fn new(content: Presentation) -> Self {
        Self { content, scroll: 0 }
    }

    pub fn title(&self) -> &str {
        self.content.title.as_deref().unwrap_or("Plugin context")
    }

    pub fn lines(&self, width: usize) -> Vec<(String, bool)> {
        let mut lines = Vec::new();
        if let Some(text) = &self.content.text {
            add_text(&mut lines, text, width);
        }
        for field in &self.content.fields {
            if !lines.is_empty() {
                lines.push((String::new(), false));
            }
            add_heading(&mut lines, &field.label, width);
            add_text(&mut lines, &field.value, width);
        }
        for section in &self.content.sections {
            if !lines.is_empty() {
                lines.push((String::new(), false));
            }
            add_heading(&mut lines, &section.title, width);
            add_text(&mut lines, &section.text, width);
        }
        lines
    }

    pub fn key(&mut self, key: KeyCode, width: usize, height: usize) {
        let page = height.saturating_sub(3).max(1);
        let end = self.lines(width).len().saturating_sub(height);
        self.scroll = match key {
            KeyCode::Up => self.scroll.min(end).saturating_sub(1),
            KeyCode::Down => self.scroll.saturating_add(1).min(end),
            KeyCode::PageUp => self.scroll.min(end).saturating_sub(page),
            KeyCode::PageDown => self.scroll.saturating_add(page).min(end),
            KeyCode::Home => 0,
            KeyCode::End => end,
            _ => self.scroll,
        };
    }
}

fn add_text(lines: &mut Vec<(String, bool)>, text: &str, width: usize) {
    lines.extend(
        render::wrap(&terminal_text(text), width)
            .into_iter()
            .map(|line| (line, false)),
    );
}

fn add_heading(lines: &mut Vec<(String, bool)>, text: &str, width: usize) {
    lines.extend(
        render::wrap(&terminal_text(text), width)
            .into_iter()
            .map(|line| (line, true)),
    );
}
