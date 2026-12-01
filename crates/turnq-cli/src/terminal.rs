//! Interactive input and display for a real terminal.

mod editor;
mod render;
pub(crate) use render::SetupView;

use crate::events::terminal_text;
use crossterm::cursor::{Hide, Show};
use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers,
};
use crossterm::execute;
use crossterm::style::{Attribute, ResetColor, SetAttribute};
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use editor::Editor;
use std::collections::VecDeque;
use std::env;
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError};
use std::thread;
use std::time::Duration;

const MAX_MESSAGES: usize = 160;
const MAX_DISPLAY_BYTES: usize = 120 * 1024;
const FRAME_INTERVAL: Duration = Duration::from_millis(32);

pub(crate) const OPENING_MARK: &[&str] = &[
    "              o o",
    "            o",
    "          o o @ >",
    "          o o",
    "        o o O o",
    "      o o o O O",
    "    o o o O O O",
    "  o o o O O O O",
    "o o O O O O O",
    "      o   o",
];
pub(crate) const OPENING_MARK_COMPACT: &[&str] = &[
    "        o o",
    "      o @ >",
    "    o o O",
    "  o O O O",
    "      o o",
];

pub(crate) fn enabled() -> bool {
    io::stdin().is_terminal()
        && io::stdout().is_terminal()
        && io::stderr().is_terminal()
        && env::var_os("TERM").is_none_or(|term| term != "dumb")
        && env::var_os("TURNQ_PLAIN").is_none_or(|value| value != "1")
}

fn color_enabled() -> bool {
    env::var_os("NO_COLOR").is_none()
}

struct RawTerminal {
    alternate: bool,
}

impl RawTerminal {
    fn open(alternate: bool) -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let guard = Self { alternate };
        let stdout = io::stdout();
        if alternate {
            execute!(stdout.lock(), EnterAlternateScreen, Hide)?;
        }
        execute!(stdout.lock(), EnableBracketedPaste)?;
        Ok(guard)
    }
}

impl Drop for RawTerminal {
    fn drop(&mut self) {
        let stdout = io::stdout();
        let _ = execute!(
            stdout.lock(),
            SetAttribute(Attribute::Reset),
            ResetColor,
            DisableBracketedPaste,
            Show
        );
        if self.alternate {
            let _ = execute!(stdout.lock(), LeaveAlternateScreen);
        }
        let _ = terminal::disable_raw_mode();
    }
}

#[derive(Clone, Copy)]
struct Glyphs {
    chevron: &'static str,
    line: &'static str,
    ellipsis: &'static str,
}

impl Glyphs {
    const UNICODE: Self = Self {
        chevron: "›",
        line: "─",
        ellipsis: "…",
    };
    const ASCII: Self = Self {
        chevron: ">",
        line: "-",
        ellipsis: "...",
    };

    fn current() -> Self {
        let locale = ["LC_ALL", "LC_CTYPE", "LANG"]
            .into_iter()
            .find_map(env::var_os);
        if env::var_os("TURNQ_ASCII").is_some_and(|value| value == "1")
            || locale.is_some_and(|locale| locale == "C" || locale == "POSIX")
        {
            Self::ASCII
        } else {
            Self::UNICODE
        }
    }
}

#[derive(Clone)]
pub(crate) struct Choice {
    label: String,
    detail: String,
    value: String,
    edit_only: bool,
}

impl Choice {
    pub(crate) fn new(label: impl Into<String>, detail: impl Into<String>) -> Self {
        let label = label.into();
        Self {
            value: label.clone(),
            label: display_line(&label),
            detail: display_line(&detail.into()),
            edit_only: false,
        }
    }

    pub(crate) fn edit(mut self, value: impl Into<String>) -> Self {
        self.value = value.into();
        self.edit_only = true;
        self
    }

    pub(crate) fn label(&self) -> &str {
        &self.label
    }
    pub(crate) fn detail(&self) -> &str {
        &self.detail
    }
}

fn display_line(text: &str) -> String {
    terminal_text(text).replace(['\n', '\t'], " ")
}

pub(crate) struct Header {
    pub(crate) identity: String,
    pub(crate) model: String,
    pub(crate) provider: String,
    pub(crate) adapter: String,
}

impl Header {
    fn cleaned(self) -> Self {
        Self {
            identity: display_line(&self.identity),
            model: display_line(&self.model),
            provider: display_line(&self.provider),
            adapter: display_line(&self.adapter),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    User,
    Assistant,
    Notice,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Ready,
    Working,
    Thinking,
    Streaming,
    Cancelling,
}

struct Message {
    role: Role,
    text: String,
    truncated: bool,
}

struct Menu {
    title: String,
    note: Option<String>,
    choices: Vec<Choice>,
    selected: usize,
}

struct Overlay<'a> {
    title: &'a str,
    note: Option<&'a str>,
    choices: Vec<&'a Choice>,
    selected: usize,
}

pub(crate) struct Chat {
    _terminal: RawTerminal,
    dimensions: (usize, usize),
    color: bool,
    glyphs: Glyphs,
    header: Header,
    messages: VecDeque<Message>,
    editor: Editor,
    overlay: Option<Menu>,
    palette: Vec<Choice>,
    palette_index: usize,
    dismissed: bool,
    saved_draft: Option<String>,
    scroll: usize,
    phase: Phase,
}

impl Chat {
    pub(crate) fn open(header: Header) -> io::Result<Self> {
        let dimensions = terminal_size();
        let raw = RawTerminal::open(true)?;
        Ok(Self {
            _terminal: raw,
            dimensions,
            color: color_enabled(),
            glyphs: Glyphs::current(),
            header: header.cleaned(),
            messages: VecDeque::new(),
            editor: Editor::default(),
            overlay: None,
            palette: Vec::new(),
            palette_index: 0,
            dismissed: false,
            saved_draft: None,
            scroll: 0,
            phase: Phase::Ready,
        })
    }

    pub(crate) fn header(&mut self, header: Header) {
        self.header = header.cleaned();
    }
    pub(crate) fn set_palette(&mut self, entries: Vec<Choice>) {
        self.palette = entries;
    }
    pub(crate) fn notice(&mut self, text: impl AsRef<str>) {
        self.push(Role::Notice, text.as_ref());
    }
    pub(crate) fn user(&mut self, text: &str) {
        self.push(Role::User, text);
    }

    pub(crate) fn prefill(&mut self, text: &str) {
        self.editor.replace(text.to_owned());
        self.refresh_palette();
    }

    pub(crate) fn clear(&mut self) {
        self.messages.clear();
        self.editor.clear_history();
        self.saved_draft = None;
        self.scroll = 0;
    }

    pub(crate) fn read(&mut self) -> io::Result<Option<String>> {
        render::draw(self)?;
        loop {
            match event::read()? {
                Event::Resize(cols, rows) => self.resize(cols, rows),
                Event::Paste(text) => {
                    self.editor.paste(&text);
                    self.refresh_palette();
                }
                Event::Key(key) if active(key) => match self.key(key, false) {
                    KeyResult::Exit => return Ok(None),
                    KeyResult::Submit(line) => return Ok(Some(line)),
                    KeyResult::Ignore => continue,
                    KeyResult::Redraw => {}
                },
                _ => continue,
            }
            render::draw(self)?;
        }
    }

    pub(crate) fn select(
        &mut self,
        title: &str,
        choices: &[Choice],
        initial: usize,
    ) -> io::Result<Option<usize>> {
        self.select_with_note(title, None, choices, initial)
    }

    pub(crate) fn select_with_note(
        &mut self,
        title: &str,
        note: Option<&str>,
        choices: &[Choice],
        initial: usize,
    ) -> io::Result<Option<usize>> {
        if choices.is_empty() {
            return Ok(None);
        }
        self.overlay = Some(Menu {
            title: display_line(title),
            note: note.map(display_line),
            choices: choices.to_vec(),
            selected: initial.min(choices.len() - 1),
        });
        let result = self.read_menu();
        self.overlay = None;
        result
    }

    fn read_menu(&mut self) -> io::Result<Option<usize>> {
        render::draw(self)?;
        loop {
            match event::read()? {
                Event::Resize(cols, rows) => self.resize(cols, rows),
                Event::Key(key) if active(key) => {
                    let menu = self.overlay.as_mut().expect("menu is open");
                    match key.code {
                        KeyCode::Esc => return Ok(None),
                        KeyCode::Char('c') | KeyCode::Char('d') if control(key) => return Ok(None),
                        KeyCode::Enter => return Ok(Some(menu.selected)),
                        KeyCode::Home => menu.selected = 0,
                        KeyCode::End => menu.selected = menu.choices.len() - 1,
                        KeyCode::Up | KeyCode::BackTab => {
                            advance(&mut menu.selected, menu.choices.len(), false)
                        }
                        KeyCode::Down | KeyCode::Tab => {
                            advance(&mut menu.selected, menu.choices.len(), true)
                        }
                        _ => continue,
                    }
                }
                _ => continue,
            }
            render::draw(self)?;
        }
    }

    pub(crate) fn stream<T: Send>(
        &mut self,
        cancel: &AtomicBool,
        work: impl FnOnce(&mut dyn Write) -> T + Send,
    ) -> io::Result<T> {
        self.run_worker(cancel, true, work)
    }

    pub(crate) fn task<T: Send>(
        &mut self,
        cancel: &AtomicBool,
        work: impl FnOnce() -> T + Send,
    ) -> io::Result<T> {
        self.run_worker(cancel, false, |_| work())
    }

    fn run_worker<T: Send>(
        &mut self,
        cancel: &AtomicBool,
        response: bool,
        work: impl FnOnce(&mut dyn Write) -> T + Send,
    ) -> io::Result<T> {
        if response {
            self.push(Role::Assistant, "");
        }
        self.phase = if response {
            Phase::Thinking
        } else {
            Phase::Working
        };
        let (sender, receiver) = mpsc::sync_channel(32);
        let result = thread::scope(|scope| {
            let worker = scope.spawn(move || work(&mut StreamWriter(sender)));
            let display: io::Result<()> = (|| {
                render::draw(self)?;
                loop {
                    let mut changed = false;
                    for _ in 0..96 {
                        match receiver.try_recv() {
                            Ok(text) => {
                                self.delta(&text);
                                changed = true;
                            }
                            Err(TryRecvError::Disconnected) => return Ok(()),
                            Err(TryRecvError::Empty) => break,
                        }
                    }
                    if cancel.load(Ordering::Relaxed) && self.phase != Phase::Cancelling {
                        self.phase = Phase::Cancelling;
                        changed = true;
                    }
                    if changed {
                        render::draw(self)?;
                    }
                    if event::poll(FRAME_INTERVAL)? {
                        match event::read()? {
                            Event::Resize(cols, rows) => self.resize(cols, rows),
                            Event::Paste(text) => {
                                self.editor.paste(&text);
                                self.refresh_palette();
                            }
                            Event::Key(key) if active(key) => {
                                if key.code == KeyCode::Char('c') && control(key) {
                                    cancel.store(true, Ordering::Relaxed);
                                    self.phase = Phase::Cancelling;
                                } else {
                                    self.key(key, true);
                                }
                            }
                            _ => {}
                        }
                        render::draw(self)?;
                    }
                }
            })();
            drop(receiver);
            if display.is_err() {
                cancel.store(true, Ordering::Relaxed);
            }
            let completed = worker.join();
            display?;
            completed.map_err(|_| io::Error::other("Model worker stopped unexpectedly."))
        });
        self.phase = Phase::Ready;
        if response
            && self
                .messages
                .back()
                .is_some_and(|message| message.role == Role::Assistant && message.text.is_empty())
        {
            self.messages.pop_back();
        }
        render::draw(self)?;
        result
    }

    fn push(&mut self, role: Role, text: &str) {
        let mut message = Message {
            role,
            text: String::new(),
            truncated: false,
        };
        append(&mut message, text);
        self.messages.push_back(message);
        if self.messages.len() > MAX_MESSAGES {
            self.messages.pop_front();
        }
        self.scroll = 0;
    }

    fn delta(&mut self, text: &str) {
        if self.phase != Phase::Cancelling {
            self.phase = Phase::Streaming;
        }
        if let Some(message) = self.messages.back_mut() {
            append(message, text);
        }
    }

    fn resize(&mut self, cols: u16, rows: u16) {
        self.dimensions = nonzero_size(cols, rows);
    }

    fn palette_items(&self) -> Vec<&Choice> {
        let text = self.editor.text();
        if self.dismissed || !text.starts_with('/') || text.contains('\n') {
            return Vec::new();
        }
        let mut choices: Vec<_> = self
            .palette
            .iter()
            .filter(|choice| choice.value.trim_end().starts_with(text))
            .collect();
        if let Some(exact) = choices
            .iter()
            .position(|choice| choice.value.trim_end() == text)
        {
            choices.swap(0, exact);
        }
        choices
    }

    fn current_overlay(&self) -> Option<Overlay<'_>> {
        if let Some(menu) = &self.overlay {
            return Some(Overlay {
                title: &menu.title,
                note: menu.note.as_deref(),
                choices: menu.choices.iter().collect(),
                selected: menu.selected,
            });
        }
        let text = self.editor.text();
        if self.dismissed || !text.starts_with('/') || text.contains('\n') {
            return None;
        }
        let choices = self.palette_items();
        if choices.is_empty() && text.contains(char::is_whitespace) {
            return None;
        }
        let selected = self.palette_index.min(choices.len().saturating_sub(1));
        Some(Overlay {
            title: "Commands",
            note: None,
            choices,
            selected,
        })
    }

    fn refresh_palette(&mut self) {
        self.dismissed = false;
        self.palette_index = 0;
    }

    fn key(&mut self, key: KeyEvent, busy: bool) -> KeyResult {
        let control = control(key);
        let shifted = key
            .modifiers
            .intersects(KeyModifiers::ALT | KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Char('d') if control && !busy && self.editor.text().is_empty() => {
                return KeyResult::Exit
            }
            KeyCode::Char('c') if control => {
                if self.editor.text().is_empty() {
                    self.notice("Use /exit or Ctrl+D to leave TurnQ.");
                }
                self.editor.take(false);
                self.saved_draft = None;
                self.refresh_palette();
            }
            KeyCode::Char('p') if control => {
                if !self.editor.text().starts_with('/') {
                    self.saved_draft = Some(self.editor.take(false));
                    self.editor.replace("/".into());
                }
                self.refresh_palette();
            }
            KeyCode::Esc => {
                if let Some(draft) = self.saved_draft.take() {
                    self.editor.replace(draft);
                }
                self.dismissed = true;
            }
            KeyCode::PageUp => {
                self.scroll = self
                    .scroll
                    .saturating_add(self.dimensions.1.saturating_sub(10).max(3))
            }
            KeyCode::PageDown => {
                self.scroll = self
                    .scroll
                    .saturating_sub(self.dimensions.1.saturating_sub(10).max(3))
            }
            KeyCode::End if self.scroll > 0 && self.editor.text().is_empty() => self.scroll = 0,
            KeyCode::Enter if !shifted && busy => return KeyResult::Ignore,
            KeyCode::Enter if !shifted => {
                if let Some(choice) = self.selected_choice() {
                    if choice.edit_only {
                        self.editor.replace(choice.value);
                        self.refresh_palette();
                        return KeyResult::Redraw;
                    }
                    let line = choice.value;
                    self.editor.take(false);
                    if let Some(draft) = self.saved_draft.take() {
                        self.editor.replace(draft);
                    }
                    self.refresh_palette();
                    return KeyResult::Submit(line);
                }
                if self.editor.text().trim().is_empty() {
                    return KeyResult::Ignore;
                }
                let line = self.editor.take(true);
                if let Some(draft) = self.saved_draft.take() {
                    self.editor.replace(draft);
                }
                self.refresh_palette();
                return KeyResult::Submit(line);
            }
            KeyCode::Tab if self.selected_choice().is_some() => {
                let choice = self.selected_choice().expect("choice exists");
                self.editor.replace(choice.value);
                self.refresh_palette();
            }
            KeyCode::Up | KeyCode::Down | KeyCode::BackTab if !self.palette_items().is_empty() => {
                let count = self.palette_items().len();
                advance(&mut self.palette_index, count, key.code == KeyCode::Down);
            }
            _ => {
                if !self.editor.edit(key, true) {
                    return KeyResult::Ignore;
                }
                self.refresh_palette();
            }
        }
        KeyResult::Redraw
    }

    fn selected_choice(&self) -> Option<Choice> {
        self.palette_items()
            .get(self.palette_index)
            .map(|&choice| choice.clone())
    }

    fn transcript(&self, width: usize) -> Vec<(Role, String, bool)> {
        let mut lines = Vec::new();
        // Wrapping a very long old transcript on every keystroke wastes time.
        // Keep enough recent rows for the viewport and current scroll offset.
        let count = self
            .dimensions
            .1
            .saturating_add(self.scroll)
            .saturating_add(4);
        for message in self.messages.iter().rev() {
            if !lines.is_empty() {
                lines.push((Role::Notice, String::new(), false));
            }
            let role = message.role;
            let label = match role {
                Role::User => "YOU",
                Role::Assistant => "TURNQ",
                Role::Notice => "SESSION",
            };
            for line in render::wrap(&message.text, width).into_iter().rev() {
                lines.push((role, line, false));
            }
            lines.push((role, label.into(), true));
            if lines.len() >= count {
                break;
            }
        }
        lines.reverse();
        lines
    }
}

fn append(message: &mut Message, text: &str) {
    if message.truncated {
        return;
    }
    let clean = terminal_text(text);
    let remaining = MAX_DISPLAY_BYTES.saturating_sub(message.text.len());
    if clean.len() <= remaining {
        message.text.push_str(&clean);
    } else {
        let mut limit = remaining;
        while !clean.is_char_boundary(limit) {
            limit -= 1;
        }
        message.text.push_str(&clean[..limit]);
        message.text.push_str("\n[Display limit reached]");
        message.truncated = true;
    }
}

struct StreamWriter(SyncSender<String>);

impl Write for StreamWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let text = std::str::from_utf8(buf)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        self.0
            .send(text.to_owned())
            .map_err(|_| io::ErrorKind::BrokenPipe)?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

enum KeyResult {
    Ignore,
    Redraw,
    Submit(String),
    Exit,
}

fn control(key: KeyEvent) -> bool {
    key.modifiers.contains(KeyModifiers::CONTROL)
}
fn active(key: KeyEvent) -> bool {
    key.kind != KeyEventKind::Release
}

fn advance(index: &mut usize, count: usize, down: bool) {
    if count > 0 {
        *index = if down {
            (*index + 1) % count
        } else {
            (*index + count - 1) % count
        };
    }
}

fn terminal_size() -> (usize, usize) {
    terminal::size().map_or((80, 24), |(cols, rows)| nonzero_size(cols, rows))
}

fn nonzero_size(cols: u16, rows: u16) -> (usize, usize) {
    (
        usize::from(if cols == 0 { 80 } else { cols }),
        usize::from(if rows == 0 { 24 } else { rows }),
    )
}
