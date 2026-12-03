//! Interactive input and display for a real terminal.

mod clipboard;
mod editor;
mod interaction;
pub(crate) use interaction::read_prompt;
mod panel;
pub(crate) mod recovery_line;
mod render;
mod transcript;
pub(crate) use render::{matches_session_name, SetupView};

use crate::config::StatuslineConfig;
use crate::events::{terminal_text, TurnOutput};
use crate::extensions::{Placement, Presentation};
use crate::session::ContextUsage;
use crossterm::cursor::{Hide, Show};
use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers,
};
use crossterm::execute;
use crossterm::style::{Attribute, ResetColor, SetAttribute};
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use editor::Editor;
use panel::Panel;
use std::collections::VecDeque;
use std::env;
use std::io::{self, IsTerminal};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use transcript::{Line, Message};
pub(crate) use transcript::{Message as SavedMessage, Role};

pub(crate) const MAX_MESSAGES: usize = 160;
const FRAME_INTERVAL: Duration = Duration::from_millis(32);
const SPINNER_INTERVAL: Duration = Duration::from_millis(120);
const UNICODE_SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const ASCII_SPINNER: &[&str] = &["|", "/", "-", "\\"];

pub(crate) const OPENING_MARK: &[&str] = &[
    "    o o o o o",
    "  o           o",
    "o               o",
    "o               o",
    "o               o",
    "o",
    "  o",
    "    o o o o o     #",
];
pub(crate) const OPENING_MARK_COMPACT: &[&str] =
    &["  o o o", "o       o", "o       o", "o", "  o o o   #"];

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
    group: Option<String>,
}

impl Choice {
    pub(crate) fn new(label: impl Into<String>, detail: impl Into<String>) -> Self {
        let label = label.into();
        Self {
            value: label.clone(),
            label: display_line(&label),
            detail: display_line(&detail.into()),
            edit_only: false,
            group: None,
        }
    }

    pub(crate) fn edit(mut self, value: impl Into<String>) -> Self {
        self.value = value.into();
        self.edit_only = true;
        self
    }

    pub(crate) fn grouped(mut self, name: &str) -> Self {
        self.group = Some(display_line(name));
        self
    }

    pub(crate) fn group(&self) -> Option<&str> {
        self.group.as_deref()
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
    pub(crate) context: ContextUsage,
    pub(crate) usage: crate::session::ReportedUsage,
}

impl Header {
    fn cleaned(self) -> Self {
        Self {
            identity: display_line(&self.identity),
            model: display_line(&self.model),
            provider: display_line(&self.provider),
            adapter: display_line(&self.adapter),
            context: self.context,
            usage: self.usage,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Ready,
    Working,
    Thinking,
    Reasoning,
    Streaming,
    Cancelling,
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

#[derive(Clone, Default)]
pub(crate) struct ChatInput {
    pub(crate) text: String,
    pub(crate) images: Vec<crate::images::ImageAttachment>,
}

impl From<String> for ChatInput {
    fn from(text: String) -> Self {
        Self {
            text,
            images: Vec::new(),
        }
    }
}

pub(crate) struct Chat {
    terminal: Option<RawTerminal>,
    dimensions: (usize, usize),
    color: bool,
    glyphs: Glyphs,
    header: Header,
    statusline: StatuslineConfig,
    repository: crate::statusline::RepositoryStatus,
    directory: String,
    last_duration: Option<Duration>,
    rail: Option<Panel>,
    rail_focused: bool,
    modal: Option<Panel>,
    messages: VecDeque<Message>,
    editor: Editor,
    overlay: Option<Menu>,
    palette: Vec<Choice>,
    palette_index: usize,
    dismissed: bool,
    saved_draft: Option<ChatInput>,
    pending_input: Option<ChatInput>,
    paste_error: Option<String>,
    pub(crate) failed_input: Option<ChatInput>,
    scroll: usize,
    phase: Phase,
    turn_started: Option<Instant>,
    status_detail: Option<String>,
    spinner_tick: usize,
    prewarm: Option<Arc<Mutex<Option<String>>>>,
    prewarm_last: Option<String>,
    mode: crate::session::WorkMode,
    tasklist: crate::tasklist::State,
}

impl Chat {
    pub(crate) fn open(header: Header, statusline: StatuslineConfig) -> io::Result<Self> {
        let dimensions = terminal_size();
        let raw = RawTerminal::open(true)?;
        Ok(Self {
            terminal: Some(raw),
            dimensions,
            color: color_enabled(),
            glyphs: Glyphs::current(),
            header: header.cleaned(),
            statusline,
            repository: Default::default(),
            directory: env::current_dir().ok().map_or_else(
                || "—".into(),
                |path| display_line(&path.display().to_string()),
            ),
            last_duration: None,
            rail: None,
            rail_focused: false,
            modal: None,
            messages: VecDeque::new(),
            editor: Editor::default(),
            overlay: None,
            palette: Vec::new(),
            palette_index: 0,
            dismissed: false,
            saved_draft: None,
            pending_input: None,
            paste_error: None,
            failed_input: None,
            scroll: 0,
            phase: Phase::Ready,
            turn_started: None,
            status_detail: None,
            spinner_tick: 0,
            prewarm: None,
            prewarm_last: None,
            mode: crate::session::WorkMode::Build,
            tasklist: Default::default(),
        })
    }

    pub(crate) fn set_prewarm(&mut self, handle: Option<Arc<Mutex<Option<String>>>>) {
        self.prewarm = handle;
        self.prewarm_last = self
            .prewarm
            .as_ref()
            .and_then(|slot| slot.lock().ok().and_then(|g| g.clone()));
    }

    pub(crate) fn suspend(&mut self) {
        self.terminal.take();
    }

    pub(crate) fn resume(&mut self) -> io::Result<()> {
        self.terminal = Some(RawTerminal::open(true)?);
        self.dimensions = terminal_size();
        Ok(())
    }

    pub(crate) fn statusline(&self) -> StatuslineConfig {
        self.statusline.clone()
    }
    pub(crate) fn set_tasklist(&mut self, state: &crate::tasklist::State) {
        self.tasklist.clone_from(state);
    }

    pub(crate) fn set_mode(&mut self, mode: crate::session::WorkMode) {
        self.mode = mode;
    }

    pub(crate) fn set_statusline(&mut self, statusline: StatuslineConfig) {
        self.statusline = statusline;
    }

    pub(crate) fn clear_panels(&mut self) {
        self.rail = None;
        self.rail_focused = false;
        self.modal = None;
    }

    pub(crate) fn present(&mut self, content: Presentation) {
        match content.placement {
            Placement::Inline => self.notice(content.plain_text()),
            Placement::Rail => {
                self.rail = Some(Panel::new(content));
                self.rail_focused = !render::rail_is_wide(self.dimensions.0);
            }
            Placement::Modal => self.modal = Some(Panel::new(content)),
        }
    }

    pub(crate) fn header(&mut self, header: Header) {
        self.header = header.cleaned();
        for panel in self.rail.iter_mut().chain(self.modal.iter_mut()) {
            panel.content.refresh(&self.header);
        }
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
        self.editor.replace(text.to_owned().into());
        self.refresh_palette();
    }

    pub(crate) fn saved_messages(&self) -> Vec<SavedMessage> {
        self.messages.iter().cloned().collect()
    }

    pub(crate) fn restore_transcript(&mut self, messages: Vec<SavedMessage>) {
        self.messages = messages.into();
        self.last_duration = self
            .messages
            .iter()
            .rev()
            .find_map(|message| message.elapsed);
    }

    pub(crate) fn clear(&mut self) {
        self.clear_view();
        self.last_duration = None;
        self.editor = Editor::default();
        self.paste_error = None;
        self.failed_input = None;
        self.saved_draft = None;
        self.pending_input = None;
    }

    pub(crate) fn clear_view(&mut self) {
        self.messages.clear();
        self.clear_panels();
        self.scroll = 0;
    }

    pub(crate) fn read(
        &mut self,
        jobs: &mut crate::agent_jobs::AgentJobs,
    ) -> io::Result<Option<ChatInput>> {
        if let Some(error) = self.paste_error.take() {
            self.notice(error);
        }
        render::draw(self)?;
        loop {
            if !self.panel_focused() {
                if let Some(line) = self.pending_input.take() {
                    return Ok(Some(line));
                }
            }
            let notices = jobs.take_notices();
            let mut redraw = !notices.is_empty();
            for notice in notices {
                self.notice(notice);
            }
            if let Some(slot) = &self.prewarm {
                let current = slot.lock().ok().and_then(|g| g.clone());
                if current != self.prewarm_last {
                    self.prewarm_last = current.clone();
                    redraw = true;
                }
                if current.is_none() {
                    self.prewarm = None;
                }
            }
            if self.repository.refresh(&self.statusline) || redraw {
                render::draw(self)?;
            }
            let mut timeout = self.repository.poll_interval();
            if jobs.has_pending_notices() {
                let interval = Duration::from_millis(200);
                timeout = Some(timeout.unwrap_or(interval).min(interval));
            }
            if self.prewarm.is_some() {
                let interval = Duration::from_millis(150);
                timeout = Some(timeout.unwrap_or(interval).min(interval));
            }
            if let Some(timeout) = timeout {
                if !event::poll(timeout)? {
                    continue;
                }
            }
            match event::read()? {
                Event::Resize(cols, rows) => self.resize(cols, rows),
                Event::Paste(text) if !self.panel_focused() => {
                    self.paste(&text);
                }
                Event::Key(key) if active(key) => match self.key(key, false) {
                    KeyResult::Exit => return Ok(None),
                    KeyResult::Submit(line) => return Ok(Some(line)),
                    KeyResult::Ignore => continue,
                    KeyResult::Redraw => {}
                    KeyResult::Reasoning => self.toggle_reasoning()?,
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
        number: u64,
        cancel: &AtomicBool,
        work: impl FnOnce(&mut TurnOutput<'_>) -> T + Send,
    ) -> io::Result<(Duration, T)> {
        self.run_worker(cancel, true, |sender| {
            let start = Instant::now();
            let mut observer = |kind: &str, fields: &serde_json::Value| {
                if let Some(chunk) = TurnChunk::read(kind, fields) {
                    sender.send(chunk).map_err(|_| io::ErrorKind::BrokenPipe)?;
                }
                Ok(())
            };
            let mut input = |prompt: &crate::interaction::Prompt| {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(crate::interaction::Reply::Declined);
                }
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                sender
                    .send(TurnChunk::Input(prompt.clone(), reply_tx))
                    .map_err(|_| io::ErrorKind::BrokenPipe)?;
                loop {
                    match reply_rx.recv_timeout(FRAME_INTERVAL) {
                        Ok(reply) => return Ok(reply),
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return Ok(crate::interaction::Reply::Unavailable)
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) if cancel.load(Ordering::Relaxed) => {
                            return Ok(crate::interaction::Reply::Declined)
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => (),
                    }
                }
            };
            let result =
                work(&mut TurnOutput::observe(number, &mut observer).with_input(&mut input));
            (start.elapsed(), result)
        })
    }

    pub(crate) fn finish_response(&mut self, elapsed: Option<Duration>) {
        if let Some(message) = self
            .messages
            .back_mut()
            .filter(|message| message.role == Role::Assistant)
        {
            message.elapsed = elapsed;
            if let Some(elapsed) = elapsed {
                self.last_duration = Some(elapsed);
            } else if message.is_empty() {
                self.messages.pop_back();
            }
        }
    }

    pub(crate) fn task<T: Send>(
        &mut self,
        cancel: &AtomicBool,
        work: impl FnOnce() -> T + Send,
    ) -> io::Result<T> {
        self.run_worker(cancel, false, |sender| {
            let result = work();
            drop(sender);
            result
        })
    }

    fn run_worker<T: Send>(
        &mut self,
        cancel: &AtomicBool,
        response: bool,
        work: impl FnOnce(SyncSender<TurnChunk>) -> T + Send,
    ) -> io::Result<T> {
        if response {
            self.push(Role::Assistant, "");
        }
        self.phase = if response {
            Phase::Thinking
        } else {
            Phase::Working
        };
        self.turn_started = Some(Instant::now());
        self.status_detail = None;
        self.spinner_tick = 0;
        let (sender, receiver) = mpsc::sync_channel(32);
        let result = thread::scope(|scope| {
            let worker = scope.spawn(move || work(sender));
            let display: io::Result<()> = (|| {
                let mut last_tick = Instant::now();
                render::draw(self)?;
                loop {
                    let mut changed = false;
                    for _ in 0..96 {
                        match receiver.try_recv() {
                            Ok(TurnChunk::Input(prompt, responder)) => {
                                let reply = interaction::read_prompt_until(&prompt, cancel)?;
                                let _ = responder.send(reply);
                                changed = true;
                            }
                            Ok(chunk) => {
                                self.delta(chunk);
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
                    if !matches!(self.phase, Phase::Ready | Phase::Streaming)
                        && last_tick.elapsed() >= SPINNER_INTERVAL
                    {
                        self.spinner_tick = self.spinner_tick.wrapping_add(1);
                        last_tick = Instant::now();
                        changed = true;
                    }
                    if changed {
                        render::draw(self)?;
                    }
                    if event::poll(FRAME_INTERVAL)? {
                        match event::read()? {
                            Event::Resize(cols, rows) => self.resize(cols, rows),
                            Event::Paste(text) if !self.panel_focused() => {
                                self.paste(&text);
                            }
                            Event::Key(key) if active(key) => {
                                if key.code == KeyCode::Char('c') && control(key) {
                                    cancel.store(true, Ordering::Relaxed);
                                    self.phase = Phase::Cancelling;
                                    if let Some(line) = self
                                        .pending_input
                                        .take()
                                        .filter(|_| self.editor.text().is_empty())
                                    {
                                        self.editor.replace(line);
                                        self.refresh_palette();
                                    }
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
        self.turn_started = None;
        self.status_detail = None;
        self.spinner_tick = 0;
        result
    }

    fn push(&mut self, role: Role, text: &str) {
        self.messages.push_back(Message::new(role, text));
        if self.messages.len() > MAX_MESSAGES {
            self.messages.pop_front();
        }
        self.scroll = 0;
    }

    fn delta(&mut self, chunk: TurnChunk) {
        let message = self.messages.back_mut();
        let phase = match (chunk, message) {
            (TurnChunk::Tasklist(state), _) => {
                self.tasklist = state;
                return;
            }
            (TurnChunk::Status(text), _) => {
                self.status_detail = Some(display_line(&text));
                return;
            }
            (TurnChunk::Text(text), Some(reply)) => {
                reply.append(&text);
                self.status_detail = None;
                Phase::Streaming
            }
            (TurnChunk::Reasoning(text), Some(reply)) => {
                reply.append_reasoning(&text, false);
                self.status_detail = None;
                Phase::Reasoning
            }
            (TurnChunk::Summary(text), Some(reply)) => {
                reply.append_reasoning(&text, true);
                self.status_detail = None;
                Phase::Reasoning
            }
            (TurnChunk::ReasoningStarted, _) => {
                self.status_detail = None;
                Phase::Reasoning
            }
            _ => return,
        };
        if self.phase != Phase::Cancelling
            && (phase == Phase::Streaming || self.phase != Phase::Streaming)
        {
            self.phase = phase;
        }
    }

    pub(crate) fn toggle_reasoning(&mut self) -> io::Result<()> {
        let responses: Vec<_> = self
            .messages
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, message)| message.has_reasoning())
            .map(|(index, message)| {
                (
                    index,
                    Choice::new(
                        message.preview(),
                        if message.expanded {
                            "Hide reasoning"
                        } else {
                            "View reasoning"
                        },
                    ),
                )
            })
            .collect();
        let index = match responses.as_slice() {
            [] => {
                self.notice("No provider reasoning is available in this conversation.");
                return Ok(());
            }
            [(index, _)] => *index,
            _ => {
                let choices: Vec<_> = responses.iter().map(|(_, choice)| choice.clone()).collect();
                let Some(selected) = self.select("Response reasoning", &choices, 0)? else {
                    return Ok(());
                };
                responses[selected].0
            }
        };
        self.messages[index].expanded = !self.messages[index].expanded;
        let width = render::transcript_width(self);
        self.scroll = self
            .messages
            .iter()
            .skip(index + 1)
            .map(|message| message.lines(width).len() + 1)
            .sum();
        Ok(())
    }

    fn panel_focused(&self) -> bool {
        self.modal.is_some() || self.rail_focused
    }

    fn panel_key(&mut self, key: KeyEvent) -> Option<KeyResult> {
        let focus_key = key.code == KeyCode::Char('f') && control(key);
        if self.panel_focused() {
            if key.code == KeyCode::Esc || focus_key {
                if self.modal.take().is_none() {
                    self.rail_focused = false;
                }
                return Some(KeyResult::Redraw);
            }
            if matches!(
                key.code,
                KeyCode::Up
                    | KeyCode::Down
                    | KeyCode::PageUp
                    | KeyCode::PageDown
                    | KeyCode::Home
                    | KeyCode::End
            ) {
                let (width, height) = render::panel_space(self, self.modal.is_some());
                if let Some(panel) = self.modal.as_mut().or(self.rail.as_mut()) {
                    panel.key(key.code, width, height);
                }
                return Some(KeyResult::Redraw);
            }
            return Some(KeyResult::Ignore);
        }
        if self.rail.is_some() {
            if focus_key {
                self.rail_focused = true;
                return Some(KeyResult::Redraw);
            }
            if key.code == KeyCode::Esc
                && self.current_overlay().is_none()
                && self.saved_draft.is_none()
            {
                self.rail = None;
                return Some(KeyResult::Redraw);
            }
        }
        None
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

    fn paste(&mut self, text: &str) {
        let image = if text.is_empty() {
            Some(clipboard::read_image())
        } else {
            clipboard::pasted_image_file(text)
        };
        if let Some(result) = image {
            if let Err(error) = result.and_then(|(mime, bytes)| self.editor.attach(mime, bytes)) {
                if self.phase == Phase::Ready {
                    self.notice(error);
                } else {
                    self.paste_error = Some(error);
                }
            }
        } else {
            self.editor.paste(text);
        }
        self.refresh_palette();
    }

    fn key(&mut self, key: KeyEvent, busy: bool) -> KeyResult {
        if let Some(result) = self.panel_key(key) {
            return result;
        }
        if !busy
            && key.code == KeyCode::Up
            && key.modifiers.is_empty()
            && self.editor.text().is_empty()
        {
            if let Some(input) = &self.failed_input {
                self.editor.replace(input.clone());
                self.refresh_palette();
                self.notice("Message restored. Edit it and press Enter to send a new turn.");
                return KeyResult::Redraw;
            }
        }
        let control = control(key);
        let shifted = key
            .modifiers
            .intersects(KeyModifiers::ALT | KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Char('v' | 'V') if control || key.modifiers.contains(KeyModifiers::SUPER) => {
                self.paste("");
            }
            KeyCode::Char('r') if control && !busy => return KeyResult::Reasoning,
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
                    self.editor.replace("/".to_owned().into());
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
            KeyCode::Enter if !shifted && busy => {
                if self.phase != Phase::Working || self.pending_input.is_some() {
                    return KeyResult::Ignore;
                }
                return match self.submit_input() {
                    KeyResult::Submit(line) => {
                        self.pending_input = Some(line);
                        KeyResult::Redraw
                    }
                    result => result,
                };
            }
            KeyCode::Enter if !shifted => return self.submit_input(),
            KeyCode::Tab if self.selected_choice().is_some() => {
                let choice = self.selected_choice().expect("choice exists");
                self.editor.replace(choice.value.into());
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

    fn submit_input(&mut self) -> KeyResult {
        let line = if let Some(choice) = self.selected_choice() {
            if choice.edit_only {
                self.editor.replace(choice.value.into());
                self.refresh_palette();
                return KeyResult::Redraw;
            }
            self.editor.take(false);
            choice.value.into()
        } else {
            if self.editor.text().trim().is_empty() {
                return KeyResult::Ignore;
            }
            self.editor.take(true)
        };
        if let Some(draft) = self.saved_draft.take() {
            self.editor.replace(draft);
        }
        self.refresh_palette();
        KeyResult::Submit(line)
    }

    fn selected_choice(&self) -> Option<Choice> {
        self.palette_items()
            .get(self.palette_index)
            .map(|&choice| choice.clone())
    }

    fn active_stage_label(&self) -> Option<String> {
        let base = match self.phase {
            Phase::Ready => {
                let stage = self.prewarm_last.as_deref()?;
                return Some(format!("{stage}{}", self.glyphs.ellipsis));
            }
            Phase::Working => self.status_detail.as_deref().unwrap_or("Working"),
            Phase::Thinking => self.status_detail.as_deref().unwrap_or("Generating"),
            Phase::Reasoning => "Thinking",
            Phase::Streaming => "Responding",
            Phase::Cancelling => "Cancelling",
        };
        if let Some(secs) = self
            .turn_started
            .map(|t| t.elapsed().as_secs())
            .filter(|&s| s >= 1 && self.phase != Phase::Streaming)
        {
            Some(format!("{base}{} {secs}s", self.glyphs.ellipsis))
        } else {
            Some(format!("{base}{}", self.glyphs.ellipsis))
        }
    }

    fn loading_indicator_line(&self, width: usize) -> Option<Line> {
        if self.phase == Phase::Ready || self.phase == Phase::Streaming {
            return None;
        }
        let frames = if self.glyphs.line == "-" {
            ASCII_SPINNER
        } else {
            UNICODE_SPINNER
        };
        let spinner = frames[self.spinner_tick % frames.len()];
        let label = self.active_stage_label()?;
        let left = format!("{spinner} {label}");
        let hint = "Ctrl+C to cancel";
        let right =
            (render::width(&left) + render::width(hint) + 3 <= width).then(|| hint.to_owned());
        Some(Line {
            links: Vec::new(),
            left,
            right,
            role: Role::Assistant,
            heading: false,
            muted: true,
        })
    }

    fn transcript(&self, width: usize) -> Vec<Line> {
        let mut lines = Vec::new();
        // Wrap enough recent rows for the viewport and current scroll offset.
        let count = self
            .dimensions
            .1
            .saturating_add(self.scroll)
            .saturating_add(4);
        let last_index = self.messages.len().saturating_sub(1);
        for (index, message) in self.messages.iter().enumerate().rev() {
            if !lines.is_empty() {
                lines.push(Line::blank());
            }
            let mut rendered = message.lines(width);
            if index == last_index && message.role == Role::Assistant && message.is_empty() {
                if let Some(status_line) = self.loading_indicator_line(width) {
                    rendered.push(status_line);
                }
            }
            lines.extend(rendered.into_iter().rev());
            if lines.len() >= count {
                break;
            }
        }
        lines.reverse();
        lines
    }
}

enum TurnChunk {
    Input(
        crate::interaction::Prompt,
        SyncSender<crate::interaction::Reply>,
    ),
    Tasklist(crate::tasklist::State),
    Status(String),
    Text(String),
    ReasoningStarted,
    Reasoning(String),
    Summary(String),
}

impl TurnChunk {
    fn read(kind: &str, fields: &serde_json::Value) -> Option<Self> {
        if kind == "tasklist.updated" {
            return serde_json::from_value(fields.clone())
                .ok()
                .map(Self::Tasklist);
        }
        if kind == "reasoning.started" {
            return Some(Self::ReasoningStarted);
        }
        let text = fields
            .get("text")?
            .as_str()
            .filter(|text| !text.is_empty())?;
        match kind {
            "status.updated" => Some(Self::Status(text.into())),
            "text.delta" => Some(Self::Text(text.into())),
            "reasoning.delta" => Some(Self::Reasoning(text.into())),
            "reasoning.summary" => Some(Self::Summary(text.into())),
            _ => None,
        }
    }
}

enum KeyResult {
    Reasoning,
    Ignore,
    Redraw,
    Submit(ChatInput),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_chat() -> Chat {
        Chat {
            terminal: None,
            dimensions: (80, 24),
            color: false,
            glyphs: Glyphs::UNICODE,
            header: Header {
                identity: "kern-27b".into(),
                model: "kern-27b".into(),
                provider: "llama.cpp".into(),
                adapter: "nextjs16".into(),
                usage: Default::default(),
                context: ContextUsage {
                    used: 0,
                    limit: 131_072,
                    is_estimate: true,
                },
            },
            statusline: StatuslineConfig::default(),
            repository: Default::default(),
            directory: ".".into(),
            last_duration: None,
            rail: None,
            rail_focused: false,
            modal: None,
            messages: VecDeque::new(),
            editor: Editor::default(),
            overlay: None,
            palette: Vec::new(),
            palette_index: 0,
            dismissed: false,
            saved_draft: None,
            pending_input: None,
            paste_error: None,
            failed_input: None,
            scroll: 0,
            phase: Phase::Ready,
            turn_started: None,
            status_detail: None,
            spinner_tick: 0,
            prewarm: None,
            prewarm_last: None,
            mode: crate::session::WorkMode::Build,
            tasklist: Default::default(),
        }
    }

    #[test]
    fn renders_inline_loading_stage_until_first_token_arrives() {
        let mut chat = test_chat();
        chat.user("hello");
        chat.push(Role::Assistant, "");
        chat.phase = Phase::Thinking;
        chat.turn_started = Some(Instant::now() - Duration::from_secs(7));
        chat.spinner_tick = 1;

        let chunk = TurnChunk::read(
            "status.updated",
            &serde_json::json!({ "text": "Loading model weights into GPU/RAM" }),
        )
        .expect("status chunk");
        chat.delta(chunk);

        let lines = chat.transcript(80);
        let loading = lines.last().expect("loading indicator row");
        assert!(loading.muted);
        assert!(loading
            .left
            .contains("⠙ Loading model weights into GPU/RAM…"));
        assert!(loading.left.contains("7s"));
        assert_eq!(loading.right.as_deref(), Some("Ctrl+C to cancel"));

        // First streamed token replaces the loading indicator cleanly.
        chat.delta(TurnChunk::Text("Hi there!".into()));
        assert_eq!(chat.phase, Phase::Streaming);
        assert!(chat.status_detail.is_none());
        let streamed = chat.transcript(80);
        assert_eq!(streamed.last().unwrap().left, "Hi there!");
    }

    #[test]
    fn header_stage_reflects_background_prewarm_while_idle() {
        let mut chat = test_chat();
        assert_eq!(chat.active_stage_label(), None);

        let slot = Arc::new(Mutex::new(Some(
            "Loading model weights into GPU/RAM".into(),
        )));
        chat.set_prewarm(Some(Arc::clone(&slot)));
        assert_eq!(
            chat.active_stage_label().as_deref(),
            Some("Loading model weights into GPU/RAM…")
        );

        chat.set_prewarm(None);
        assert_eq!(chat.active_stage_label(), None);
    }
}
