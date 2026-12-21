//! Interactive input and display for a real terminal.

mod clipboard;
mod editor;
mod input;
mod markdown;
pub(crate) mod recovery_line;
mod render;
mod transcript;
pub(crate) use render::SetupView;

use crate::config::Thinking;
use crate::events::{terminal_text, ApprovalRequest, Decision, TurnOutput};
use crate::images::{self, PromptInput};
use crate::session::ContextUsage;
use crossterm::cursor::{Hide, Show};
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
    KeyCode, KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags, MouseButton,
    MouseEvent, MouseEventKind, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::style::{Attribute, ResetColor, SetAttribute};
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use editor::Editor;
use render::{Mark, Tone};
use std::collections::VecDeque;
use std::env;
use std::io::{self, IsTerminal};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use transcript::{ActivityTarget, Line, Message, Role};

const MAX_MESSAGES: usize = 160;
const FRAME_INTERVAL: Duration = Duration::from_millis(32);
const SPINNER_INTERVAL: Duration = Duration::from_millis(120);
const WHEEL_ROWS: usize = 3;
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
        && escapes_supported()
}

/// Whether the console acts on escape sequences. A Windows console in legacy
/// mode prints them. Asking switches them on where the console can.
pub(crate) fn escapes_supported() -> bool {
    #[cfg(windows)]
    {
        crossterm::ansi_support::supports_ansi()
    }
    #[cfg(not(windows))]
    {
        true
    }
}

fn color_enabled() -> bool {
    env::var_os("NO_COLOR").is_none()
}

struct RawTerminal {
    alternate: bool,
    mouse: bool,
    enhanced_keys: bool,
}

impl RawTerminal {
    fn open(alternate: bool) -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let mut guard = Self {
            alternate,
            mouse: false,
            enhanced_keys: false,
        };
        let stdout = io::stdout();
        if alternate {
            execute!(stdout.lock(), EnterAlternateScreen, Hide)?;
            render::invalidate();
        }
        execute!(stdout.lock(), EnableBracketedPaste)?;
        if env::var_os("TURNQ_SIMPLE_KEYS").is_none_or(|value| value != "1")
            && execute!(
                stdout.lock(),
                PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
            )
            .is_ok()
        {
            guard.enhanced_keys = true;
        }
        Ok(guard)
    }

    /// Has the terminal report the wheel and drags. Its own selection then needs
    /// the terminal's modifier key, so `TURNQ_MOUSE=0` leaves the mouse alone.
    fn with_mouse(mut self) -> io::Result<Self> {
        if env::var_os("TURNQ_MOUSE").is_none_or(|value| value != "0") {
            execute!(io::stdout().lock(), EnableMouseCapture)?;
            self.mouse = true;
        }
        Ok(self)
    }
}

impl Drop for RawTerminal {
    fn drop(&mut self) {
        let stdout = io::stdout();
        if self.enhanced_keys {
            let _ = execute!(stdout.lock(), PopKeyboardEnhancementFlags);
        }
        if self.mouse {
            let _ = execute!(stdout.lock(), DisableMouseCapture);
        }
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
    mark: &'static str,
    bar: &'static str,
    aside: &'static str,
    bullet: &'static str,
    dot: &'static str,
    hollow: &'static str,
    caret: &'static str,
    filled: &'static str,
    empty: &'static str,
    fold_closed: &'static str,
    fold_open: &'static str,
    ok: &'static str,
    fail: &'static str,
    /// Top left, top right, bottom left, bottom right.
    corners: [&'static str; 4],
}

impl Glyphs {
    const UNICODE: Self = Self {
        chevron: "›",
        line: "─",
        ellipsis: "…",
        mark: "◆",
        bar: "▌",
        aside: "│",
        bullet: "•",
        dot: "●",
        hollow: "○",
        caret: "▍",
        filled: "━",
        empty: "┄",
        fold_closed: "▸",
        fold_open: "▾",
        ok: "✓",
        fail: "✗",
        corners: ["╭", "╮", "╰", "╯"],
    };
    const ASCII: Self = Self {
        chevron: ">",
        line: "-",
        ellipsis: "...",
        mark: "*",
        bar: ">",
        aside: "|",
        bullet: "-",
        dot: "o",
        hollow: ".",
        caret: "_",
        filled: "#",
        empty: ".",
        fold_closed: ">",
        fold_open: "v",
        ok: "+",
        fail: "x",
        corners: ["+", "+", "+", "+"],
    };

    fn current() -> Self {
        let locale = ["LC_ALL", "LC_CTYPE", "LANG"]
            .into_iter()
            .find_map(env::var_os);
        // The classic Windows console has no font fallback and shows these
        // glyphs as boxes. Windows Terminal, VS Code and others name themselves.
        let classic_console = cfg!(windows)
            && ["WT_SESSION", "TERM_PROGRAM", "TERM"]
                .into_iter()
                .all(|name| env::var_os(name).is_none());
        if env::var_os("TURNQ_ASCII").is_some_and(|value| value == "1")
            || locale.is_some_and(|locale| locale == "C" || locale == "POSIX")
            || classic_console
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
}

impl Choice {
    pub(crate) fn new(label: impl Into<String>, detail: impl Into<String>) -> Self {
        let label = label.into();
        Self {
            value: label.clone(),
            label: display_line(&label),
            detail: display_line(&detail.into()),
        }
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GoalBanner {
    pub(crate) objective: String,
    pub(crate) status: String,
    pub(crate) done: usize,
    pub(crate) total: usize,
    pub(crate) current_step: Option<String>,
}

impl GoalBanner {
    fn cleaned(self) -> Self {
        Self {
            objective: display_line(&self.objective),
            status: display_line(&self.status),
            done: self.done,
            total: self.total,
            current_step: self.current_step.map(|s| display_line(&s)),
        }
    }
}

pub(crate) struct Header {
    pub(crate) model: String,
    pub(crate) provider: String,
    pub(crate) adapter: String,
    pub(crate) context: ContextUsage,
    pub(crate) thinking: Thinking,
    pub(crate) vision: bool,
    pub(crate) computer_control: bool,
    pub(crate) yolo: bool,
    pub(crate) bg_tasks: usize,
    pub(crate) goal: Option<GoalBanner>,
    pub(crate) speed: Option<f64>,
    pub(crate) instructions: Option<String>,
}

impl Header {
    fn cleaned(self) -> Self {
        Self {
            model: display_line(&self.model),
            provider: display_line(&self.provider),
            adapter: display_line(&self.adapter),
            context: self.context,
            thinking: self.thinking,
            vision: self.vision,
            computer_control: self.computer_control,
            yolo: self.yolo,
            bg_tasks: self.bg_tasks,
            goal: self.goal.map(GoalBanner::cleaned),
            speed: self.speed,
            instructions: self.instructions.map(|s| display_line(&s)),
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

/// A cell of the conversation: a message, a row of its wrapped text and a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Spot {
    message: usize,
    row: usize,
    column: usize,
}

/// Text marked with the mouse, from where the button went down to the pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Selection {
    anchor: Spot,
    head: Spot,
}

struct Menu {
    title: String,
    choices: Vec<Choice>,
    selected: usize,
}

pub(crate) struct LiveModal {
    pub title: String,
    pub body: String,
    pub refresh_command: Option<String>,
    pub refresh_bg_tasks: Option<usize>,
}

pub(crate) type LiveCommandHandler = Box<dyn FnMut(&str) -> Option<LiveModal>>;

pub(super) struct Modal {
    pub title: String,
    pub body: String,
    pub refresh_command: Option<String>,
    pub scroll: usize,
}

struct Overlay<'a> {
    title: &'a str,
    choices: Vec<&'a Choice>,
    selected: usize,
}

pub(crate) struct HistoryPager {
    pub session_id: String,
    pub next_end_offset: u64,
    pub loaded_turns: usize,
    pub total_turns: usize,
    pub banner_present: bool,
}

pub(crate) struct Chat {
    terminal: Option<RawTerminal>,
    dimensions: (usize, usize),
    color: bool,
    glyphs: Glyphs,
    header: Header,
    messages: VecDeque<Message>,
    history_pager: Option<HistoryPager>,
    editor: Editor,
    overlay: Option<Menu>,
    modal: Option<Modal>,
    live_commands: Option<LiveCommandHandler>,
    palette: Vec<Choice>,
    palette_index: usize,
    dismissed: bool,
    saved_draft: Option<PromptInput>,
    pending_input: Option<PromptInput>,
    pub(crate) failed_input: Option<PromptInput>,
    scroll: usize,
    selection: Option<Selection>,
    /// Where the button went down, while it is held.
    drag: Option<Spot>,
    /// Where a left-button drag started inside the input composer.
    input_drag: Option<usize>,
    /// True right after copying an input selection so the footer confirms it.
    input_copied: bool,
    /// Whether the pointer moved while the button was held.
    dragged: bool,
    phase: Phase,
    turn_started: Option<Instant>,
    status_detail: Option<String>,
    spinner_tick: usize,
    prewarm: Option<Arc<Mutex<Option<String>>>>,
    prewarm_last: Option<String>,
    tasks: Option<Arc<crate::bg_tasks::TaskManager>>,
    todo: Option<Arc<crate::todo::TodoStore>>,
    queue: Option<Arc<crate::queue::MessageQueue>>,
    queue_paused: bool,
}

impl Chat {
    pub(crate) fn open(header: Header) -> io::Result<Self> {
        let dimensions = terminal_size();
        let raw = RawTerminal::open(true)?.with_mouse()?;
        Ok(Self {
            terminal: Some(raw),
            dimensions,
            color: color_enabled(),
            glyphs: Glyphs::current(),
            header: header.cleaned(),
            messages: VecDeque::new(),
            history_pager: None,
            editor: Editor::default(),
            overlay: None,
            modal: None,
            live_commands: None,
            palette: Vec::new(),
            palette_index: 0,
            dismissed: false,
            saved_draft: None,
            pending_input: None,
            failed_input: None,
            scroll: 0,
            selection: None,
            drag: None,
            input_drag: None,
            input_copied: false,
            dragged: false,
            phase: Phase::Ready,
            turn_started: None,
            status_detail: None,
            spinner_tick: 0,
            prewarm: None,
            prewarm_last: None,
            tasks: None,
            todo: None,
            queue: None,
            queue_paused: false,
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
        self.terminal = Some(RawTerminal::open(true)?.with_mouse()?);
        self.dimensions = terminal_size();
        Ok(())
    }

    pub(crate) fn header(&mut self, header: Header) {
        self.header = header.cleaned();
    }
    pub(crate) fn set_palette(&mut self, entries: Vec<Choice>) {
        self.palette = entries;
    }
    pub(crate) fn set_live_commands(&mut self, handler: Option<LiveCommandHandler>) {
        self.live_commands = handler;
    }
    pub(crate) fn set_tasks(&mut self, tasks: Arc<crate::bg_tasks::TaskManager>) {
        self.tasks = Some(tasks);
    }
    pub(crate) fn set_todo(&mut self, todo: Arc<crate::todo::TodoStore>) {
        self.todo = Some(todo);
    }
    pub(crate) fn set_queue(&mut self, queue: Arc<crate::queue::MessageQueue>) {
        self.queue = Some(queue);
    }
    pub(crate) fn set_queue_paused(&mut self, paused: bool) {
        self.queue_paused = paused;
    }
    pub(crate) fn is_queue_paused(&self) -> bool {
        self.queue_paused
    }
    pub(crate) fn set_draft(&mut self, prompt: PromptInput) {
        self.editor.replace_prompt(prompt);
        self.refresh_palette();
    }
    pub(super) fn todo_items(&self) -> Vec<crate::todo::TodoItem> {
        self.todo
            .as_ref()
            .map(|store| store.items())
            .unwrap_or_default()
    }
    pub(super) fn queue_items(&self) -> Vec<crate::queue::QueuedMessage> {
        self.queue
            .as_ref()
            .map(|q| q.snapshot())
            .unwrap_or_default()
    }
    pub(super) fn running_bg_count(&self) -> usize {
        if let Some(tasks) = &self.tasks {
            tasks.running_count()
        } else {
            self.header.bg_tasks
        }
    }
    pub(crate) fn notice(&mut self, text: impl AsRef<str>) {
        self.push(Role::Notice, text.as_ref());
    }
    pub(crate) fn open_modal(
        &mut self,
        title: &str,
        body: String,
        refresh_command: Option<String>,
    ) {
        self.overlay = None;
        self.modal = Some(Modal {
            title: display_line(title),
            body,
            refresh_command,
            scroll: 0,
        });
    }
    pub(crate) fn user(&mut self, text: &str) {
        self.push(Role::User, text);
    }
    pub(crate) fn injected_user(&mut self, text: &str) {
        let mut msg = Message::new(Role::User, text);
        msg.injected = true;
        self.push_message(msg);
        self.scroll = 0;
    }

    pub(crate) fn clear(&mut self) {
        self.clear_view();
        self.editor = Editor::default();
        self.modal = None;
        self.failed_input = None;
        self.saved_draft = None;
        self.pending_input = None;
        self.queue_paused = false;
    }

    pub(crate) fn clear_view(&mut self) {
        self.messages.clear();
        self.history_pager = None;
        self.scroll = 0;
        self.deselect();
    }

    pub(crate) fn restore_history(
        &mut self,
        history: &[Vec<serde_json::Value>],
        pager: Option<HistoryPager>,
    ) {
        self.clear_view();
        if let Some(mut pager) = pager {
            let remaining = pager.total_turns.saturating_sub(pager.loaded_turns);
            let banner = older_history_banner(remaining);
            self.messages.push_back(Message::new(Role::Notice, &banner));
            pager.banner_present = true;
            self.history_pager = Some(pager);
        }
        for msg in turns_to_messages(history) {
            self.push_message(msg);
        }
        self.scroll = 0;
    }

    fn load_older_history_chunk(&mut self) -> bool {
        let Some(pager) = self.history_pager.as_mut() else {
            return false;
        };
        if pager.next_end_offset == 0 {
            self.history_pager = None;
            return false;
        }
        let Ok(page) = crate::session_store::read_turns_before(
            &pager.session_id,
            pager.next_end_offset,
            crate::session_store::UI_CHUNK_TURNS,
            None,
        ) else {
            return false;
        };
        if page.turns.is_empty() {
            if pager.banner_present && !self.messages.is_empty() {
                self.messages.pop_front();
            }
            self.history_pager = None;
            return false;
        }
        let added_turns = page.turns.len();
        let older_messages = turns_to_messages(&page.turns);
        if pager.banner_present && !self.messages.is_empty() {
            self.messages.pop_front();
            pager.banner_present = false;
        }
        for msg in older_messages.into_iter().rev() {
            self.messages.push_front(msg);
        }
        pager.loaded_turns = pager.loaded_turns.saturating_add(added_turns);
        pager.next_end_offset = page.start_offset;
        if page.has_more {
            let remaining = pager.total_turns.saturating_sub(pager.loaded_turns);
            let banner = older_history_banner(remaining);
            self.messages
                .push_front(Message::new(Role::Notice, &banner));
            pager.banner_present = true;
        } else {
            self.history_pager = None;
        }
        self.deselect();
        true
    }

    fn push_message(&mut self, message: Message) {
        self.messages.push_back(message);
        if self.history_pager.is_none() && self.messages.len() > MAX_MESSAGES {
            self.messages.pop_front();
            self.deselect();
        }
    }

    pub(crate) fn read(&mut self) -> io::Result<Option<PromptInput>> {
        render::draw(self)?;
        loop {
            if self.modal.is_none() {
                if let Some(line) = self.pending_input.take() {
                    return Ok(Some(line));
                }
                if !self.queue_paused {
                    if let Some(next) = self.queue.as_ref().and_then(|q| q.pop_front()) {
                        return Ok(Some(next.input));
                    }
                }
            }
            if let Some(slot) = &self.prewarm {
                let current = slot.lock().ok().and_then(|g| g.clone());
                let changed = current != self.prewarm_last;
                if current.is_none() {
                    self.prewarm = None;
                }
                if changed {
                    self.prewarm_last = current;
                    render::draw(self)?;
                }
            }
            if self.prewarm.is_some() && !input::poll(SPINNER_INTERVAL)? {
                self.spinner_tick = self.spinner_tick.wrapping_add(1);
                render::draw(self)?;
                continue;
            }
            if self.prewarm.is_none()
                && self.running_bg_count() > 0
                && !input::poll(Duration::from_millis(750))?
            {
                render::draw(self)?;
                continue;
            }
            match input::read()? {
                Event::Resize(cols, rows) => self.resize(cols, rows),
                Event::Paste(text) => self.paste(&text),
                Event::Key(key) if active(key) => {
                    let deselected = self.selection.take().is_some();
                    match self.key(key, false) {
                        KeyResult::Exit => return Ok(None),
                        KeyResult::Submit(line) => return Ok(Some(line)),
                        KeyResult::Ignore if !deselected => continue,
                        KeyResult::Ignore | KeyResult::Redraw => {}
                        KeyResult::Reasoning => self.toggle_reasoning()?,
                        KeyResult::Activity => self.toggle_activity()?,
                    }
                }
                Event::Mouse(mouse) => {
                    if !self.mouse(mouse)? {
                        continue;
                    }
                }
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
        if choices.is_empty() {
            return Ok(None);
        }
        self.overlay = Some(Menu {
            title: display_line(title),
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
            match input::read()? {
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
            let mut approver = |request: &ApprovalRequest| {
                let (reply, answer) = mpsc::channel();
                sender
                    .send(TurnChunk::Approval(request.clone(), reply))
                    .map_err(|_| io::ErrorKind::BrokenPipe)?;
                Ok(answer.recv().map_err(|_| io::ErrorKind::BrokenPipe)?)
            };
            let result =
                work(&mut TurnOutput::observe(number, &mut observer).with_approver(&mut approver));
            (start.elapsed(), result)
        })
    }

    /// Esc stops the turn, like Ctrl+C.
    fn ask_approval(
        &mut self,
        request: &ApprovalRequest,
        cancel: &AtomicBool,
    ) -> io::Result<Decision> {
        self.modal = None;
        if request.is_computer_access() {
            let choices = [
                Choice::new(
                    "Allow for this chat",
                    "Grant these app permissions until /new or TurnQ exits",
                ),
                Choice::new("Decline", "Stop without controlling these apps"),
            ];
            return Ok(match self.select(&request.question(), &choices, 0)? {
                Some(0) => Decision::AllowForChat,
                Some(_) => Decision::Decline,
                None => {
                    cancel.store(true, Ordering::Relaxed);
                    self.phase = Phase::Cancelling;
                    Decision::Decline
                }
            });
        }
        let choices = [
            Choice::new("Allow", "Run it this time"),
            Choice::new(
                "Allow for this chat",
                format!("Do not ask again about {} until TurnQ exits", request.tool),
            ),
            Choice::new(
                format!("Always allow {}", request.server),
                "Run all its tools without asking: approval = \"auto\" in config.toml",
            ),
            Choice::new("Decline", "Tell the model no"),
        ];
        Ok(match self.select(&request.question(), &choices, 0)? {
            Some(0) => Decision::Allow,
            Some(1) => Decision::AllowForChat,
            Some(2) => Decision::AllowServer,
            Some(_) => Decision::Decline,
            None => {
                cancel.store(true, Ordering::Relaxed);
                self.phase = Phase::Cancelling;
                Decision::Decline
            }
        })
    }

    pub(crate) fn finish_response(&mut self, elapsed: Option<Duration>) {
        if let Some(message) = self
            .messages
            .back_mut()
            .filter(|message| message.role == Role::Assistant)
        {
            message.elapsed = elapsed;
            if elapsed.is_none() && message.is_empty() {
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
                            Ok(TurnChunk::Approval(request, reply)) => {
                                let _ = reply.send(self.ask_approval(&request, cancel)?);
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
                    if input::poll(FRAME_INTERVAL)? {
                        match input::read()? {
                            Event::Resize(cols, rows) => self.resize(cols, rows),
                            Event::Paste(text) => self.paste(&text),
                            Event::Mouse(mouse) => {
                                if !self.mouse(mouse)? {
                                    continue;
                                }
                            }
                            Event::Key(key) if active(key) => {
                                self.selection = None;
                                if key.code == KeyCode::Char('c') && control(key) {
                                    cancel.store(true, Ordering::Relaxed);
                                    self.phase = Phase::Cancelling;
                                    if let Some(line) = self
                                        .pending_input
                                        .take()
                                        .filter(|_| self.editor.text().is_empty())
                                    {
                                        self.editor.replace_prompt(line);
                                        self.refresh_palette();
                                    } else if let Some(queue) = &self.queue {
                                        if queue.len() == 1 && self.editor.text().is_empty() {
                                            if let Some(item) = queue.pop_back() {
                                                self.editor.replace_prompt(item.input);
                                                self.refresh_palette();
                                            }
                                        } else if !queue.is_empty() {
                                            self.queue_paused = true;
                                        }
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
        // A finished reply folds its reasoning away, which moves the rows under a
        // highlight that was already copied.
        let last = self.messages.len().saturating_sub(1);
        if self.drag.is_none()
            && self
                .selection
                .is_some_and(|picked| picked.anchor.message.max(picked.head.message) >= last)
        {
            self.selection = None;
        }
        result
    }

    fn push(&mut self, role: Role, text: &str) {
        self.messages.push_back(Message::new(role, text));
        if self.messages.len() > MAX_MESSAGES {
            self.messages.pop_front();
            self.deselect();
        }
        self.scroll = 0;
    }

    fn deselect(&mut self) {
        self.selection = None;
        self.drag = None;
        self.input_drag = None;
        self.input_copied = false;
        self.dragged = false;
    }

    /// Handles the wheel and the left button. Returns whether the screen changed.
    fn mouse(&mut self, mouse: MouseEvent) -> io::Result<bool> {
        if self.modal.is_some() {
            return Ok(match mouse.kind {
                MouseEventKind::ScrollUp => {
                    self.scroll_modal(true, WHEEL_ROWS);
                    true
                }
                MouseEventKind::ScrollDown => {
                    self.scroll_modal(false, WHEEL_ROWS);
                    true
                }
                _ => false,
            });
        }
        let row = usize::from(mouse.row);
        match mouse.kind {
            MouseEventKind::ScrollUp => self.scroll_rows(true, WHEEL_ROWS),
            MouseEventKind::ScrollDown => self.scroll_rows(false, WHEEL_ROWS),
            MouseEventKind::Down(MouseButton::Left) => {
                self.selection = None;
                self.drag = None;
                self.input_drag = None;
                self.input_copied = false;
                self.dragged = false;
                if let Some(area) = render::composer_area(self) {
                    if area.rows.contains(&row) {
                        if let Some(pos) = render::composer_byte_at(self, mouse.column, mouse.row) {
                            let extend = mouse.modifiers.contains(KeyModifiers::SHIFT);
                            self.editor.set_cursor(pos, extend);
                            self.input_drag = Some(self.editor.anchor_or_cursor());
                        }
                        return Ok(true);
                    }
                }
                self.editor.clear_selection();
                self.drag = render::body(self)
                    .filter(|body| body.rows.contains(&row))
                    .and_then(|_| self.spot(mouse.column, mouse.row));
                return Ok(true);
            }
            MouseEventKind::Drag(MouseButton::Left) if self.input_drag.is_some() => {
                self.dragged = true;
                if let Some(pos) = render::composer_byte_at(self, mouse.column, mouse.row) {
                    self.editor.set_cursor(pos, true);
                }
                return Ok(true);
            }
            MouseEventKind::Up(MouseButton::Left) if self.input_drag.is_some() => {
                self.input_drag = None;
                let was_drag = std::mem::take(&mut self.dragged);
                if was_drag {
                    if let Some(text) = self.editor.selected_text() {
                        clipboard::copy(text)?;
                        self.input_copied = true;
                    }
                }
                return Ok(true);
            }
            MouseEventKind::Drag(MouseButton::Left) if self.drag.is_some() => {
                self.dragged = true;
                // Past an edge of the conversation a drag scrolls it by a row.
                match render::body(self) {
                    Some(body) if row < body.rows.start => self.scroll_rows(true, 1),
                    Some(body) if row >= body.rows.end => self.scroll_rows(false, 1),
                    _ => {}
                }
            }
            MouseEventKind::Up(MouseButton::Left) if self.drag.is_some() => {
                self.drag = None;
                let was_click = !std::mem::take(&mut self.dragged);
                if was_click && self.click_activity(mouse.row) {
                    self.selection = None;
                    return Ok(true);
                }
                match self.selected_text() {
                    Some(text) => clipboard::copy(&text)?,
                    None => self.selection = None,
                }
                return Ok(true);
            }
            _ => return Ok(false),
        }
        // The wheel can turn while the button is held, so both move the far end.
        if let Some(anchor) = self.drag {
            if let Some(head) = self.spot(mouse.column, mouse.row) {
                self.selection = Some(Selection { anchor, head });
            }
        }
        Ok(true)
    }

    /// Toggles the tool call group or individual tool call under a clicked screen row.
    fn click_activity(&mut self, screen_row: u16) -> bool {
        let Some(body) = render::body(self) else {
            return false;
        };
        let row = usize::from(screen_row);
        if !body.rows.contains(&row) {
            return false;
        }
        let visible_idx = row - body.rows.start;
        let lines = self.visible(body.width, body.rows.len());
        let Some(line) = lines.get(visible_idx) else {
            return false;
        };
        let (Some((msg_idx, _)), Some(action)) = (line.origin, line.action) else {
            return false;
        };
        let Some(message) = self.messages.get_mut(msg_idx) else {
            return false;
        };
        match action {
            ActivityTarget::Group => {
                message.toggle_activity();
            }
            ActivityTarget::Item(item_idx) => {
                if message.toggle_activity_item(item_idx).is_none() {
                    return false;
                }
            }
        }
        self.clamp_scroll();
        true
    }

    fn clamp_scroll(&mut self) {
        let Some(body) = render::body(self) else {
            return;
        };
        let total = self.transcript(body.width).len();
        self.scroll = self.scroll.min(total.saturating_sub(body.rows.len()));
    }

    fn scroll_rows(&mut self, up: bool, rows: usize) {
        let Some(body) = render::body(self) else {
            return;
        };
        if up {
            self.scroll = self.scroll.saturating_add(rows);
            let total = self.transcript(body.width).len();
            let max_scroll = total.saturating_sub(body.rows.len());
            if self.scroll >= max_scroll && self.history_pager.is_some() {
                self.load_older_history_chunk();
            }
        }
        // Page Up can leave the offset past the first row.
        let total = self.transcript(body.width).len();
        self.scroll = self.scroll.min(total.saturating_sub(body.rows.len()));
        if !up {
            self.scroll = self.scroll.saturating_sub(rows);
        }
    }

    /// The cell of the conversation at a screen position. A position outside its
    /// rows counts as the nearest of them.
    fn spot(&self, column: u16, row: u16) -> Option<Spot> {
        let body = render::body(self)?;
        let lines = self.visible(body.width, body.rows.len());
        let row = usize::from(row).clamp(body.rows.start, body.rows.end - 1) - body.rows.start;
        let column = usize::from(column).saturating_sub(body.left);
        let at = |line: &Line, column| {
            line.origin.map(|(message, row)| Spot {
                message,
                row,
                column,
            })
        };
        // Between two messages: the start of what follows, else the end of what
        // came before.
        lines
            .get(row)
            .and_then(|line| at(line, column))
            .or_else(|| lines.iter().skip(row).find_map(|line| at(line, 0)))
            .or_else(|| {
                let mut above = lines.iter().take(row).rev();
                above.find_map(|line| at(line, usize::MAX))
            })
    }

    /// The bytes of a row that the selection covers. The cells at both of its
    /// ends are part of it.
    fn selected(&self, line: &Line) -> Option<Range<usize>> {
        let Selection { anchor, head } = self.selection?;
        let (first, last) = (anchor.min(head), anchor.max(head));
        let origin = line.origin?;
        let text = line.text_start()?;
        if origin < (first.message, first.row) || origin > (last.message, last.row) {
            return None;
        }
        let from = if origin == (first.message, first.row) {
            first.column
        } else {
            0
        };
        let to = if origin == (last.message, last.row) {
            last.column.saturating_add(1)
        } else {
            usize::MAX
        };
        let start = render::byte_at(&line.left, from).max(text);
        Some(start..render::byte_at(&line.left, to).max(start))
    }

    /// The selected text without the gutter, the bars and the insets of panels.
    fn selected_text(&self) -> Option<String> {
        let Selection { anchor, head } = self.selection?;
        let (first, last) = (
            anchor.message.min(head.message),
            anchor.message.max(head.message),
        );
        let width = render::frame_width(self.dimensions.0);
        let mut rows = Vec::new();
        for (index, message) in self.messages.iter().enumerate().take(last + 1).skip(first) {
            let lines = message.lines_with_mode(width, self.is_live(index), &self.glyphs);
            for (row, mut line) in lines.into_iter().enumerate() {
                line.origin = Some((index, row));
                if let Some(bytes) = self.selected(&line) {
                    rows.push(line.left[bytes].trim_end().to_owned());
                }
            }
            rows.push(String::new());
        }
        let text = rows.join("\n");
        let text = text.trim_matches('\n');
        (!text.is_empty()).then(|| text.to_owned())
    }

    /// The reply that is being written now.
    fn is_live(&self, index: usize) -> bool {
        index + 1 == self.messages.len()
            && self.messages[index].role == Role::Assistant
            && self.phase != Phase::Ready
    }

    fn delta(&mut self, chunk: TurnChunk) {
        let message = self.messages.back_mut();
        let (phase, force_phase) = match (chunk, message) {
            (TurnChunk::UserInjected(texts), _) => {
                let had_empty_tail = self
                    .messages
                    .back()
                    .is_some_and(|m| m.role == Role::Assistant && m.is_empty());
                if had_empty_tail {
                    self.messages.pop_back();
                }
                for text in texts {
                    self.injected_user(&text);
                }
                self.push(Role::Assistant, "");
                self.status_detail = Some("Applying your queued message".to_owned());
                if self.phase != Phase::Cancelling {
                    self.phase = Phase::Thinking;
                }
                return;
            }
            (TurnChunk::GoalUpdated(update), _) => {
                let objective = update
                    .objective
                    .or_else(|| self.header.goal.as_ref().map(|g| g.objective.clone()))
                    .unwrap_or_default();
                let status = update
                    .status
                    .or_else(|| self.header.goal.as_ref().map(|g| g.status.clone()))
                    .unwrap_or_else(|| "running".to_owned());
                self.header.goal = Some(
                    GoalBanner {
                        objective,
                        status,
                        done: update.done,
                        total: update.total,
                        current_step: update.current_step,
                    }
                    .cleaned(),
                );
                return;
            }
            (TurnChunk::Status(text), _) => {
                let clean = display_line(&text);
                let is_tool_prep = clean.starts_with("Calling ");
                self.status_detail = Some(clean);
                if is_tool_prep && self.phase != Phase::Cancelling {
                    self.phase = Phase::Working;
                }
                return;
            }
            (
                TurnChunk::ToolStarted {
                    name,
                    detail,
                    arguments,
                },
                Some(reply),
            ) => {
                reply.start_tool(&name, detail.as_deref(), arguments.as_deref());
                let label = match detail {
                    Some(d) => format!("Running {name} {d}"),
                    None => format!("Running {name}"),
                };
                self.status_detail = Some(display_line(&label));
                (Phase::Working, true)
            }
            (
                TurnChunk::ToolCompleted {
                    name,
                    detail,
                    ok,
                    duration_ms,
                    summary,
                    output,
                },
                Some(reply),
            ) => {
                reply.complete_tool(
                    &name,
                    detail.as_deref(),
                    ok,
                    duration_ms,
                    summary.as_deref(),
                    output.as_deref(),
                );
                self.status_detail = None;
                (Phase::Thinking, true)
            }
            (TurnChunk::Text(text), Some(reply)) => {
                reply.append(&text);
                self.status_detail = None;
                (Phase::Streaming, true)
            }
            (TurnChunk::Reasoning(text), Some(reply)) => {
                reply.append_reasoning(&text);
                self.status_detail = None;
                (Phase::Reasoning, true)
            }
            _ => return,
        };
        if self.phase != Phase::Cancelling && (force_phase || self.phase != Phase::Streaming) {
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
                self.notice(
                    "No reply in this conversation has reasoning. Turn thinking on with /think on.",
                );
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
        let width = render::frame_width(self.dimensions.0);
        self.scroll = self
            .messages
            .iter()
            .skip(index + 1)
            .map(|message| message.lines_with_mode(width, false, &self.glyphs).len() + 1)
            .sum();
        Ok(())
    }

    pub(crate) fn toggle_activity(&mut self) -> io::Result<()> {
        let responses: Vec<_> = self
            .messages
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, message)| message.has_activity())
            .map(|(index, message)| {
                let count = message.activity_count();
                let noun = if count == 1 { "tool" } else { "tools" };
                let action = if message.activity_expanded {
                    "Inspect / collapse"
                } else {
                    "Expand"
                };
                (
                    index,
                    Choice::new(message.preview(), format!("{count} {noun} · {action}")),
                )
            })
            .collect();
        let index = match responses.as_slice() {
            [] => {
                self.notice("No reply in this conversation has tool calls.");
                return Ok(());
            }
            [(index, _)] => *index,
            _ => {
                let choices: Vec<_> = responses.iter().map(|(_, choice)| choice.clone()).collect();
                let Some(selected) = self.select("Tool calls", &choices, 0)? else {
                    return Ok(());
                };
                responses[selected].0
            }
        };
        self.interact_activity(index)
    }

    fn interact_activity(&mut self, index: usize) -> io::Result<()> {
        if !self.messages[index].activity_expanded {
            self.messages[index].activity_expanded = true;
            self.scroll_to_activity(index, ActivityTarget::Group);
            return Ok(());
        }
        let count = self.messages[index].activity_count();
        let noun = if count == 1 { "tool" } else { "tools" };
        let mut choices = vec![Choice::new(
            "Collapse tool calls",
            format!("Fold {count} {noun} into one line"),
        )];
        for item in self.messages[index].activity_items() {
            let toggle = if item.expanded {
                "Hide full call"
            } else {
                "View full call"
            };
            let detail = match item.meta_text() {
                Some(meta) => format!("{meta} · {toggle}"),
                None if !item.done => format!("running · {toggle}"),
                None => toggle.to_owned(),
            };
            choices.push(Choice::new(item.picker_label(&self.glyphs), detail));
        }
        let Some(selected) = self.select("Tool calls", &choices, 0)? else {
            return Ok(());
        };
        if selected == 0 {
            self.messages[index].activity_expanded = false;
            self.clamp_scroll();
        } else {
            let item_idx = selected - 1;
            self.messages[index].toggle_activity_item(item_idx);
            self.scroll_to_activity(index, ActivityTarget::Item(item_idx));
        }
        Ok(())
    }

    fn toggle_live_activity(&mut self) {
        if let Some(message) = self
            .messages
            .iter_mut()
            .rev()
            .find(|message| message.has_activity())
        {
            message.toggle_activity();
            self.clamp_scroll();
        }
    }

    fn toggle_live_reasoning(&mut self) {
        if let Some(message) = self
            .messages
            .iter_mut()
            .rev()
            .find(|message| message.has_reasoning())
        {
            message.expanded = !message.expanded;
            self.clamp_scroll();
        }
    }

    fn scroll_modal(&mut self, up: bool, rows: usize) {
        let Some((total, viewport)) = render::modal_bounds(self) else {
            return;
        };
        let max_scroll = total.saturating_sub(viewport);
        if let Some(modal) = self.modal.as_mut() {
            if up {
                modal.scroll = modal.scroll.saturating_sub(rows);
            } else {
                modal.scroll = modal.scroll.saturating_add(rows).min(max_scroll);
            }
        }
    }

    fn run_live_command(&mut self, raw_command: &str, preserve_scroll: bool) -> bool {
        let trimmed = raw_command.trim();
        let Some(stripped) = trimmed.strip_prefix('/') else {
            return false;
        };
        let cmd_word = stripped.split_whitespace().next().unwrap_or("");
        if cmd_word.eq_ignore_ascii_case("activity") && stripped.trim() == cmd_word {
            self.toggle_live_activity();
            return true;
        }
        if cmd_word.eq_ignore_ascii_case("reasoning") && stripped.trim() == cmd_word {
            self.toggle_live_reasoning();
            return true;
        }
        let outcome = self
            .live_commands
            .as_mut()
            .and_then(|handler| handler(trimmed));
        let Some(live) = outcome else {
            return false;
        };
        if let Some(bg) = live.refresh_bg_tasks {
            self.header.bg_tasks = bg;
        }
        let prev_scroll = if preserve_scroll {
            self.modal.as_ref().map_or(0, |m| m.scroll)
        } else {
            0
        };
        self.modal = Some(Modal {
            title: display_line(&live.title),
            body: live.body,
            refresh_command: live.refresh_command,
            scroll: prev_scroll,
        });
        if let Some((total, viewport)) = render::modal_bounds(self) {
            if let Some(modal) = self.modal.as_mut() {
                modal.scroll = modal.scroll.min(total.saturating_sub(viewport));
            }
        }
        true
    }

    fn handle_modal_key(&mut self, key: KeyEvent) -> KeyResult {
        if control(key) && key.code == KeyCode::Char('l') {
            render::invalidate();
            return KeyResult::Redraw;
        }
        let page = render::modal_bounds(self)
            .map(|(_, vp)| vp.saturating_sub(2).max(1))
            .unwrap_or(6);
        match key.code {
            KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q' | 'Q') => {
                self.modal = None;
                KeyResult::Redraw
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.scroll_modal(true, 1);
                KeyResult::Redraw
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.scroll_modal(false, 1);
                KeyResult::Redraw
            }
            KeyCode::PageUp => {
                self.scroll_modal(true, page);
                KeyResult::Redraw
            }
            KeyCode::PageDown => {
                self.scroll_modal(false, page);
                KeyResult::Redraw
            }
            KeyCode::Home | KeyCode::Char('g') => {
                if let Some(modal) = self.modal.as_mut() {
                    modal.scroll = 0;
                }
                KeyResult::Redraw
            }
            KeyCode::End | KeyCode::Char('G') => {
                if let Some((total, viewport)) = render::modal_bounds(self) {
                    if let Some(modal) = self.modal.as_mut() {
                        modal.scroll = total.saturating_sub(viewport);
                    }
                }
                KeyResult::Redraw
            }
            KeyCode::Char('r' | 'R') => {
                let cmd = self.modal.as_ref().and_then(|m| m.refresh_command.clone());
                if let Some(cmd) = cmd {
                    self.run_live_command(&cmd, true);
                    KeyResult::Redraw
                } else {
                    KeyResult::Ignore
                }
            }
            _ => KeyResult::Ignore,
        }
    }

    fn scroll_to_activity(&mut self, index: usize, target: ActivityTarget) {
        let width = render::frame_width(self.dimensions.0);
        let after_lines: usize = self
            .messages
            .iter()
            .skip(index + 1)
            .map(|message| message.lines_with_mode(width, false, &self.glyphs).len() + 1)
            .sum();
        let msg_lines =
            self.messages[index].lines_with_mode(width, self.is_live(index), &self.glyphs);
        let Some(body) = render::body(self) else {
            self.scroll = after_lines;
            return;
        };
        let viewport = body.rows.len().max(1);
        let target_row = msg_lines
            .iter()
            .position(|line| line.action == Some(target))
            .unwrap_or(0);
        let rows_below_target = msg_lines.len().saturating_sub(target_row);
        let from_bottom = after_lines.saturating_add(rows_below_target);
        if from_bottom > viewport {
            self.scroll = from_bottom.saturating_sub(viewport);
        } else {
            self.scroll = after_lines;
        }
        self.clamp_scroll();
    }

    fn resize(&mut self, cols: u16, rows: u16) {
        self.dimensions = nonzero_size(cols, rows);
        self.deselect();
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
        if self.modal.is_some() {
            return None;
        }
        if let Some(menu) = &self.overlay {
            return Some(Overlay {
                title: &menu.title,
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
            choices,
            selected,
        })
    }

    fn refresh_palette(&mut self) {
        self.dismissed = false;
        self.palette_index = 0;
    }

    fn paste(&mut self, text: &str) {
        if text.is_empty() {
            self.paste_clipboard_images_only();
            return;
        }
        if let Some(paths) = images::parse_pasted_image_paths(text) {
            if !self.header.vision {
                self.notice(images::VISION_DISABLED_NOTICE);
                return;
            }
            let mut loaded = Vec::with_capacity(paths.len());
            for path in paths {
                match images::load_file(&path) {
                    Ok(image) => loaded.push(image),
                    Err(error) => self.notice(&error),
                }
            }
            if !loaded.is_empty() {
                self.editor.insert_images(loaded);
                self.refresh_palette();
                return;
            }
        }
        if images::looks_like_image_filename(text) {
            match clipboard::read_images() {
                Ok(found) if !found.is_empty() => {
                    if !self.header.vision {
                        self.notice(images::VISION_DISABLED_NOTICE);
                        return;
                    }
                    self.editor.insert_images(found);
                    self.refresh_palette();
                    return;
                }
                Err(error) => {
                    self.notice(&error);
                    return;
                }
                Ok(_) => {}
            }
        }
        self.editor.paste(text);
        self.refresh_palette();
    }

    fn paste_clipboard_images_only(&mut self) {
        match clipboard::read_images() {
            Ok(found) if !found.is_empty() => {
                if !self.header.vision {
                    self.notice(images::VISION_DISABLED_NOTICE);
                    return;
                }
                self.editor.insert_images(found);
                self.refresh_palette();
            }
            Err(error) => self.notice(&error),
            Ok(_) => {}
        }
    }

    fn paste_from_clipboard(&mut self) {
        match clipboard::read_images() {
            Ok(found) if !found.is_empty() => {
                if !self.header.vision {
                    self.notice(images::VISION_DISABLED_NOTICE);
                    return;
                }
                self.editor.insert_images(found);
                self.refresh_palette();
                return;
            }
            Err(error) => {
                self.notice(&error);
                return;
            }
            Ok(_) => {}
        }
        if let Some(text) = clipboard::read_text() {
            self.paste(&text);
        }
    }

    fn key(&mut self, key: KeyEvent, busy: bool) -> KeyResult {
        self.input_copied = false;
        if self.modal.is_some() {
            return self.handle_modal_key(key);
        }
        if !busy
            && key.code == KeyCode::Up
            && key.modifiers.is_empty()
            && self.editor.text().is_empty()
        {
            if let Some(input) = &self.failed_input {
                self.editor.replace_prompt(input.clone());
                self.refresh_palette();
                self.notice("Message restored. Edit it and press Enter to send it again.");
                return KeyResult::Redraw;
            }
        }
        let control = control(key);
        let super_key = key.modifiers.contains(KeyModifiers::SUPER);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let shifted = key
            .modifiers
            .intersects(KeyModifiers::ALT | KeyModifiers::SHIFT);
        match key.code {
            // Windows terminals keep Ctrl+V for their own paste of text.
            KeyCode::Char('v' | 'V')
                if super_key
                    || control
                    || (cfg!(windows) && key.modifiers.contains(KeyModifiers::ALT)) =>
            {
                self.paste_from_clipboard()
            }
            KeyCode::Char('c' | 'C') if super_key || (control && shift) => {
                if let Some(text) = self.editor.selected_text() {
                    let _ = clipboard::copy(text);
                    self.input_copied = true;
                } else {
                    return KeyResult::Ignore;
                }
            }
            KeyCode::Char('x' | 'X') if super_key || (control && shift) => {
                if let Some(text) = self.editor.cut_selection() {
                    let _ = clipboard::copy(&text);
                    self.input_copied = true;
                    self.refresh_palette();
                } else {
                    return KeyResult::Ignore;
                }
            }
            KeyCode::Char('r') if control && !busy => return KeyResult::Reasoning,
            KeyCode::Char('r') if control && busy => self.toggle_live_reasoning(),
            KeyCode::Char('o') if control && !busy => return KeyResult::Activity,
            KeyCode::Char('o') if control && busy => self.toggle_live_activity(),
            KeyCode::Char('t') if control && !busy => {
                return KeyResult::Submit(PromptInput::text_only("/think"))
            }
            KeyCode::Char('d') if control && !busy && self.editor.text().is_empty() => {
                return KeyResult::Exit
            }
            KeyCode::Char('c') if control => {
                if let Some(text) = self.editor.selected_text() {
                    let _ = clipboard::copy(text);
                    self.editor.clear_selection();
                    self.input_copied = true;
                } else {
                    if self.editor.text().is_empty() {
                        self.notice("Use /exit or Ctrl+D to leave TurnQ.");
                    }
                    self.editor.take_prompt(false);
                    self.saved_draft = None;
                    self.refresh_palette();
                }
            }
            KeyCode::Char('l') if control => render::invalidate(),
            KeyCode::Char('p') if control => {
                if !self.editor.text().starts_with('/') {
                    self.saved_draft = Some(self.editor.take_prompt(false));
                    self.editor.replace("/".to_owned());
                }
                self.refresh_palette();
            }
            KeyCode::Esc => {
                if self.editor.selection().is_some() {
                    self.editor.clear_selection();
                } else {
                    if let Some(draft) = self.saved_draft.take() {
                        self.editor.replace_prompt(draft);
                    }
                    self.dismissed = true;
                }
            }
            KeyCode::PageUp => {
                self.scroll_rows(true, self.dimensions.1.saturating_sub(10).max(3));
            }
            KeyCode::PageDown => {
                self.scroll_rows(false, self.dimensions.1.saturating_sub(10).max(3));
            }
            KeyCode::End if self.scroll > 0 && self.editor.text().is_empty() => self.scroll = 0,
            KeyCode::Enter if !shifted && busy => {
                let is_slash = self
                    .selected_choice()
                    .is_some_and(|c| c.value.trim_start().starts_with('/'))
                    || (self.editor.chip_ranges().is_empty()
                        && self.editor.text().trim_start().starts_with('/'));
                if is_slash {
                    if let KeyResult::Submit(line) = self.submit_input() {
                        if self.run_live_command(&line.text, false) {
                            return KeyResult::Redraw;
                        }
                    }
                    return KeyResult::Redraw;
                }
                if self.phase == Phase::Cancelling {
                    return KeyResult::Ignore;
                }
                return match self.submit_input() {
                    KeyResult::Submit(line) => {
                        if let Some(queue) = &self.queue {
                            queue.push(line);
                            self.queue_paused = false;
                        } else if self.phase == Phase::Working && self.pending_input.is_none() {
                            self.pending_input = Some(line);
                        } else {
                            return KeyResult::Ignore;
                        }
                        KeyResult::Redraw
                    }
                    result => result,
                };
            }
            KeyCode::Enter if !shifted => {
                self.queue_paused = false;
                return self.submit_input();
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

    fn submit_input(&mut self) -> KeyResult {
        let input = if let Some(choice) = self.selected_choice() {
            self.editor.take_prompt(false);
            PromptInput::text_only(choice.value)
        } else {
            if self.editor.text().trim().is_empty() {
                return KeyResult::Ignore;
            }
            self.editor.take_prompt(true)
        };
        if let Some(draft) = self.saved_draft.take() {
            self.editor.replace_prompt(draft);
        }
        self.refresh_palette();
        KeyResult::Submit(input)
    }

    fn selected_choice(&self) -> Option<Choice> {
        self.palette_items()
            .get(self.palette_index)
            .map(|&choice| choice.clone())
    }

    fn spinner(&self) -> &'static str {
        let frames = if self.glyphs.line == "-" {
            ASCII_SPINNER
        } else {
            UNICODE_SPINNER
        };
        frames[self.spinner_tick % frames.len()]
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
        let approx_think_tok = (self.phase == Phase::Reasoning)
            .then(|| {
                self.messages
                    .back()
                    .map(|m| m.reasoning_bytes() / 4)
                    .unwrap_or(0)
            })
            .filter(|&tok| tok >= 16);
        let secs = self
            .turn_started
            .map(|t| t.elapsed().as_secs())
            .filter(|&s| s >= 1 && self.phase != Phase::Streaming);
        let mut label = format!("{base}{}", self.glyphs.ellipsis);
        if let Some(tok) = approx_think_tok {
            label.push_str(&format!(" (~{tok} tok)"));
        }
        if let Some(secs) = secs {
            label.push_str(&format!(" {secs}s"));
        }
        Some(label)
    }

    fn loading_indicator_line(&self, width: usize) -> Option<Line> {
        if self.phase == Phase::Ready || self.phase == Phase::Streaming {
            return None;
        }
        let spinner = self.spinner();
        let label = self.active_stage_label()?;
        let left = format!("  {spinner} {label}");
        let hint = "Ctrl+C to cancel";
        let right =
            (render::width(&left) + render::width(hint) + 3 <= width).then(|| hint.to_owned());
        let tone = match self.phase {
            Phase::Cancelling => Tone::Bad,
            Phase::Thinking | Phase::Reasoning => Tone::Think,
            _ => Tone::Accent,
        };
        let text = 2 + spinner.len() + 1;
        let mut marks = vec![(2..2 + spinner.len(), Mark::Tint(tone))];
        // A short bright run that travels along the label while the model works.
        let cells: Vec<_> = label
            .char_indices()
            .map(|(index, _)| text + index)
            .collect();
        let head = self.spinner_tick % (cells.len() + 8);
        if let Some(&start) = cells.get(head.saturating_sub(2)) {
            let end = cells.get(head + 1).copied().unwrap_or(left.len());
            marks.push((start..end, Mark::Tint(Tone::Body)));
        }
        Some(Line {
            links: Vec::new(),
            marks,
            code: false,
            left,
            right,
            role: Role::Assistant,
            heading: false,
            muted: true,
            origin: None,
            action: None,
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
        for (index, message) in self.messages.iter().enumerate().rev() {
            if !lines.is_empty() {
                lines.push(Line::blank());
            }
            let is_active_turn = self.is_live(index);
            let mut rendered = message.lines_with_mode(width, is_active_turn, &self.glyphs);
            for (row, line) in rendered.iter_mut().enumerate() {
                line.origin = Some((index, row));
            }
            if is_active_turn {
                if let Some(status_line) = self.loading_indicator_line(width) {
                    if rendered
                        .last()
                        .is_some_and(|line| !line.left.trim().is_empty())
                    {
                        rendered.push(Line::blank());
                    }
                    rendered.push(status_line);
                } else if let Some(last) = rendered
                    .last_mut()
                    .filter(|last| render::width(&last.left) < width && !last.heading)
                {
                    let start = last.left.len();
                    last.left.push_str(self.glyphs.caret);
                    last.marks
                        .push((start..last.left.len(), Mark::Tint(Tone::Accent)));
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

    /// The rows of the conversation that fit `height` at the current scroll offset.
    fn visible(&self, width: usize, height: usize) -> Vec<Line> {
        let mut lines = self.transcript(width);
        let bottom = lines
            .len()
            .saturating_sub(self.scroll.min(lines.len().saturating_sub(height)));
        lines.truncate(bottom);
        lines.drain(..bottom.saturating_sub(height));
        lines
    }
}

struct GoalUpdateChunk {
    objective: Option<String>,
    status: Option<String>,
    done: usize,
    total: usize,
    current_step: Option<String>,
}

enum TurnChunk {
    /// The worker waits for the decision on the sender.
    Approval(ApprovalRequest, mpsc::Sender<Decision>),
    UserInjected(Vec<String>),
    GoalUpdated(GoalUpdateChunk),
    Status(String),
    Text(String),
    Reasoning(String),
    ToolStarted {
        name: String,
        detail: Option<String>,
        arguments: Option<String>,
    },
    ToolCompleted {
        name: String,
        detail: Option<String>,
        ok: bool,
        duration_ms: Option<u64>,
        summary: Option<String>,
        output: Option<String>,
    },
}

fn read_tool_payload(value: Option<&serde_json::Value>) -> Option<String> {
    let value = value?;
    match value {
        serde_json::Value::String(text) => {
            let trimmed = text.trim_end();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        serde_json::Value::Null => None,
        other => serde_json::to_string_pretty(other)
            .ok()
            .map(|s| s.trim_end().to_owned())
            .filter(|s| !s.is_empty()),
    }
}

impl TurnChunk {
    fn read(kind: &str, fields: &serde_json::Value) -> Option<Self> {
        if kind == "user.injected" {
            let texts: Vec<String> = fields
                .get("texts")
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            if texts.is_empty() {
                return None;
            }
            return Some(Self::UserInjected(texts));
        }
        if kind == "goal.updated" {
            let done = fields
                .get("done")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as usize;
            let total = fields
                .get("total")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0) as usize;
            let objective = fields
                .get("objective")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let status = fields
                .get("status")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let current_step = fields
                .get("current_step")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            return Some(Self::GoalUpdated(GoalUpdateChunk {
                objective,
                status,
                done,
                total,
                current_step,
            }));
        }
        if kind == "tool.started" {
            let name = fields.get("name")?.as_str()?.trim();
            if name.is_empty() {
                return None;
            }
            let detail = fields
                .get("detail")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let arguments = read_tool_payload(fields.get("arguments"));
            return Some(Self::ToolStarted {
                name: name.to_owned(),
                detail,
                arguments,
            });
        }
        if kind == "tool.completed" {
            let name = fields.get("name")?.as_str()?.trim();
            if name.is_empty() {
                return None;
            }
            let detail = fields
                .get("detail")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let ok = fields.get("ok").and_then(|v| v.as_bool()).unwrap_or(true);
            let duration_ms = fields.get("duration_ms").and_then(|v| v.as_u64());
            let summary = fields
                .get("summary")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let output = read_tool_payload(fields.get("output"));
            return Some(Self::ToolCompleted {
                name: name.to_owned(),
                detail,
                ok,
                duration_ms,
                summary,
                output,
            });
        }
        let text = fields
            .get("text")?
            .as_str()
            .filter(|text| !text.is_empty())?;
        match kind {
            "status.updated" => Some(Self::Status(text.into())),
            "text.delta" => Some(Self::Text(text.into())),
            "reasoning.delta" => Some(Self::Reasoning(text.into())),
            _ => None,
        }
    }
}

enum KeyResult {
    Reasoning,
    Activity,
    Ignore,
    Redraw,
    Submit(PromptInput),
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

fn older_history_banner(remaining_turns: usize) -> String {
    if remaining_turns > 0 {
        let word = if remaining_turns == 1 {
            "turn"
        } else {
            "turns"
        };
        format!("↑ {remaining_turns} earlier {word} in this session · scroll up to load more")
    } else {
        "↑ Earlier turns in this session · scroll up to load more".to_owned()
    }
}

fn turns_to_messages(history: &[Vec<serde_json::Value>]) -> Vec<Message> {
    let mut out = Vec::new();
    for turn in history {
        let mut reply = Message::new(Role::Assistant, "");
        let mut tool_outputs: std::collections::HashMap<&str, &str> =
            std::collections::HashMap::new();
        for msg in turn {
            if msg.get("role").and_then(serde_json::Value::as_str) == Some("tool") {
                if let (Some(id), Some(content)) = (
                    msg.get("tool_call_id").and_then(serde_json::Value::as_str),
                    msg.get("content").and_then(serde_json::Value::as_str),
                ) {
                    tool_outputs.insert(id, content);
                }
            }
        }
        for msg in turn {
            match msg.get("role").and_then(serde_json::Value::as_str) {
                Some("user") => {
                    if images::is_tool_image_message(msg) {
                        continue;
                    }
                    if let Some(content) = msg
                        .get("content")
                        .and_then(images::message_text)
                        .filter(|s| !s.is_empty())
                    {
                        if !reply.is_empty() {
                            out.push(reply);
                            reply = Message::new(Role::Assistant, "");
                        }
                        let (display, injected) = crate::queue::strip_steer_prefix(&content);
                        let mut user_msg = Message::new(Role::User, display);
                        user_msg.injected = injected;
                        out.push(user_msg);
                    }
                }
                Some("assistant") => {
                    if let Some(reasoning) = msg
                        .get("reasoning_content")
                        .and_then(serde_json::Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        reply.append_reasoning(reasoning);
                    }
                    if let Some(calls) = msg.get("tool_calls").and_then(serde_json::Value::as_array)
                    {
                        for call in calls {
                            let name = call["function"]["name"].as_str().unwrap_or("tool");
                            let raw_args = call["function"]["arguments"].as_str();
                            let call_id = call["id"].as_str();
                            let out_text = call_id.and_then(|id| tool_outputs.get(id).copied());
                            let ok = out_text.is_none_or(|o| !o.contains("\"error\""));
                            reply.start_tool(name, None, raw_args);
                            reply.complete_tool(name, None, ok, None, None, out_text);
                        }
                    }
                    if let Some(content) = msg
                        .get("content")
                        .and_then(serde_json::Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        reply.append(content);
                    }
                }
                _ => {}
            }
        }
        if !reply.is_empty() {
            out.push(reply);
        }
    }
    out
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
                model: "kern-27b".into(),
                provider: "llama.cpp".into(),
                adapter: "nextjs16".into(),
                context: ContextUsage {
                    used: 0,
                    limit: 131_072,
                    is_estimate: true,
                },
                thinking: Thinking::Off,
                vision: true,
                computer_control: false,
                yolo: false,
                bg_tasks: 0,
                goal: None,
                speed: None,
                instructions: None,
            },
            messages: VecDeque::new(),
            editor: Editor::default(),
            overlay: None,
            modal: None,
            live_commands: None,
            palette: Vec::new(),
            palette_index: 0,
            dismissed: false,
            saved_draft: None,
            pending_input: None,
            failed_input: None,
            scroll: 0,
            selection: None,
            drag: None,
            input_drag: None,
            input_copied: false,
            dragged: false,
            phase: Phase::Ready,
            turn_started: None,
            status_detail: None,
            spinner_tick: 0,
            prewarm: None,
            prewarm_last: None,
            history_pager: None,
            tasks: None,
            todo: None,
            queue: None,
            queue_paused: false,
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
        assert_eq!(streamed.last().unwrap().left, "  Hi there!▍");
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

    #[test]
    fn renders_live_tool_calls_and_spinner_across_multi_step_turns() {
        let mut chat = test_chat();
        chat.user("Fix auth.ts");
        chat.push(Role::Assistant, "");
        chat.phase = Phase::Thinking;
        chat.turn_started = Some(Instant::now() - Duration::from_secs(4));
        chat.spinner_tick = 1;

        // Step 1: inline planning text arrives -> enters Streaming
        chat.delta(TurnChunk::Text("Checking auth.ts".into()));
        assert_eq!(chat.phase, Phase::Streaming);

        // Model starts streaming a tool call -> reactivates Working spinner!
        let prep = TurnChunk::read(
            "status.updated",
            &serde_json::json!({ "text": "Calling read_file" }),
        )
        .unwrap();
        chat.delta(prep);
        assert_eq!(chat.phase, Phase::Working);
        let prep_lines = chat.transcript(80);
        assert!(prep_lines
            .iter()
            .any(|l| l.left.contains("Calling read_file")));

        // Tool begins executing -> renders collapsed rotating ticker + live spinner below message
        let started = TurnChunk::read(
            "tool.started",
            &serde_json::json!({
                "name": "read_file",
                "detail": "src/auth.ts",
                "arguments": "{\n  \"path\": \"src/auth.ts\"\n}"
            }),
        )
        .unwrap();
        chat.delta(started);
        let mid_lines = chat.transcript(80);
        assert!(mid_lines
            .iter()
            .any(|l| l.left.contains("▸ 1 tool · ○ read_file src/auth.ts …")));
        assert!(mid_lines
            .iter()
            .any(|l| l.left.contains("Running read_file src/auth.ts")));

        // Tool completes -> updates rotating row to checkmark + reactivates Thinking spinner for step 2
        let done = TurnChunk::read(
            "tool.completed",
            &serde_json::json!({
                "name": "read_file",
                "detail": "src/auth.ts",
                "ok": true,
                "duration_ms": 14,
                "summary": "42 lines",
                "output": "1: export function verify() {}"
            }),
        )
        .unwrap();
        chat.delta(done);
        assert_eq!(chat.phase, Phase::Thinking);
        let after_tool = chat.transcript(80);
        assert!(after_tool.iter().any(|l| l
            .left
            .contains("▸ 1 tool · ✓ read_file src/auth.ts (42 lines · 14 ms)")));
        assert!(after_tool.iter().any(|l| l.left.contains("Generating…")));

        // Second tool starts and completes -> rotates the same single line in place
        chat.delta(
            TurnChunk::read(
                "tool.started",
                &serde_json::json!({ "name": "edit_file", "detail": "src/auth.ts" }),
            )
            .unwrap(),
        );
        let second_live = chat.transcript(80);
        assert!(second_live
            .iter()
            .any(|l| l.left.contains("▸ 2 tools · ○ edit_file src/auth.ts …")));
        assert_eq!(second_live.iter().filter(|l| l.action.is_some()).count(), 1);
        chat.delta(
            TurnChunk::read(
                "tool.completed",
                &serde_json::json!({
                    "name": "edit_file",
                    "detail": "src/auth.ts",
                    "ok": true,
                    "duration_ms": 5,
                    "summary": "1 edit"
                }),
            )
            .unwrap(),
        );

        // Step 2 final reply arrives and turn finishes
        chat.delta(TurnChunk::Text("Fixed the condition.".into()));
        chat.phase = Phase::Ready;
        chat.finish_response(Some(Duration::from_secs(5)));
        let final_lines = chat.transcript(80);
        assert!(final_lines.iter().any(|l| l
            .left
            .contains("▸ 2 tools · ✓ edit_file src/auth.ts (1 edit · 5 ms)")));
        assert!(!final_lines.iter().any(|l| l.left.contains("read_file")));
        assert!(final_lines.iter().any(|l| l.left == "  Checking auth.ts"));
        assert!(final_lines
            .iter()
            .any(|l| l.left == "  Fixed the condition."));
    }

    #[test]
    fn renders_live_thinking_stream_during_turn_and_collapses_after_finish() {
        let mut chat = test_chat();
        chat.user("Explain ownership");
        chat.push(Role::Assistant, "");
        chat.phase = Phase::Thinking;
        chat.turn_started = Some(Instant::now() - Duration::from_secs(2));

        chat.delta(TurnChunk::Reasoning(
            "Step 1: inspect borrow checker\nStep 2: write example".into(),
        ));
        assert_eq!(chat.phase, Phase::Reasoning);

        let live = chat.transcript(80);
        assert!(live.iter().any(|l| l.left == "  Thinking"));
        assert!(live
            .iter()
            .any(|l| l.left.contains("Step 1: inspect borrow checker")));
        assert!(live
            .iter()
            .any(|l| l.left.contains("Step 2: write example")));
        assert!(live.iter().any(|l| l.left.contains("Thinking…")));

        // Longer reasoning surfaces a live approximate token counter.
        chat.delta(TurnChunk::Reasoning("reasoning ".repeat(40)));
        let live_long = chat.transcript(80);
        assert!(
            live_long
                .iter()
                .any(|l| l.left.contains("Thinking… (~") && l.left.contains("tok)")),
            "expected live thinking token count"
        );

        // Final answer completes -> reasoning collapses to Ctrl+R toggle cleanly
        chat.delta(TurnChunk::Text("Ownership ensures memory safety.".into()));
        chat.phase = Phase::Ready;
        chat.finish_response(Some(Duration::from_secs(3)));
        let settled = chat.transcript(80);
        let label = settled.iter().find(|l| l.heading).expect("reply label");
        assert_eq!(label.right.as_deref(), Some("Ctrl+R reasoning · 3.00 s"));
        assert!(!settled.iter().any(|l| l.left.contains("Step 1")));
        assert!(settled
            .iter()
            .any(|l| l.left == "  Ownership ensures memory safety."));
    }

    fn mouse(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        }
    }

    #[test]
    fn a_drag_selects_text_without_the_gutter_the_bars_or_the_edges_of_a_code_panel() {
        let (down, drag) = (
            MouseEventKind::Down(MouseButton::Left),
            MouseEventKind::Drag(MouseButton::Left),
        );
        let mut chat = test_chat();
        chat.user("Fix the check");
        chat.push(
            Role::Assistant,
            "Change it:\n```rust\nlet a = 1;\nlet b = 2;\n```\nDone.",
        );
        // 80 columns leave a margin of 2 and the conversation starts on row 4.
        let shown = |chat: &Chat| -> Vec<(String, Option<String>)> {
            chat.visible(76, 15)
                .into_iter()
                .map(|line| {
                    let picked = chat
                        .selected(&line)
                        .map(|bytes| line.left[bytes].to_owned());
                    (line.left, picked)
                })
                .collect()
        };
        let rows: Vec<_> = shown(&chat).into_iter().map(|(row, _)| row).collect();
        assert_eq!(
            rows,
            [
                "▌ Fix the check",
                "",
                "◆ TurnQ",
                "  Change it:",
                "",
                "    rust",
                "    let a = 1;",
                "    let b = 2;",
                "    ",
                "",
                "  Done.",
            ]
        );

        assert!(chat.mouse(mouse(down, 4, 4)).unwrap());
        assert_eq!(chat.selected_text(), None);
        chat.mouse(mouse(drag, 8, 14)).unwrap();
        let everything = "Fix the check\n\nChange it:\n\nlet a = 1;\nlet b = 2;\n\nDone.";
        assert_eq!(chat.selected_text().as_deref(), Some(everything));
        let picked: Vec<_> = shown(&chat).into_iter().map(|(_, picked)| picked).collect();
        let text = |text: &str| Some(text.to_owned());
        assert_eq!(
            picked,
            [
                text("Fix the check"),
                None,
                None,
                text("Change it:"),
                text(""),
                None,
                text("let a = 1;"),
                text("let b = 2;"),
                None,
                text(""),
                text("Done."),
            ]
        );

        // Dragging upwards selects the same cells.
        chat.mouse(mouse(down, 8, 14)).unwrap();
        chat.mouse(mouse(drag, 4, 4)).unwrap();
        assert_eq!(chat.selected_text().as_deref(), Some(everything));

        chat.mouse(mouse(down, 10, 10)).unwrap();
        chat.mouse(mouse(drag, 14, 10)).unwrap();
        assert_eq!(chat.selected_text().as_deref(), Some("a = 1"));

        // The gap under the user's message stands for the start of the reply.
        chat.mouse(mouse(down, 30, 5)).unwrap();
        chat.mouse(mouse(drag, 70, 10)).unwrap();
        assert_eq!(
            chat.selected_text().as_deref(),
            Some("Change it:\n\nlet a = 1;")
        );

        // The inset of the code panel is never part of the text.
        chat.mouse(mouse(down, 2, 10)).unwrap();
        chat.mouse(mouse(drag, 3, 11)).unwrap();
        assert_eq!(chat.selected_text().as_deref(), Some("let a = 1;"));

        // A press outside the conversation starts nothing.
        chat.mouse(mouse(down, 10, 1)).unwrap();
        assert!(!chat.mouse(mouse(drag, 20, 10)).unwrap());
        assert_eq!(chat.selection, None);
    }

    #[test]
    fn the_wheel_and_a_drag_past_an_edge_scroll_and_stop_at_both_ends() {
        let mut chat = test_chat();
        for index in 0..30 {
            chat.notice(format!("note {index}"));
        }
        let turn = |chat: &mut Chat, kind, times| {
            for _ in 0..times {
                chat.mouse(mouse(kind, 10, 10)).unwrap();
            }
            chat.scroll
        };
        assert_eq!(turn(&mut chat, MouseEventKind::ScrollUp, 1), WHEEL_ROWS);
        // 59 rows of notes and gaps, 15 of them on screen.
        assert_eq!(turn(&mut chat, MouseEventKind::ScrollUp, 30), 44);
        chat.scroll = 500;
        assert_eq!(turn(&mut chat, MouseEventKind::ScrollDown, 1), 41);
        assert_eq!(turn(&mut chat, MouseEventKind::ScrollDown, 30), 0);

        // The last row on screen is note 29 and the first is note 22. Each drag
        // above the conversation brings one more row in: a gap, then note 21.
        chat.mouse(mouse(MouseEventKind::Down(MouseButton::Left), 10, 18))
            .unwrap();
        for _ in 0..2 {
            chat.mouse(mouse(MouseEventKind::Drag(MouseButton::Left), 2, 0))
                .unwrap();
        }
        assert_eq!(chat.scroll, 2);
        let text = chat.selected_text().expect("selected notes");
        assert!(
            text.starts_with("note 21\n\nnote 22") && text.ends_with("note 28\n\nnote 29"),
            "{text:?}"
        );
    }

    #[test]
    fn clicking_tool_rows_toggles_group_and_individual_call_while_dragging_still_selects() {
        let down = MouseEventKind::Down(MouseButton::Left);
        let drag = MouseEventKind::Drag(MouseButton::Left);
        let up = MouseEventKind::Up(MouseButton::Left);

        let mut chat = test_chat();
        chat.user("Inspect notes");
        chat.push(Role::Assistant, "");
        chat.delta(
            TurnChunk::read(
                "tool.started",
                &serde_json::json!({
                    "name": "read_file",
                    "detail": "notes.txt",
                    "arguments": "{\n  \"path\": \"notes.txt\"\n}"
                }),
            )
            .unwrap(),
        );
        chat.delta(
            TurnChunk::read(
                "tool.completed",
                &serde_json::json!({
                    "name": "read_file",
                    "detail": "notes.txt",
                    "ok": true,
                    "duration_ms": 9,
                    "summary": "2 lines",
                    "output": "1: hello\n2: world"
                }),
            )
            .unwrap(),
        );
        chat.delta(TurnChunk::Text("All read.".into()));
        chat.phase = Phase::Ready;
        chat.finish_response(Some(Duration::from_millis(200)));

        let body = render::body(&chat).expect("body");
        let find_row = |chat: &Chat, needle: &str| -> u16 {
            let visible = chat.visible(body.width, body.rows.len());
            let idx = visible
                .iter()
                .position(|l| l.left.contains(needle))
                .unwrap_or_else(|| panic!("row containing {needle:?} not found"));
            (body.rows.start + idx) as u16
        };

        // Click the collapsed group line -> expands to Level 1 (list of calls).
        let group_row = find_row(&chat, "▸ 1 tool");
        chat.mouse(mouse(down, 6, group_row)).unwrap();
        chat.mouse(mouse(up, 6, group_row)).unwrap();
        assert!(chat.messages.back().unwrap().activity_expanded);
        assert!(chat
            .transcript(body.width)
            .iter()
            .any(|l| l.left.contains("│ ▸ ✓ read_file notes.txt")));
        assert!(!chat
            .transcript(body.width)
            .iter()
            .any(|l| l.left.contains("1: hello")));

        // Click the tool call row -> expands to Level 2 (args + output).
        let item_row = find_row(&chat, "│ ▸ ✓ read_file notes.txt");
        chat.mouse(mouse(down, 8, item_row)).unwrap();
        chat.mouse(mouse(up, 8, item_row)).unwrap();
        let level2 = chat.transcript(body.width);
        assert!(level2
            .iter()
            .any(|l| l.left.contains("\"path\": \"notes.txt\"")));
        assert!(level2.iter().any(|l| l.left.contains("1: hello")));

        // Dragging on the group header selects text instead of collapsing it.
        let header_row = find_row(&chat, "▾ 1 tool");
        chat.mouse(mouse(down, 4, header_row)).unwrap();
        chat.mouse(mouse(drag, 12, header_row)).unwrap();
        assert!(chat.messages.back().unwrap().activity_expanded);
        assert!(chat.selected_text().is_some());

        // Clicking the group header cleanly collapses back to Level 0.
        chat.mouse(mouse(down, 6, header_row)).unwrap();
        chat.mouse(mouse(up, 6, header_row)).unwrap();
        assert!(!chat.messages.back().unwrap().activity_expanded);
    }

    #[test]
    fn ctrl_o_toggles_live_activity_while_busy_and_dispatches_activity_when_idle() {
        let mut chat = test_chat();
        chat.user("Run checks");
        chat.push(Role::Assistant, "");
        chat.phase = Phase::Working;
        chat.delta(
            TurnChunk::read(
                "tool.started",
                &serde_json::json!({ "name": "read_file", "detail": "a.rs" }),
            )
            .unwrap(),
        );
        let ctrl_o = KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL);
        assert!(!chat.messages.back().unwrap().activity_expanded);
        assert!(matches!(chat.key(ctrl_o, true), KeyResult::Redraw));
        assert!(chat.messages.back().unwrap().activity_expanded);
        assert!(matches!(chat.key(ctrl_o, true), KeyResult::Redraw));
        assert!(!chat.messages.back().unwrap().activity_expanded);

        chat.phase = Phase::Ready;
        assert!(matches!(chat.key(ctrl_o, false), KeyResult::Activity));
    }

    #[test]
    fn pasting_image_paths_inserts_chips_at_cursor_and_deleting_chip_drops_memory() {
        let dir = env::temp_dir().join(format!("turnq-chat-img-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let img1 = dir.join("first.png");
        let img2 = dir.join("second.png");
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        std::fs::write(&img1, png).unwrap();
        std::fs::write(&img2, png).unwrap();

        let mut chat = test_chat();
        chat.paste("Sprawdz mi co jest na ");
        chat.paste(&img1.display().to_string());
        chat.paste(" i ");
        chat.paste(&img2.display().to_string());
        assert_eq!(
            chat.editor.text(),
            "Sprawdz mi co jest na [Image#1] i [Image#2]"
        );
        assert_eq!(chat.editor.image_count(), 2);

        // Move left across [Image#2] and " i ", then delete [Image#1] with Backspace.
        chat.key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE), false);
        for _ in 0..3 {
            chat.key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE), false);
        }
        chat.key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE), false);
        assert_eq!(chat.editor.text(), "Sprawdz mi co jest na  i [Image#2]");
        assert_eq!(chat.editor.image_count(), 1);
        assert!(!chat.editor.has_image(1));
        assert!(chat.editor.has_image(2));

        // Submit carries only the surviving image #2.
        let submitted = match chat.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), false) {
            KeyResult::Submit(input) => input,
            _ => panic!("expected submit"),
        };
        assert_eq!(submitted.text, "Sprawdz mi co jest na  i [Image#2]");
        assert_eq!(submitted.images.len(), 1);
        assert_eq!(submitted.images[0].id, 2);
        assert_eq!(chat.editor.image_count(), 0);

        // Transcript highlights [Image#N] chips in user messages and restores multimodal turns.
        chat.user("Sprawdz mi co jest na [Image#1] i [Image#2]");
        let lines = chat.transcript(80);
        let user_line = lines.iter().find(|l| l.role == Role::User).unwrap();
        assert!(user_line.marks.iter().any(|(r, m)| {
            *m == Mark::Tint(Tone::Gold) && &user_line.left[r.clone()] == "[Image#1]"
        }));
        assert!(user_line.marks.iter().any(|(r, m)| {
            *m == Mark::Tint(Tone::Gold) && &user_line.left[r.clone()] == "[Image#2]"
        }));

        let restored = turns_to_messages(&[vec![submitted.user_message()]]);
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].role, Role::User);
        assert_eq!(restored[0].preview(), "Sprawdz mi co jest na  i [Image#2]");

        // Ctrl+C clears draft and drops attached images; Up restores failed_input with images.
        chat.failed_input = Some(submitted);
        chat.key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE), false);
        assert_eq!(chat.editor.image_count(), 1);
        chat.key(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            false,
        );
        assert_eq!(chat.editor.text(), "");
        assert_eq!(chat.editor.image_count(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pasting_image_when_vision_is_disabled_shows_notice_without_attaching_chip() {
        let dir = env::temp_dir().join(format!("turnq-chat-novis-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("shot.png");
        std::fs::write(&img, b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").unwrap();

        let mut chat = test_chat();
        chat.header.vision = false;
        chat.paste(&img.display().to_string());
        assert_eq!(chat.editor.text(), "");
        assert_eq!(chat.editor.image_count(), 0);
        let notice = chat.messages.back().expect("vision notice");
        assert_eq!(notice.role, Role::Notice);
        assert!(notice
            .preview()
            .contains("Visual recognition is turned off"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mouse_drag_and_keyboard_selection_work_in_input_composer() {
        let mut chat = test_chat();
        chat.paste("hello world");
        let area = render::composer_area(&chat).expect("composer area exists");
        let row = area.rows.start as u16;
        let start_col = (0..chat.dimensions.0 as u16)
            .find(|&col| render::composer_byte_at(&chat, col, row) == Some(1))
            .expect("column for second char")
            .saturating_sub(1);

        let down = MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: start_col,
            row,
            modifiers: KeyModifiers::NONE,
        };
        assert!(chat.mouse(down).unwrap());
        assert_eq!(chat.editor.cursor(), 0);

        let drag = MouseEvent {
            kind: MouseEventKind::Drag(MouseButton::Left),
            column: start_col + 5,
            row,
            modifiers: KeyModifiers::NONE,
        };
        assert!(chat.mouse(drag).unwrap());
        assert_eq!(chat.editor.selected_text(), Some("hello"));

        chat.key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE), false);
        assert_eq!(chat.editor.text(), " world");
        assert_eq!(chat.editor.selection(), None);

        chat.key(
            KeyEvent::new(KeyCode::Char('a'), KeyModifiers::SUPER),
            false,
        );
        assert_eq!(chat.editor.selected_text(), Some(" world"));
        chat.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), false);
        assert_eq!(chat.editor.selection(), None);
        assert_eq!(chat.editor.text(), " world");
    }

    #[test]
    fn live_slash_command_opens_scrollable_refreshable_modal_while_busy() {
        let mut chat = test_chat();
        chat.user("Build feature");
        chat.push(Role::Assistant, "");
        chat.phase = Phase::Thinking;
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter_clone = Arc::clone(&counter);
        chat.set_live_commands(Some(Box::new(move |cmd| {
            let n = counter_clone.fetch_add(1, Ordering::Relaxed) + 1;
            let mut body = format!("Snapshot #{n} for {cmd}\n");
            for i in 1..=30 {
                body.push_str(&format!("  [x] step {i}\n"));
            }
            Some(LiveModal {
                title: "Goal Status (live)".to_owned(),
                body,
                refresh_command: Some("/goal status".to_owned()),
                refresh_bg_tasks: Some(2),
            })
        })));

        // Type /goal status while model is thinking and press Enter.
        chat.paste("/goal status");
        assert!(matches!(
            chat.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), true),
            KeyResult::Redraw
        ));
        assert!(chat.pending_input.is_none());
        assert_eq!(chat.header.bg_tasks, 2);
        assert_eq!(chat.editor.text(), "");
        let modal = chat.modal.as_ref().expect("modal opened");
        assert_eq!(modal.title, "Goal Status (live)");
        assert!(modal.body.contains("Snapshot #1"));
        assert_eq!(modal.scroll, 0);

        // Scroll down with Down / PageDown and wheel.
        chat.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), true);
        assert_eq!(chat.modal.as_ref().unwrap().scroll, 1);
        chat.key(KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE), true);
        let after_pgdn = chat.modal.as_ref().unwrap().scroll;
        assert!(after_pgdn > 1);
        chat.mouse(MouseEvent {
            kind: MouseEventKind::ScrollUp,
            column: 10,
            row: 5,
            modifiers: KeyModifiers::NONE,
        })
        .unwrap();
        assert!(chat.modal.as_ref().unwrap().scroll < after_pgdn);

        // Press 'r' to refresh live content while preserving scroll.
        let scroll_before_refresh = chat.modal.as_ref().unwrap().scroll;
        chat.key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE), true);
        let refreshed = chat.modal.as_ref().expect("modal stays open on refresh");
        assert!(refreshed.body.contains("Snapshot #2"));
        assert_eq!(refreshed.scroll, scroll_before_refresh);

        // Typing letters while modal is open does not leak into composer.
        chat.key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE), true);
        assert_eq!(chat.editor.text(), "");

        // Press Esc to close modal; turn stays active in Thinking phase.
        chat.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), true);
        assert!(chat.modal.is_none());
        assert_eq!(chat.phase, Phase::Thinking);
    }

    #[test]
    fn ctrl_r_and_slash_reasoning_toggle_live_reasoning_while_busy() {
        let mut chat = test_chat();
        chat.user("Explain");
        chat.push(Role::Assistant, "");
        chat.phase = Phase::Reasoning;
        chat.delta(TurnChunk::Reasoning("step 1\nstep 2".into()));

        assert!(!chat.messages.back().unwrap().expanded);
        chat.key(
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
            true,
        );
        assert!(chat.messages.back().unwrap().expanded);

        chat.paste("/reasoning");
        chat.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), true);
        assert!(!chat.messages.back().unwrap().expanded);
        assert!(chat.modal.is_none());
        assert_eq!(chat.editor.text(), "");
    }

    #[test]
    fn active_goal_docks_above_input_and_updates_live() {
        let mut chat = test_chat();
        chat.user("Run goal");
        let body_without_goal = render::body(&chat).expect("body without goal");

        chat.header.goal = Some(GoalBanner {
            objective: "Ship release".into(),
            status: "running".into(),
            done: 0,
            total: 3,
            current_step: Some("Fix keys".into()),
        });
        let body_with_goal = render::body(&chat).expect("body with goal");
        assert_eq!(body_with_goal.rows.start, body_without_goal.rows.start);
        assert_eq!(body_with_goal.rows.end, body_without_goal.rows.end - 2);

        chat.delta(
            TurnChunk::read(
                "goal.updated",
                &serde_json::json!({
                    "done": 2,
                    "total": 3,
                    "status": "running",
                    "current_step": "Run tests"
                }),
            )
            .unwrap(),
        );
        let banner = chat.header.goal.as_ref().expect("goal banner kept");
        assert_eq!(banner.objective, "Ship release");
        assert_eq!(banner.done, 2);
        assert_eq!(banner.total, 3);
        assert_eq!(banner.current_step.as_deref(), Some("Run tests"));
    }

    #[test]
    fn active_plan_docks_above_input_and_collapses_when_completed() {
        let mut chat = test_chat();
        chat.user("Refactor module");
        let body_idle = render::body(&chat).expect("body without plan");

        let store = Arc::new(crate::todo::TodoStore::default());
        store.execute(&serde_json::json!({
            "items": [
                {"id": "1", "title": "Inspect code", "status": "done"},
                {"id": "2", "title": "Edit module", "status": "in_progress"},
                {"id": "3", "title": "Run tests", "status": "pending"}
            ]
        }));
        chat.set_todo(Arc::clone(&store));

        let body_active = render::body(&chat).expect("body with active plan");
        // Header + 3 visible steps = 4 dock rows.
        assert_eq!(body_active.rows.end, body_idle.rows.end - 4);

        // When all items are done, plan collapses to a single compact row.
        store.execute(&serde_json::json!({
            "items": [
                {"id": "1", "title": "Inspect code", "status": "done"},
                {"id": "2", "title": "Edit module", "status": "done"},
                {"id": "3", "title": "Run tests", "status": "done"}
            ]
        }));
        let body_done = render::body(&chat).expect("body with done plan");
        assert_eq!(body_done.rows.end, body_idle.rows.end - 1);
    }

    #[test]
    fn busy_enter_queues_messages_and_user_injected_renders_inline() {
        let mut chat = test_chat();
        let queue = Arc::new(crate::queue::MessageQueue::default());
        chat.set_queue(Arc::clone(&queue));
        chat.user("Start refactor");
        chat.push(Role::Assistant, "");
        chat.phase = Phase::Streaming;

        let body_idle = render::body(&chat).expect("body before queue");
        chat.editor.replace("Use vitest instead".into());
        chat.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), true);
        assert_eq!(chat.editor.text(), "");
        assert_eq!(queue.len(), 1);

        let body_one = render::body(&chat).expect("body with 1 queued");
        assert_eq!(body_one.rows.end, body_idle.rows.end - 2);

        chat.editor.replace("Also update README".into());
        chat.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), true);
        assert_eq!(queue.len(), 2);

        // Simulate in-turn injection event from worker.
        let drained = queue.drain_all();
        let texts: Vec<String> = drained.into_iter().map(|m| m.input.text).collect();
        chat.delta(
            TurnChunk::read(
                "user.injected",
                &serde_json::json!({ "texts": texts, "count": 2 }),
            )
            .unwrap(),
        );
        assert!(queue.is_empty());
        // Last message is a fresh live Assistant message, preceded by the two injected User messages.
        let len = chat.messages.len();
        assert_eq!(chat.messages[len - 1].role, Role::Assistant);
        assert_eq!(chat.messages[len - 2].role, Role::User);
        assert!(chat.messages[len - 2].injected);
        assert_eq!(chat.messages[len - 3].role, Role::User);
        assert!(chat.messages[len - 3].injected);
        let rendered_lines = chat.messages[len - 3].lines(60);
        assert_eq!(rendered_lines[0].right.as_deref(), Some("in-turn"));
    }
}
