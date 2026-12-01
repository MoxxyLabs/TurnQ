use crate::config::Config;
use crate::events::{terminal_text, OutputMode, TurnOutput};
use crate::provider::Backend;
use crate::session::{discover_tools, Selection, Session};
use crate::{adapter_scale, cancel_token, select_adapter, terminal, CliError};
use std::env;
use std::io::{self, BufRead, IsTerminal, Write};
use std::sync::atomic::Ordering;

const SLASH_COMMANDS: &[&str] = &[
    "/help",
    "/status",
    "/model",
    "/provider",
    "/adapter",
    "/tools",
    "/exit",
];

const SESSION_HELP: &str = "\
/help                        Show these commands\n\
/status                      Show the active profile and context\n\
/model [MODEL]               List or select a model at the same destination\n\
/provider [PROFILE [new]]    List or switch profiles, optionally clear history\n\
/adapter [NAME [SCALE]|off]   List, select or disable a LoRA adapter\n\
/tools                       List read-only tools enabled for model calls\n\
/exit                        End the session\n\
Ctrl+C during generation cancels the turn. Use Tab to complete commands.";

pub(crate) fn run(config: Config, explicit_profile: Option<&str>) -> Result<(), CliError> {
    let name = config
        .initial_profile(explicit_profile)
        .map_err(CliError::usage)?;
    let mut current = Selection::new(&config, name).map_err(CliError::usage)?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut input = stdin.lock();
    let mut out = stdout.lock();
    let tty = stdin.is_terminal() && stdout.is_terminal();
    let picker = terminal::enabled();
    let mut editor = terminal::Input::default();
    let mut ui = io::stderr().lock();
    let color =
        tty && env::var_os("NO_COLOR").is_none() && env::var("TERM").as_deref() != Ok("dumb");
    if current.profile.remote() && explicit_profile.is_none() {
        if !tty {
            return Err(CliError::usage(
                "Specify --profile NAME explicitly to start a remote session with piped input.",
            ));
        }
        writeln!(
            ui,
            "Use remote profile {:?} at {} with model {}? Type yes to continue.",
            current.name,
            terminal_text(&current.profile.destination()),
            terminal_text(&current.profile.model)
        )?;
        if read_line(&mut input)?.as_deref().map(str::trim) != Some("yes") {
            return Ok(());
        }
    }
    let cancel = cancel_token()?;
    let mut session = Session::new();
    if tty {
        let brand = if color {
            "\x1b[1;92mTurnQ\x1b[0m"
        } else {
            "TurnQ"
        };
        writeln!(ui, "{brand}  ·  /help for commands")?;
        show_status(&current, &mut session, &mut ui)?;
    }
    loop {
        cancel.store(false, Ordering::Relaxed);
        let line = if picker {
            let aliases = command_aliases(&config, &current);
            let choices: Vec<_> = SLASH_COMMANDS
                .iter()
                .copied()
                .chain(aliases.iter().map(String::as_str))
                .collect();
            match editor.read_line("turnq ›", &choices) {
                Ok(Some(line)) => line,
                Ok(None) => continue,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                    writeln!(ui, "Use /exit to end the session.")?;
                    continue;
                }
                Err(error) => return Err(error.into()),
            }
        } else {
            if tty {
                write!(ui, "\nturnq › ")?;
                ui.flush()?;
            }
            let Some(line) = read_line(&mut input)? else {
                return Ok(());
            };
            line
        };
        cancel.store(false, Ordering::Relaxed);
        let line = line.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() {
            continue;
        }
        if line.starts_with('/') {
            if command(
                line,
                &config,
                &mut current,
                &mut session,
                &mut input,
                &mut ui,
                tty,
                picker,
            )? {
                return Ok(());
            }
            continue;
        }
        let mode = if stdout.is_terminal() {
            OutputMode::Terminal
        } else {
            OutputMode::Plain
        };
        let mut events = TurnOutput::new(&mut out, mode, session.next_turn());
        let result = session.generate(&current, line, &cancel, &mut events);
        out.write_all(b"\n")?;
        out.flush()?;
        if let Err(error) = result {
            writeln!(ui, "{} ({})", terminal_text(&error.message), error.code)?;
        }
    }
}

fn command_aliases(config: &Config, current: &Selection<'_>) -> Vec<String> {
    let mut aliases = vec!["/adapter off".to_owned()];
    for (name, profile) in &config.profiles {
        aliases.push(format!("/provider {name}"));
        if current.profile.same_destination(profile)
            && !profile.model.chars().any(char::is_whitespace)
        {
            aliases.push(format!("/model {}", profile.model));
        }
    }
    aliases.extend(
        current
            .profile
            .adapters
            .iter()
            .map(|name| format!("/adapter {name}")),
    );
    aliases.retain(|alias| !alias.chars().any(char::is_control));
    aliases.sort_unstable();
    aliases.dedup();
    aliases
}

fn read_line(input: &mut dyn BufRead) -> io::Result<Option<String>> {
    let mut line = String::new();
    loop {
        match input.read_line(&mut line) {
            Ok(0) if line.is_empty() => return Ok(None),
            Ok(_) => return Ok(Some(line)),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

fn command<'a>(
    line: &str,
    config: &'a Config,
    current: &mut Selection<'a>,
    session: &mut Session,
    input: &mut dyn BufRead,
    ui: &mut dyn Write,
    tty: bool,
    picker: bool,
) -> io::Result<bool> {
    let words: Vec<_> = line.split_whitespace().collect();
    match words.as_slice() {
        ["/exit"] => return Ok(true),
        ["/help"] => writeln!(ui, "{SESSION_HELP}")?,
        ["/status"] => show_status(current, session, ui)?,
        ["/model"] if picker => {
            let profiles: Vec<_> = config.profiles.iter().filter(|(_, profile)| current.profile.same_destination(profile)).collect();
            let choices: Vec<_> = profiles.iter().map(|(name, profile)| terminal_text(&format!("{}  [{name}]", profile.model))).collect();
            let initial = profiles.iter().position(|(name, _)| *name == current.name).unwrap_or(0);
            if let Some(index) = choose("Model", &choices, initial)? {
                activate(config, profiles[index].0, current, session, ui)?;
            }
        }
        ["/model"] => {
            writeln!(ui, "Models at this destination")?;
            for (name, profile) in &config.profiles {
                if current.profile.same_destination(profile) {
                    listing(ui, name == current.name, &profile.model, name)?;
                }
            }
            writeln!(ui, "Choose with /model MODEL or /provider PROFILE.")?;
        }
        ["/model", model] => {
            if *model != current.profile.model {
                let mut matching = config.profiles.iter().filter(|(_, profile)| {
                    profile.model == *model && current.profile.same_destination(profile)
                });
                match (matching.next(), matching.next()) {
                    (Some((name, _)), None) => activate(config, name, current, session, ui)?,
                    (Some(_), Some(_)) => writeln!(ui, "Several profiles use that model. Select one with /provider PROFILE.")?,
                    _ => writeln!(ui, "No matching model at this destination. Use /model to list models.")?,
                }
            } else {
                writeln!(ui, "Model {} is already active.", terminal_text(model))?;
            }
        }
        ["/provider"] if picker => {
            let profiles: Vec<_> = config.profiles.iter().collect();
            let choices: Vec<_> = profiles.iter().map(|(name, profile)| terminal_text(&format!("{name}  [{} · {}]", profile.provider.label(), profile.destination()))).collect();
            let initial = profiles.iter().position(|(name, _)| *name == current.name).unwrap_or(0);
            if let Some(index) = choose("Provider profile", &choices, initial)? {
                switch_profile(config, profiles[index].0, current, session, input, ui, tty, false)?;
            }
        }
        ["/provider"] => {
            writeln!(ui, "Configured profiles")?;
            for (name, profile) in &config.profiles {
                listing(ui, name == current.name, name, &format!("{} · {}", profile.provider.label(), profile.destination()))?;
            }
            writeln!(ui, "Choose with /provider PROFILE.")?;
        }
        ["/provider", profile] | ["/provider", profile, "new"] => {
            let clear = words.len() == 3;
            let Some((name, _)) = config.profiles.get_key_value(*profile) else {
                writeln!(ui, "Unknown profile {profile:?}. Use /provider to list profiles.")?;
                return Ok(false);
            };
            switch_profile(config, name, current, session, input, ui, tty, clear)?;
        }
        ["/adapter"] if picker && !current.profile.adapters.is_empty() => {
            let choices: Vec<_> = std::iter::once("off  [base model]".to_owned())
                .chain(current.profile.adapters.iter().map(|alias| terminal_text(&format!("{alias}  [GGUF LoRA]"))))
                .collect();
            let initial = current.adapter.as_ref().and_then(|adapter| current.profile.adapters.iter().position(|name| *name == adapter.alias).map(|pos| pos + 1)).unwrap_or(0);
            match choose("LoRA adapter", &choices, initial)? {
                Some(0) => adapter_off(current, ui)?,
                Some(index) if index != initial => {
                    let name = &current.profile.adapters[index - 1];
                    change_adapter(current, session, name, Ok(1.0), ui)?;
                }
                _ => {}
            }
        }
        ["/adapter"] => {
            writeln!(ui, "LoRA adapters for {}", terminal_text(current.name))?;
            listing(ui, current.adapter.is_none(), "off", "base model")?;
            for alias in &current.profile.adapters {
                let active = current.adapter.as_ref().is_some_and(|adapter| &adapter.alias == alias);
                listing(ui, active, alias, "GGUF LoRA")?;
            }
            if !current.profile.adapters.is_empty() {
                writeln!(ui, "Choose with /adapter NAME [SCALE] or /adapter off.")?;
            }
        }
        ["/adapter", "off"] => adapter_off(current, ui)?,
        ["/adapter", name] | ["/adapter", name, _] => {
            change_adapter(current, session, name, words.get(2).map_or(Ok(1.0), |value| adapter_scale(value)), ui)?;
        }
        ["/tools"] => {
            match discover_tools(current.profile, None) {
                Ok(tools) if tools.is_empty() => writeln!(ui, "No read-only tools are enabled for model calls in this profile. Use turnq tool list --plugin MANIFEST for direct discovery.")?,
                Ok(tools) => {
                    writeln!(ui, "Read-only tools enabled for model calls")?;
                    for (name, tool) in tools { writeln!(ui, "  {}  {}", terminal_text(&name), terminal_text(tool.plugin_id()))?; }
                }
                Err(error) => writeln!(ui, "{} ({})", terminal_text(&error.message), error.code)?,
            }
        }
        _ => writeln!(ui, "Unrecognized command or arguments. Use /help.")?,
    }
    Ok(false)
}

fn choose(prompt: &str, choices: &[String], initial: usize) -> io::Result<Option<usize>> {
    match terminal::select(prompt, choices, initial) {
        Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(None),
        result => result,
    }
}

fn switch_profile<'a>(
    config: &'a Config,
    name: &'a str,
    current: &mut Selection<'a>,
    session: &mut Session,
    input: &mut dyn BufRead,
    ui: &mut dyn Write,
    tty: bool,
    clear: bool,
) -> io::Result<()> {
    if name == current.name && !clear {
        return writeln!(ui, "Profile {name:?} is already active.");
    }
    let next = match Selection::new(config, name) {
        Ok(next) => next,
        Err(message) => return writeln!(ui, "{}", terminal_text(&message)),
    };
    let transfer = if clear {
        Transfer::New
    } else if next.profile.remote() && !next.profile.same_destination(current.profile) {
        confirm_remote(&next, session, input, ui, tty)?
    } else {
        Transfer::Carry
    };
    match transfer {
        Transfer::New => session.clear_history(),
        Transfer::Carry => {}
        Transfer::Cancel => return Ok(()),
    }
    commit_profile(next, current, session, ui)
}

fn adapter_off(current: &mut Selection<'_>, ui: &mut dyn Write) -> io::Result<()> {
    current.adapter = None;
    writeln!(ui, "Adapter off. Using the base model.")
}

fn change_adapter(
    current: &mut Selection<'_>,
    session: &Session,
    name: &str,
    scale: Result<f64, String>,
    ui: &mut dyn Write,
) -> io::Result<()> {
    let result =
        scale.and_then(|scale| select_adapter(current, session, name, scale).map(|()| scale));
    match result {
        Ok(scale) => writeln!(
            ui,
            "Selected adapter {} at scale {scale}.",
            terminal_text(name)
        ),
        Err(message) => writeln!(ui, "{}", terminal_text(&message)),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Transfer {
    New,
    Carry,
    Cancel,
}

fn confirm_remote(
    next: &Selection<'_>,
    session: &Session,
    input: &mut dyn BufRead,
    ui: &mut dyn Write,
    tty: bool,
) -> io::Result<Transfer> {
    if !tty {
        writeln!(ui, "Use /provider {} new to switch with an empty history. Carrying history requires a terminal confirmation.", terminal_text(next.name))?;
        return Ok(Transfer::Cancel);
    }
    writeln!(
        ui,
        "Remote profile {} at {} with model {}",
        terminal_text(next.name),
        terminal_text(&next.profile.destination()),
        terminal_text(&next.profile.model)
    )?;
    writeln!(ui, "Type new for an empty session, carry to send up to {} history messages with the next turn, or cancel.", session.history_count())?;
    ui.flush()?;
    let answer = match read_line(input)?.as_deref().map(str::trim) {
        Some("new") => Transfer::New,
        Some("carry") => Transfer::Carry,
        _ => Transfer::Cancel,
    };
    if answer == Transfer::Cancel {
        writeln!(ui, "Profile switch cancelled.")?;
    }
    Ok(answer)
}

fn activate<'a>(
    config: &'a Config,
    name: &'a str,
    current: &mut Selection<'a>,
    session: &mut Session,
    ui: &mut dyn Write,
) -> io::Result<()> {
    match Selection::new(config, name) {
        Ok(next) => commit_profile(next, current, session, ui),
        Err(message) => writeln!(ui, "{}", terminal_text(&message)),
    }
}

fn commit_profile<'a>(
    mut next: Selection<'a>,
    current: &mut Selection<'a>,
    session: &mut Session,
    ui: &mut dyn Write,
) -> io::Result<()> {
    if next.backend == current.backend && next.profile.model == current.profile.model {
        next.adapter = current.adapter.take();
    } else {
        session.provider.stop();
    }
    *current = next;
    show_status(current, session, ui)
}

fn listing(ui: &mut dyn Write, active: bool, label: &str, detail: &str) -> io::Result<()> {
    writeln!(
        ui,
        " {} {}  [{}]",
        if active { '*' } else { ' ' },
        terminal_text(label),
        terminal_text(detail)
    )
}

fn show_status(
    current: &Selection<'_>,
    session: &mut Session,
    ui: &mut dyn Write,
) -> io::Result<()> {
    let profile = current.profile;
    let location = if profile.remote() { "Remote" } else { "Local" };
    let engine = match &current.backend {
        Backend::Llama { .. } if session.provider.is_ready() => " · running",
        Backend::Llama { .. } => " · starts with the first turn",
        _ => "",
    };
    let adapter = current.adapter.as_ref().map_or_else(
        || "off".into(),
        |adapter| format!("{} @ {}", terminal_text(&adapter.alias), adapter.scale),
    );
    writeln!(
        ui,
        "{location} · {} ({})",
        terminal_text(current.name),
        profile.provider.label()
    )?;
    writeln!(ui, "  Model   {}", terminal_text(&profile.model))?;
    writeln!(
        ui,
        "  Source  {}{engine}",
        terminal_text(&profile.destination())
    )?;
    writeln!(ui, "  LoRA    {adapter}")?;
    writeln!(
        ui,
        "  Context {} tokens · {} history messages",
        profile.context_tokens(),
        session.history_count()
    )
}
