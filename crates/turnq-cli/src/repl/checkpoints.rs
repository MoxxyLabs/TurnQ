use super::*;
use crate::snapshots;
use crate::terminal::MAX_MESSAGES;

pub(super) fn save(
    current: &Selection<'_>,
    session: &Session,
    console: &mut Console,
    name: &str,
) -> io::Result<()> {
    let messages = match console {
        Console::Screen(chat) => chat.saved_messages(),
        Console::Plain { transcript, .. } => transcript.iter().cloned().collect(),
    };
    match snapshots::save(name, current, session, messages) {
        Ok(()) => console.notice(&format!("Saved {name} in this working directory.")),
        Err(error) => console.notice(&error),
    }
}

pub(super) fn resume<'a>(
    config: &'a Config,
    current: &mut Selection<'a>,
    session: &mut Session,
    console: &mut Console,
    name: Option<&str>,
) -> io::Result<CommandResult> {
    let stop = Ok(CommandResult::Continue);
    let name = match name {
        Some(name) => name.to_owned(),
        None => {
            let names = match snapshots::list() {
                Ok(names) => names,
                Err(error) => {
                    console.notice(&error)?;
                    return stop;
                }
            };
            match names.as_slice() {
                [] => {
                    console
                        .notice("No saved sessions in this working directory. Use /save [name].")?;
                    return stop;
                }
                [only] => only.clone(),
                _ => {
                    let choices: Vec<_> = names
                        .iter()
                        .map(|name| Choice::new(name, format!("/resume {name}")))
                        .collect();
                    let Some(index) =
                        console.select("Saved sessions · /resume NAME", &choices, 0)?
                    else {
                        return stop;
                    };
                    names[index].clone()
                }
            }
        }
    };
    let snapshot = match snapshots::load(&name) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            console.notice(&error)?;
            return stop;
        }
    };
    let Some((profile, _)) = config.profiles.get_key_value(&snapshot.profile) else {
        console.notice(&format!("Saved profile {:?} is missing from this configuration. Restore that profile to resume {name}.", snapshot.profile))?;
        return stop;
    };
    let next = match Selection::new(config, profile) {
        Ok(next) => next,
        Err(error) => {
            console.notice(&error)?;
            return stop;
        }
    };
    let changed = !snapshot.same_destination(&next) || next.profile.model != snapshot.model;
    let transfer = next.profile.remote() && changed && !snapshot.history.is_empty();
    let switch_to_remote = next.profile.remote() && !next.profile.same_destination(current.profile);
    if (transfer || switch_to_remote) && !console.tty() {
        let notice = if transfer {
            "Resuming would send saved history to a changed remote destination or model. Open TurnQ in a terminal to confirm the transfer.".to_owned()
        } else {
            format!("Resume would switch to a remote destination. Start TurnQ with --profile {} or confirm in a terminal.", next.name)
        };
        console.notice(&notice)?;
        return stop;
    }
    if console.tty() && (transfer || switch_to_remote || session.history_count() > 0) {
        let detail = if transfer {
            format!("The saved destination or model changed. The next turn sends saved history to {} · model {}.", next.profile.destination(), next.profile.model)
        } else if switch_to_remote {
            format!(
                "Resume {name} and send subsequent turns to {} · model {}?",
                next.profile.destination(),
                next.profile.model
            )
        } else {
            format!(
                "Replace the current conversation with {name} · {}?",
                next.profile.model
            )
        };
        let approved = match console {
            Console::Screen(chat) => {
                chat.select_with_note(
                    "Resume saved session",
                    Some(&detail),
                    &[
                        Choice::new("Resume", "Use the saved conversation"),
                        Choice::new("Cancel", "Keep current conversation"),
                    ],
                    1,
                )? == Some(0)
            }
            Console::Plain { input, ui, .. } => {
                writeln!(ui, "{} Type resume to confirm.", terminal_text(&detail))?;
                ui.flush()?;
                read_line(input)?.as_deref().map(str::trim) == Some("resume")
            }
        };
        if !approved {
            console.notice("Resume cancelled.")?;
            return stop;
        }
    }

    let transcript = snapshot.transcript;
    console.clear()?;
    match console {
        Console::Screen(chat) => chat.restore_transcript(transcript),
        Console::Plain {
            transcript: existing,
            ui,
            ..
        } => {
            for message in &transcript {
                let (role, text) = message.plain_text();
                writeln!(ui, "{role}\n{text}")?;
            }
            *existing = transcript.into();
        }
    }
    if current.backend != next.backend || current.profile.model != next.profile.model {
        session.provider.stop();
    }
    session.restore_history(snapshot.history);
    *current = next;
    console.update(current, session);
    let mut notice = format!(
        "Resumed {name} · {} · model {}.",
        current.name, current.profile.model
    );
    if snapshot.model != current.profile.model {
        notice.push_str(&format!(
            " This profile used model {} at save time.",
            snapshot.model
        ));
    }
    console.notice(&notice)?;
    Ok(CommandResult::ProfileChanged)
}

pub(super) fn push_message(
    transcript: &mut std::collections::VecDeque<SavedMessage>,
    message: SavedMessage,
) {
    if transcript.len() == MAX_MESSAGES {
        transcript.pop_front();
    }
    transcript.push_back(message);
}
