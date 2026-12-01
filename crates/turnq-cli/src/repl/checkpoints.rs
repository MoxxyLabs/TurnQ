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

pub(super) enum ResumeOutcome {
    Resumed,
    Cancelled,
    Unavailable(String),
}

fn choose_saved(console: &mut Console, entries: &[snapshots::Entry]) -> io::Result<Option<usize>> {
    match console {
        Console::Screen(chat) => chat.select_saved_session(entries),
        Console::Plain {
            tty: true,
            input,
            ui,
            ..
        } => linear_picker(input, ui, entries),
        Console::Plain { ui, .. } => {
            if entries.len() == 1 {
                return Ok(Some(0));
            }
            writeln!(ui, "Saved sessions · use /resume NAME")?;
            for entry in entries {
                writeln!(ui, "  /resume {}  {}", entry.name, entry.timestamp())?;
            }
            Ok(None)
        }
    }
}

fn linear_picker(
    input: &mut dyn BufRead,
    ui: &mut dyn Write,
    entries: &[snapshots::Entry],
) -> io::Result<Option<usize>> {
    writeln!(ui, "Saved sessions · newest first")?;
    let mut query = String::new();
    loop {
        let matches: Vec<_> = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| terminal::matches_session_name(&entry.name, &query))
            .collect();
        for (row, (_, entry)) in matches.iter().enumerate() {
            writeln!(ui, "  {}. {}  {}", row + 1, entry.name, entry.timestamp())?;
        }
        if matches.is_empty() {
            writeln!(ui, "No matching sessions. Try another name or /all.")?;
        }
        write!(
            ui,
            "Filter by name, choose a row number, Enter for first match, or /cancel > "
        )?;
        ui.flush()?;
        let Some(line) = read_line(input)? else {
            return Ok(None);
        };
        let text = line.trim();
        match text {
            "/cancel" | "\x1b" => return Ok(None),
            "/all" => query.clear(),
            "" => {
                if let Some((index, _)) = matches.first() {
                    return Ok(Some(*index));
                }
            }
            _ => {
                if let Some(row) = text.parse::<usize>().ok().and_then(|n| n.checked_sub(1)) {
                    if let Some((index, _)) = matches.get(row) {
                        return Ok(Some(*index));
                    }
                }
                // /find also accepts names made entirely of digits.
                query = text
                    .strip_prefix("/find ")
                    .unwrap_or(text)
                    .trim()
                    .to_owned();
            }
        }
    }
}

pub(super) fn resume<'a>(
    config: &'a Config,
    current: &mut Selection<'a>,
    session: &mut Session,
    console: &mut Console,
    name: Option<&str>,
    confirm_remote_start: bool,
) -> io::Result<ResumeOutcome> {
    let name = match name {
        Some(name) => name.to_owned(),
        None => {
            let entries = match snapshots::list() {
                Ok(entries) => entries,
                Err(error) => return Ok(ResumeOutcome::Unavailable(error)),
            };
            if entries.is_empty() {
                return Ok(ResumeOutcome::Unavailable(
                    "No saved sessions in this working directory. Use /save [name].".into(),
                ));
            }
            let Some(index) = choose_saved(console, &entries)? else {
                return Ok(ResumeOutcome::Cancelled);
            };
            entries[index].name.clone()
        }
    };
    let snapshot = match snapshots::load(&name) {
        Ok(snapshot) => snapshot,
        Err(error) => return Ok(ResumeOutcome::Unavailable(error)),
    };
    let Some((profile, _)) = config.profiles.get_key_value(&snapshot.profile) else {
        return Ok(ResumeOutcome::Unavailable(format!("Saved profile {:?} is missing from this configuration. Restore that profile to resume {name}.", snapshot.profile)));
    };
    let next = match Selection::new(config, profile) {
        Ok(next) => next,
        Err(error) => return Ok(ResumeOutcome::Unavailable(error)),
    };
    let policy = match snapshot.mode.load_policy(next.profile) {
        Ok(policy) => policy,
        Err(error) => return Ok(ResumeOutcome::Unavailable(error)),
    };
    let changed = !snapshot.same_destination(&next) || next.profile.model != snapshot.model;
    let transfer = next.profile.remote()
        && changed
        && (!snapshot.history.is_empty() || !snapshot.tasklist.is_empty());
    let switch_to_remote = next.profile.remote()
        && (confirm_remote_start || !next.profile.same_destination(current.profile));
    if (transfer || switch_to_remote) && !console.tty() {
        let notice = if transfer {
            "Resuming would send saved history to a changed remote destination or model. Open TurnQ in a terminal to confirm the transfer.".to_owned()
        } else {
            format!("Resume would switch to a remote destination. Start TurnQ with --profile {} or confirm in a terminal.", next.name)
        };
        return Ok(ResumeOutcome::Unavailable(notice));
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
            return Ok(ResumeOutcome::Cancelled);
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
    session.mode = snapshot.mode;
    session.policy = policy;
    session.tasklist = snapshot.tasklist;
    session.tasklist_active = snapshot.tasklist_active;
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
    Ok(ResumeOutcome::Resumed)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::UNIX_EPOCH;

    fn entries() -> [snapshots::Entry; 2] {
        ["before", "release-plan"].map(|name| snapshots::Entry {
            name: name.into(),
            saved: Some(UNIX_EPOCH),
        })
    }

    #[test]
    fn linear_search_can_recover_from_no_matches_and_select_the_original_entry() {
        let mut input = &b"missing\nRELEASE\n1\n"[..];
        let mut ui = Vec::new();
        assert_eq!(
            linear_picker(&mut input, &mut ui, &entries()).unwrap(),
            Some(1)
        );
        let display = String::from_utf8(ui).unwrap();
        assert!(display.contains("No matching sessions."));
        assert!(display.contains("1. release-plan  1970-01-01 00:00 UTC"));
    }

    #[test]
    fn numeric_name_can_be_filtered_without_selecting_that_row_number() {
        let mut rows = entries();
        rows[1].name = "1".into();
        let mut input = &b"/find 1\n\n"[..];
        assert_eq!(
            linear_picker(&mut input, &mut Vec::new(), &rows).unwrap(),
            Some(1)
        );
    }

    #[test]
    fn linear_search_cancels_without_selecting_a_session() {
        for script in ["release\n/cancel\n", "release\n"] {
            let mut input = script.as_bytes();
            assert!(linear_picker(&mut input, &mut Vec::new(), &entries())
                .unwrap()
                .is_none());
        }
    }
}
