use super::{Console, Selection, Session};
use crate::interaction::{Prompt, Reply};
use crate::{tasklist, terminal, vault, vault_plugin};
use std::io;
use std::sync::atomic::AtomicBool;

pub(super) fn tasks(
    args: &str,
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
    cancel: &AtomicBool,
) -> io::Result<()> {
    if args.is_empty() || args == "list" {
        return console.notice(&tasklist::render(&session.tasklist));
    }
    if args == "help" {
        return console.notice(tasklist::HELP);
    }
    if !session.permits("tasklist") {
        return console.notice("Managed policy denies tasklist changes.");
    }
    let profile = match session.project(current.profile) {
        Ok(p) => p,
        Err(e) => return console.notice(&e.message),
    };
    let result = console.task(cancel, || {
        tasklist::apply(
            &profile,
            &session.tasklist,
            tasklist::parse_slash(args)?,
            cancel,
        )
    })?;
    match result {
        Ok(state) => {
            session.tasklist = state;
            session.tasklist_active = true;
            console.update(current, session);
            match console {
                Console::Plain { .. } => console.notice(&tasklist::render(&session.tasklist)),
                Console::Screen(_) if session.tasklist.is_active() => Ok(()),
                Console::Screen(_) => {
                    console.notice(&session.tasklist.completion_notice().unwrap_or_else(|| {
                        session
                            .tasklist
                            .summary
                            .clone()
                            .unwrap_or_else(|| "Tasks cleared.".into())
                    }))
                }
            }
        }
        Err(e) => console.notice(&e),
    }
}

pub(super) fn vault(
    args: &[&str],
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
    cancel: &AtomicBool,
) -> io::Result<()> {
    match args {
        [] | ["list"] => {
            let entries=session.vault.list(current);
            if entries.is_empty(){return console.notice("No vault references for the current profile.");}
            let lines=entries.iter().map(|e|format!("{}  {}  ({})",e.key,e.reference,if e.provider_auth {"provider authentication"}else{"reference only"})).collect::<Vec<_>>().join("\n");
            console.notice(&lines)
        }
        ["forget", key] => {
            if session.vault.forget(current,key) {console.notice("Vault reference forgotten.")}else{console.notice("No vault entry with that name on this profile.")}
        }
        ["set", key] => {
            if !current.profile.vault || !session.permits("request_secret") || session.policy.as_ref().is_some_and(|p| !p.permits_vault(key)) {
                return console.notice("The active profile or managed policy disables this vault request.");
            }
            if !console.can_prompt() {
                return console.notice("Open an interactive terminal to enter a vault value.");
            }
            let profile=match session.project(current.profile){Ok(p)=>p,Err(e)=>return console.notice(&e.message)};
            let request=match console.task(cancel,|| vault_plugin::plan(&profile,serde_json::json!({"name":key,"reason":"Store a value for this conversation."}),cancel))? {
                Ok(r)=>r,Err(e)=>return console.notice(&e)
            };
            let prompt = Prompt::Secret{destination:vault::purpose(current,key),name:request.name,reason:request.reason};
            match terminal::read_prompt(&prompt)? {
                Reply::Secret(value)=>match session.vault.set(current,key,value) {
                    Ok(reference)=>console.notice(&format!("Stored {key} as {reference}.")),Err(error)=>console.notice(&error)
                },
                Reply::Unavailable=>console.notice("Secure input requires an interactive terminal."),
                _=>console.notice("Vault entry cancelled.")
            }
        }
        _=>console.notice("Use /vault list, /vault set NAME or /vault forget NAME. Enter the value only in the secure field.")
    }
}
