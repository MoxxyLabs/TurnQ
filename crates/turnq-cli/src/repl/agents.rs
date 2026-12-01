use super::{Choice, Console, Selection, Session};
use crate::agent_plugin::{self, Operation};
use serde_json::Value;
use std::io;
use std::sync::atomic::AtomicBool;

pub(super) fn command(
    arguments: &str,
    current: &Selection<'_>,
    session: &mut Session,
    console: &mut Console,
    cancel: &AtomicBool,
) -> io::Result<()> {
    if !session.permits("subagent") {
        return console.notice("Managed policy denies subagent operations.");
    }
    if !current.profile.subagents {
        return console.notice("Enable subagents = true in the active profile to delegate tasks.");
    }
    if arguments.trim() == "help" {
        return console.notice(agent_plugin::HELP);
    }
    let profile = match session.project(current.profile) {
        Ok(profile) => profile,
        Err(e) => return console.notice(&e.message),
    };
    let result = console.task(cancel, || {
        let operation = agent_plugin::plan_slash(&profile, arguments, cancel)?;
        session.agent_jobs.execute(
            current,
            session.agent_config.as_ref(),
            operation,
            session.mode,
            session.policy.as_ref(),
            cancel,
        )
    })?;
    let result = match result {
        Ok(value) => value,
        Err(message) => return console.notice(&message),
    };
    let Some(jobs) = result["jobs"].as_array() else {
        return console.notice(&detail(&result));
    };
    if jobs.is_empty() {
        return console
            .notice("No subagents in this conversation. Use /agent spawn TASK to start one.");
    }
    if arguments.trim().is_empty() && matches!(console, Console::Screen(_)) {
        let choices: Vec<_> = jobs
            .iter()
            .map(|job| {
                Choice::new(
                    title(job),
                    format!("{} · {}", field(job, "state"), field(job, "model")),
                )
            })
            .collect();
        if let Some(index) = console.select("Subagents · choose a task to inspect", &choices, 0)? {
            let operation = Operation::Status {
                id: field(&jobs[index], "id").to_owned(),
            };
            match session.agent_jobs.execute(
                current,
                session.agent_config.as_ref(),
                operation,
                session.mode,
                session.policy.as_ref(),
                cancel,
            ) {
                Ok(value) => console.notice(&detail(&value))?,
                Err(message) => console.notice(&message)?,
            }
        }
        return Ok(());
    }
    let rows = jobs.iter().map(heading).collect::<Vec<_>>().join("\n");
    console.notice(&rows)
}

fn field<'a>(job: &'a Value, key: &str) -> &'a str {
    job[key].as_str().unwrap_or_default()
}

fn title(job: &Value) -> String {
    format!("{} · {}", field(job, "id"), field(job, "name"))
}

fn heading(job: &Value) -> String {
    let elapsed = job["elapsed_ms"].as_u64().unwrap_or(0);
    format!(
        "{} · {} · {} / {} ({}) · {}.{:01}s",
        title(job),
        field(job, "state"),
        field(job, "profile"),
        field(job, "model"),
        field(job, "provider"),
        elapsed / 1000,
        elapsed % 1000 / 100
    )
}

fn detail(job: &Value) -> String {
    let mut text = format!("{}\nTask: {}", heading(job), field(job, "task"));
    if let Some(error) = job.get("error").filter(|e| e.is_object()) {
        text.push_str(&format!(
            "\n{} ({})",
            field(error, "message"),
            field(error, "code")
        ));
    }
    if let Some(activity) = job["activity"].as_array() {
        for entry in activity {
            text.push_str(&format!(
                "\n  +{}ms  {}  {}",
                entry["elapsed_ms"].as_u64().unwrap_or(0),
                field(entry, "type"),
                field(entry, "name")
            ));
        }
    }
    let answer = job["output"]
        .as_str()
        .unwrap_or_else(|| field(job, "preview"));
    if !answer.is_empty() {
        text.push_str("\n\n");
        text.push_str(answer);
    }
    text
}
