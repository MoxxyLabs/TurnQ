//! `turnq mcp`: add, list, check and remove MCP servers in config.toml.
use super::{approximate_tokens, tool_count, valid_name, ApprovalMode, Mcp, Report, Status};
use crate::config::{self, Config};
use crate::config_store::{self, ensure_table};
use crate::events::terminal_text;
use crate::{cli_help, CliError};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::PathBuf;
use toml_edit::{value, Array, InlineTable, Item, Table};

#[derive(Default)]
struct Options {
    config: Option<PathBuf>,
    json: bool,
    env: Vec<(String, String)>,
    url: Option<String>,
    bearer_token_env_var: Option<String>,
    headers: Vec<(String, String)>,
    client_id: Option<String>,
    client_secret_env_var: Option<String>,
    callback_port: Option<u16>,
    approval: Option<ApprovalMode>,
    description: Option<String>,
    eager: bool,
    positionals: Vec<String>,
}

pub(crate) fn run(raw: &[&str]) -> Result<(), CliError> {
    let Some(options) = parse(raw)? else {
        println!("{}", cli_help::command_help("mcp").expect("mcp help"));
        return Ok(());
    };
    let words: Vec<_> = options.positionals.iter().map(String::as_str).collect();
    let adding = matches!(words.first(), Some(&"add"));
    if !adding
        && (!options.env.is_empty()
            || options.url.is_some()
            || options.bearer_token_env_var.is_some()
            || !options.headers.is_empty()
            || options.client_id.is_some()
            || options.client_secret_env_var.is_some()
            || options.callback_port.is_some()
            || options.approval.is_some()
            || options.description.is_some()
            || options.eager)
    {
        return Err(CliError::usage(
            "--env, --url, --bearer-token-env-var, --header, --client-id, --client-secret-env-var, --callback-port, --approval, --description and --eager belong to turnq mcp add.",
        ));
    }
    match words.as_slice() {
        [] | ["list"] => list(&options),
        ["get", name] => get(&options, name),
        ["add", name, command @ ..] => add(&options, name, command),
        ["remove" | "rm", name] => remove(&options, name),
        ["login", name] => login(&load(&options)?, name),
        ["logout", name] => logout(name),
        _ => Err(CliError::usage(
            "Use turnq mcp [list | get NAME | add NAME ... | login NAME | logout NAME | remove NAME]. turnq mcp --help shows the options.",
        )),
    }
}

/// `None` when help was asked for.
fn parse(raw: &[&str]) -> Result<Option<Options>, CliError> {
    if raw.iter().any(|arg| arg.contains('\0')) {
        return Err(CliError::usage("Arguments must be UTF-8."));
    }
    let mut options = Options::default();
    let mut raw = raw.iter().copied();
    while let Some(arg) = raw.next() {
        let mut value = |option: &str| {
            raw.next()
                .map(str::to_owned)
                .ok_or_else(|| CliError::usage(format!("{option} requires a value.")))
        };
        match arg {
            "--" => {
                options.positionals.extend(raw.by_ref().map(str::to_owned));
                break;
            }
            "-h" | "--help" => return Ok(None),
            "--config" if options.config.is_none() => {
                options.config = Some(value(arg)?.into());
            }
            "--json" if !options.json => options.json = true,
            "-e" | "--env" => {
                let pair = value(arg)?;
                let (key, val) = pair
                    .split_once('=')
                    .filter(|(key, _)| !key.is_empty())
                    .ok_or_else(|| CliError::usage("--env takes KEY=VALUE."))?;
                options.env.push((key.to_owned(), val.to_owned()));
            }
            "--url" if options.url.is_none() => options.url = Some(value(arg)?),
            "--bearer-token-env-var" if options.bearer_token_env_var.is_none() => {
                options.bearer_token_env_var = Some(value(arg)?);
            }
            "--client-id" if options.client_id.is_none() => {
                options.client_id = Some(value(arg)?);
            }
            "--client-secret-env-var" if options.client_secret_env_var.is_none() => {
                options.client_secret_env_var = Some(value(arg)?);
            }
            "--callback-port" if options.callback_port.is_none() => {
                let port = value(arg)?;
                options.callback_port = Some(
                    port.parse()
                        .ok()
                        .filter(|port| *port != 0)
                        .ok_or_else(|| CliError::usage("--callback-port takes a port number."))?,
                );
            }
            "--approval" if options.approval.is_none() => {
                options.approval = Some(match value(arg)?.as_str() {
                    "auto" => ApprovalMode::Auto,
                    "prompt" => ApprovalMode::Prompt,
                    _ => return Err(CliError::usage("--approval takes auto or prompt.")),
                });
            }
            "--description" if options.description.is_none() => {
                let text = value(arg)?;
                if text.trim().is_empty() {
                    return Err(CliError::usage("--description cannot be empty."));
                }
                options.description = Some(text.trim().to_owned());
            }
            "--eager" if !options.eager => options.eager = true,
            "-H" | "--header" => {
                let header = value(arg)?;
                let (name, val) = header
                    .split_once(':')
                    .map(|(name, val)| (name.trim(), val.trim()))
                    .filter(|(name, _)| !name.is_empty())
                    .ok_or_else(|| CliError::usage("--header takes \"Name: value\"."))?;
                options.headers.push((name.to_owned(), val.to_owned()));
            }
            flag if flag.starts_with('-') && flag.len() > 1 => {
                return Err(CliError::usage(format!(
                    "Unexpected option {flag:?}. Put the server's own options after --, as in turnq mcp add NAME -- npx -y PACKAGE."
                )));
            }
            _ => options.positionals.push(arg.to_owned()),
        }
    }
    Ok(Some(options))
}

fn load(options: &Options) -> Result<Config, CliError> {
    Config::load(options.config.clone()).map_err(CliError::usage)
}

fn add(options: &Options, name: &str, command: &[&str]) -> Result<(), CliError> {
    if !valid_name(name) {
        return Err(CliError::usage(
            "Server names are 1 to 32 letters, digits, - or _.",
        ));
    }
    let remote = options.url.is_some();
    match (remote, command) {
        (false, []) => {
            return Err(CliError::usage(
                "Give the command that starts the server, as in turnq mcp add NAME -- npx -y PACKAGE, or --url URL for a remote server.",
            ))
        }
        (true, [_, ..]) => {
            return Err(CliError::usage(
                "A server has either a command or --url, not both.",
            ))
        }
        (true, _) if !options.env.is_empty() => {
            return Err(CliError::usage(
                "--env sets variables for a local server. A remote one takes --header or --bearer-token-env-var.",
            ))
        }
        (false, _)
            if options.bearer_token_env_var.is_some()
                || !options.headers.is_empty()
                || oauth_options(options) =>
        {
            return Err(CliError::usage(
                "--header, --bearer-token-env-var and the OAuth options need --url.",
            ))
        }
        (true, _) if options.bearer_token_env_var.is_some() && oauth_options(options) => {
            return Err(CliError::usage(
                "A server signs in with OAuth or takes --bearer-token-env-var, not both.",
            ))
        }
        (true, _) if options.client_secret_env_var.is_some() && options.client_id.is_none() => {
            return Err(CliError::usage("--client-secret-env-var needs --client-id."))
        }
        _ => {}
    }
    let path = config::resolve_path(options.config.clone()).map_err(CliError::usage)?;
    if !path.exists() {
        return Err(CliError::usage(format!(
            "No configuration at {} yet. Set up a model with turnq setup, then add the server.",
            path.display()
        )));
    }
    let (_, config) = config_store::update(&path, None, |doc| {
        let servers = ensure_table(doc, "mcp_servers");
        if servers.contains_key(name) {
            return Err(format!(
                "An MCP server named {name:?} already exists. Remove it first with turnq mcp remove {name}."
            ));
        }
        let mut table = Table::new();
        if let Some(url) = &options.url {
            table["url"] = value(url);
            if let Some(variable) = &options.bearer_token_env_var {
                table["bearer_token_env_var"] = value(variable);
            }
            if !options.headers.is_empty() {
                table["http_headers"] = value(inline(&options.headers));
            }
            if oauth_options(options) {
                let mut oauth = InlineTable::new();
                if let Some(client_id) = &options.client_id {
                    oauth.insert("client_id", client_id.as_str().into());
                }
                if let Some(variable) = &options.client_secret_env_var {
                    oauth.insert("client_secret_env_var", variable.as_str().into());
                }
                if let Some(port) = options.callback_port {
                    oauth.insert("callback_port", i64::from(port).into());
                }
                table["oauth"] = value(oauth);
            }
        } else {
            table["command"] = value(command[0]);
            if command.len() > 1 {
                table["args"] = value(command[1..].iter().copied().collect::<Array>());
            }
            if !options.env.is_empty() {
                table["env"] = value(inline(&options.env));
            }
        }
        if let Some(description) = &options.description {
            table["description"] = value(description);
        }
        if options.eager {
            table["eager"] = value(true);
        }
        if options.approval == Some(ApprovalMode::Auto) {
            table["approval"] = value("auto");
        }
        servers.insert(name, Item::Table(table));
        Ok(())
    })
    .map_err(CliError::usage)?;
    println!("Added MCP server {name} to {}.", path.display());
    let needs_login = matches!(check(&config, name), Status::NeedsLogin);
    if needs_login && std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        return login(&config, name);
    }
    Ok(())
}

fn oauth_options(options: &Options) -> bool {
    options.client_id.is_some()
        || options.client_secret_env_var.is_some()
        || options.callback_port.is_some()
}

/// Connect to one server and say how it went.
fn check(config: &Config, name: &str) -> Status {
    let mcp = Mcp::connect_all(&only(config, name), None);
    mcp.wait();
    let report = mcp.reports().into_iter().next().expect("configured server");
    match &report.status {
        Status::Ready => {
            let mode_note = if report.config.eager {
                "The model receives them at the start of every chat, or after /mcp reload in an open one."
            } else {
                "The model can load them on demand in a new chat, or after /mcp reload in an open one."
            };
            println!(
                "Connected: {}. {mode_note}",
                tool_count(report.tools.len(), report.hidden)
            );
        }
        Status::NeedsLogin => println!("{name} needs a sign-in. Run turnq mcp login {name}."),
        Status::Failed(message) => println!(
            "Could not connect: {}. The server stays in the config. Check it again with turnq mcp get {name}.",
            terminal_text(message)
        ),
        Status::Idle | Status::Connecting | Status::Disabled => {}
    }
    report.status
}

/// Sign in to a remote server in the browser.
fn login(config: &Config, name: &str) -> Result<(), CliError> {
    let server = config.mcp_servers.get(name).ok_or_else(|| {
        CliError::usage(format!(
            "No MCP server named {name:?}. turnq mcp list shows them."
        ))
    })?;
    if server.url.is_none() {
        return Err(CliError::usage(format!(
            "{name} runs on this machine. Only servers added with --url sign in."
        )));
    }
    if let Some(variable) = &server.bearer_token_env_var {
        return Err(CliError::usage(format!(
            "{name} takes its token from ${variable}. Remove bearer_token_env_var from its entry to sign in with the browser."
        )));
    }
    let cancel = crate::cancel_token()?;
    let pending = super::oauth::begin(name, server, &cancel).map_err(CliError::runtime)?;
    println!(
        "Sign in to {name} in your browser. If it does not open, use this link:\n  {}",
        pending.url()
    );
    if !crate::local_env::no_browser_env() {
        if let Err(error) = crate::local_env::open_browser(pending.url()) {
            println!("{error}");
        }
    }
    pending.finish(&cancel).map_err(CliError::runtime)?;
    println!("Signed in to {name}.");
    check(config, name);
    Ok(())
}

fn logout(name: &str) -> Result<(), CliError> {
    if super::oauth::forget(name).map_err(CliError::runtime)? {
        println!("Signed out of {name}.");
    } else {
        println!("TurnQ has no sign-in saved for {name}.");
    }
    Ok(())
}

fn inline(pairs: &[(String, String)]) -> InlineTable {
    pairs
        .iter()
        .map(|(key, val)| (key.as_str(), toml_edit::Value::from(val.as_str())))
        .collect()
}

fn only(config: &Config, name: &str) -> BTreeMap<String, super::ServerConfig> {
    config
        .mcp_servers
        .get_key_value(name)
        .map(|(key, server)| (key.clone(), server.clone()))
        .into_iter()
        .collect()
}

fn remove(options: &Options, name: &str) -> Result<(), CliError> {
    let config = load(options)?;
    if !config.mcp_servers.contains_key(name) {
        return Err(CliError::usage(format!(
            "No MCP server named {name:?}. turnq mcp list shows them."
        )));
    }
    config_store::update(config.path(), None, |doc| {
        let servers = doc
            .get_mut("mcp_servers")
            .and_then(Item::as_table_like_mut)
            .ok_or("The mcp_servers table changed while it was read.")?;
        servers.remove(name);
        if servers.is_empty() {
            doc.remove("mcp_servers");
        }
        Ok(())
    })
    .map_err(CliError::usage)?;
    super::forget_catalog_entry(name);
    println!("Removed MCP server {name}.");
    Ok(())
}

fn list(options: &Options) -> Result<(), CliError> {
    let config = load(options)?;
    let mcp = Mcp::connect_all(&config.mcp_servers, None);
    mcp.wait();
    let reports = mcp.reports();
    if options.json {
        let servers: Vec<_> = reports
            .iter()
            .map(|report| report_json(report, false))
            .collect();
        println!("{}", serde_json::to_string_pretty(&servers).expect("JSON"));
        return Ok(());
    }
    if reports.is_empty() {
        println!("No MCP servers. Add one with turnq mcp add NAME -- COMMAND [ARGS...] or turnq mcp add NAME --url URL.");
        return Ok(());
    }
    let name_width = reports
        .iter()
        .map(|r| r.name.len())
        .max()
        .unwrap_or(4)
        .max(4);
    let target = |report: &Report| clip(&report.config.target(), 48);
    let target_width = reports
        .iter()
        .map(|r| target(r).chars().count())
        .max()
        .unwrap_or(6)
        .max(6);
    println!(
        "{:<name_width$}  {:<5}  {:<target_width$}  STATUS",
        "NAME", "TYPE", "TARGET"
    );
    for report in &reports {
        println!(
            "{:<name_width$}  {:<5}  {:<target_width$}  {}",
            report.name,
            report.config.transport(),
            terminal_text(&target(report)),
            terminal_text(&status_line(report)),
        );
    }
    Ok(())
}

fn get(options: &Options, name: &str) -> Result<(), CliError> {
    let config = load(options)?;
    let servers = only(&config, name);
    if servers.is_empty() {
        return Err(CliError::usage(format!(
            "No MCP server named {name:?}. turnq mcp list shows them."
        )));
    }
    let mcp = Mcp::connect_all(&servers, None);
    mcp.wait();
    let report = mcp.reports().into_iter().next().expect("one server");
    if options.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report_json(&report, true)).expect("JSON")
        );
        return Ok(());
    }
    let server = &report.config;
    let mut lines = vec![report.name.clone()];
    lines.push(format!("  type:    {}", server.transport()));
    match &server.url {
        Some(url) => lines.push(format!("  url:     {url}")),
        None => lines.push(format!("  command: {}", server.target())),
    }
    if let Some(cwd) = &server.cwd {
        lines.push(format!("  cwd:     {}", cwd.display()));
    }
    if !server.env.is_empty() {
        let keys: Vec<_> = server.env.keys().map(String::as_str).collect();
        lines.push(format!("  env:     {} (values hidden)", keys.join(", ")));
    }
    if let Some(variable) = &server.bearer_token_env_var {
        lines.push(format!("  token:   from ${variable}"));
    }
    if !server.http_headers.is_empty() {
        let keys: Vec<_> = server.http_headers.keys().map(String::as_str).collect();
        lines.push(format!("  headers: {} (values hidden)", keys.join(", ")));
    }
    if let Some(oauth) = &server.oauth {
        let mut parts = Vec::new();
        if let Some(client_id) = &oauth.client_id {
            parts.push(format!("client {client_id}"));
        }
        if let Some(variable) = &oauth.client_secret_env_var {
            parts.push(format!("secret from ${variable}"));
        }
        if let Some(port) = oauth.callback_port {
            parts.push(format!("callback port {port}"));
        }
        lines.push(format!("  oauth:   {}", parts.join(", ")));
    }
    if let Some(description) = server
        .description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        lines.push(format!("  desc:    {description}"));
    }
    lines.push(format!(
        "  loading: {}",
        if server.eager {
            "eager (loaded at chat start)"
        } else {
            "on demand (loaded when needed via mcp_load)"
        }
    ));
    if server.approval == ApprovalMode::Auto {
        lines.push("  approval: auto, tools run without asking".into());
    }
    lines.push(format!("  status:  {}", status_line(&report)));
    if !report.tools.is_empty() {
        lines.push("  tools:".into());
        let width = report.tools.iter().map(|(n, _)| n.len()).max().unwrap_or(0);
        for (tool, description) in &report.tools {
            let summary = clip(description.lines().next().unwrap_or_default(), 72);
            lines.push(
                format!("    {tool:<width$}  {summary}")
                    .trim_end()
                    .to_owned(),
            );
        }
    }
    println!("{}", terminal_text(&lines.join("\n")));
    Ok(())
}

fn status_line(report: &Report) -> String {
    match &report.status {
        Status::Ready => format!(
            "✓ connected · {} · {}",
            tool_count(report.tools.len(), report.hidden),
            approximate_tokens(report.definition_bytes)
        ),
        Status::Idle => "on demand".into(),
        Status::NeedsLogin => format!("! needs a sign-in: turnq mcp login {}", report.name),
        Status::Failed(message) => format!("✗ {message}"),
        Status::Disabled => "disabled".into(),
        Status::Connecting => "connecting".into(),
    }
}

fn report_json(report: &Report, descriptions: bool) -> Value {
    let (status, error) = match &report.status {
        Status::Ready => ("connected", None),
        Status::Idle => ("idle", None),
        Status::NeedsLogin => ("needs_login", None),
        Status::Failed(message) => ("failed", Some(message.as_str())),
        Status::Disabled => ("disabled", None),
        Status::Connecting => ("connecting", None),
    };
    let tools: Vec<_> = report
        .tools
        .iter()
        .map(|(name, description)| {
            if descriptions {
                json!({"name": name, "description": description})
            } else {
                json!(name)
            }
        })
        .collect();
    json!({
        "name": report.name,
        "type": report.config.transport(),
        "target": report.config.target(),
        "description": report.description,
        "enabled": report.config.enabled,
        "eager": report.config.eager,
        "status": status,
        "error": error,
        "tools": tools,
        "hidden_tools": report.hidden,
        "tool_definition_bytes": report.definition_bytes,
    })
}

fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let mut clipped: String = text.chars().take(max - 1).collect();
    clipped.push('…');
    clipped
}
