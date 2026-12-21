use crate::reply_links::StreamingLinks;
use serde_json::{json, Map, Value};
use std::io::{self, BufRead, IsTerminal, Write};

pub struct TurnOutput<'a> {
    sink: Target<'a>,
    links: Option<StreamingLinks>,
    turn_id: String,
    seq: u64,
    pub(crate) tools_started: bool,
    approver: Option<&'a mut Approver<'a>>,
}

pub(crate) type EventSink<'a> = dyn FnMut(&str, &Value) -> io::Result<()> + 'a;
pub(crate) type Approver<'a> = dyn FnMut(&ApprovalRequest) -> io::Result<Decision> + 'a;

/// A tool call waiting for the user's approval.
#[derive(Clone, Debug)]
pub(crate) struct ApprovalRequest {
    pub server: String,
    pub tool: String,
    /// The arguments as compact JSON, shortened for display. Empty when there are none.
    pub arguments: String,
    /// Custom human-facing prompt for non-MCP approvals (such as computer control access).
    pub custom_question: Option<String>,
}

impl ApprovalRequest {
    pub(crate) fn computer_access(question: String) -> Self {
        Self {
            server: "computer".to_owned(),
            tool: "computer_request_access".to_owned(),
            arguments: String::new(),
            custom_question: Some(question),
        }
    }

    pub(crate) fn is_computer_access(&self) -> bool {
        self.custom_question.is_some()
    }

    pub(crate) fn question(&self) -> String {
        if let Some(custom) = &self.custom_question {
            return custom.clone();
        }
        let call = if self.arguments.is_empty() {
            self.tool.clone()
        } else {
            format!("{} {}", self.tool, self.arguments)
        };
        format!("Allow MCP server {} to run {call}?", self.server)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Allow,
    AllowForChat,
    /// Every tool of the server, from now on: approval = "auto" in config.toml.
    AllowServer,
    Decline,
    /// Nobody can be asked, as in a run without a terminal.
    Unavailable,
}

enum Target<'a> {
    Writer(&'a mut dyn Write, OutputMode),
    Observer(&'a mut EventSink<'a>),
}

#[derive(Clone, Copy)]
pub enum OutputMode {
    Plain,
    Terminal,
    Jsonl,
}

impl<'a> TurnOutput<'a> {
    pub fn new(out: &'a mut dyn Write, mode: OutputMode, number: u64) -> Self {
        Self::with_sink(Target::Writer(out, mode), number)
    }

    pub(crate) fn observe(number: u64, sink: &'a mut EventSink<'a>) -> Self {
        Self::with_sink(Target::Observer(sink), number)
    }

    fn with_sink(sink: Target<'a>, number: u64) -> Self {
        let links = (matches!(sink, Target::Writer(_, OutputMode::Terminal))
            && std::env::var_os("TERM").is_none_or(|term| term != "dumb")
            && crate::terminal::escapes_supported())
        .then(StreamingLinks::new);
        Self {
            sink,
            links,
            turn_id: format!("t{number}"),
            seq: 0,
            tools_started: false,
            approver: None,
        }
    }

    pub(crate) fn with_approver(mut self, approver: &'a mut Approver<'a>) -> Self {
        self.approver = Some(approver);
        self
    }

    pub(crate) fn approve(&mut self, request: &ApprovalRequest) -> io::Result<Decision> {
        match &mut self.approver {
            Some(approve) => approve(request),
            None => ask_in_terminal(request),
        }
    }

    pub(crate) fn is_observed(&self) -> bool {
        matches!(self.sink, Target::Observer(_))
    }

    pub fn status(&mut self, text: &str) -> io::Result<()> {
        if let Target::Observer(sink) = &mut self.sink {
            sink("status.updated", &json!({ "text": text }))?;
        }
        Ok(())
    }

    pub fn event(&mut self, kind: &str, fields: Value) -> io::Result<()> {
        self.tools_started |= kind == "tool.started";
        if let Target::Writer(out, OutputMode::Jsonl) = &mut self.sink {
            let mut record = fields.as_object().cloned().unwrap_or_else(Map::new);
            record.insert("v".into(), json!(1));
            record.insert("turn_id".into(), json!(self.turn_id));
            record.insert("seq".into(), json!(self.seq));
            record.insert("type".into(), json!(kind));
            serde_json::to_writer(&mut **out, &record)?;
            out.write_all(b"\n")?;
            out.flush()?;
        } else if let Target::Writer(out, OutputMode::Terminal) = &mut self.sink {
            if matches!(kind, "turn.completed" | "turn.failed" | "turn.cancelled") {
                if let Some(links) = &mut self.links {
                    links.finish(*out)?;
                    out.flush()?;
                }
            }
        } else if let Target::Observer(sink) = &mut self.sink {
            sink(kind, &fields)?;
        }
        self.seq += 1;
        Ok(())
    }

    pub fn text(&mut self, text: &str) -> io::Result<()> {
        match &mut self.sink {
            Target::Writer(out, OutputMode::Plain) => {
                out.write_all(text.as_bytes())?;
                out.flush()
            }
            Target::Writer(out, OutputMode::Terminal) => {
                let text = terminal_text(text);
                if let Some(links) = &mut self.links {
                    links.push(*out, &text)?;
                } else {
                    out.write_all(text.as_bytes())?;
                }
                out.flush()
            }
            _ => self.event("text.delta", json!({"text": text})),
        }
    }
}

/// Ask on stderr and read the answer from stdin, when both are a terminal.
fn ask_in_terminal(request: &ApprovalRequest) -> io::Result<Decision> {
    let question = terminal_text(&request.question());
    if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
        if request.is_computer_access() {
            eprintln!(
                "\n{question} TurnQ cannot ask here, so computer control access is declined."
            );
        } else {
            eprintln!(
                "\n{question} TurnQ cannot ask here, so the call is declined. Set approval = \"auto\" under [mcp_servers.{}] in config.toml to allow its tools without asking.",
                request.server
            );
        }
        return Ok(Decision::Unavailable);
    }
    if request.is_computer_access() {
        eprint!("\n{question} [y]es for this chat, [N]o: ");
        io::stderr().flush()?;
        let mut answer = String::new();
        io::stdin().lock().read_line(&mut answer)?;
        return Ok(match answer.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => Decision::AllowForChat,
            _ => Decision::Decline,
        });
    }
    eprint!("\n{question} [y]es, [a]lways in this chat, always for this [s]erver, [N]o: ");
    io::stderr().flush()?;
    let mut answer = String::new();
    io::stdin().lock().read_line(&mut answer)?;
    Ok(match answer.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" => Decision::Allow,
        "a" | "always" => Decision::AllowForChat,
        "s" | "server" => Decision::AllowServer,
        _ => Decision::Decline,
    })
}

pub fn terminal_text(text: &str) -> String {
    text.chars()
        .filter(|&ch| !ch.is_control() || matches!(ch, '\t' | '\n'))
        .collect()
}
