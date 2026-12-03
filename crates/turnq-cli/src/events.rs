use crate::reply_links::StreamingLinks;
use serde_json::{json, Map, Value};
use std::io::{self, Write};

pub struct TurnOutput<'a> {
    sink: Target<'a>,
    input: Option<&'a mut InputHandler<'a>>,
    links: Option<StreamingLinks>,
    turn_id: String,
    seq: u64,
    pub(crate) tools_started: bool,
}

type InputHandler<'a> =
    dyn FnMut(&crate::interaction::Prompt) -> io::Result<crate::interaction::Reply> + 'a;

pub(crate) type EventSink<'a> = dyn FnMut(&str, &Value) -> io::Result<()> + 'a;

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
            && std::env::var_os("TERM").is_none_or(|term| term != "dumb"))
        .then(StreamingLinks::new);
        Self {
            sink,
            input: None,
            links,
            turn_id: format!("t{number}"),
            seq: 0,
            tools_started: false,
        }
    }

    pub(crate) fn with_input(mut self, handler: &'a mut InputHandler<'a>) -> Self {
        self.input = Some(handler);
        self
    }

    pub(crate) fn can_prompt(&self) -> bool {
        self.input.is_some()
    }

    pub(crate) fn prompt(
        &mut self,
        request: &crate::interaction::Prompt,
    ) -> io::Result<crate::interaction::Reply> {
        match self.input.as_mut() {
            Some(handler) => handler(request),
            None => Ok(crate::interaction::Reply::Unavailable),
        }
    }

    pub fn turn_id(&self) -> &str {
        &self.turn_id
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

pub fn terminal_text(text: &str) -> String {
    text.chars()
        .filter(|&ch| !ch.is_control() || matches!(ch, '\t' | '\n'))
        .collect()
}
