use serde_json::{json, Map, Value};
use std::io::{self, Write};

pub struct TurnOutput<'a> {
    out: &'a mut dyn Write,
    mode: OutputMode,
    turn_id: String,
    seq: u64,
}

#[derive(Clone, Copy)]
pub enum OutputMode {
    Plain,
    Terminal,
    Jsonl,
}

impl<'a> TurnOutput<'a> {
    pub fn new(out: &'a mut dyn Write, mode: OutputMode, number: u64) -> Self {
        Self {
            out,
            mode,
            turn_id: format!("t{number}"),
            seq: 0,
        }
    }

    pub fn turn_id(&self) -> &str {
        &self.turn_id
    }

    pub fn event(&mut self, kind: &str, fields: Value) -> io::Result<()> {
        if matches!(self.mode, OutputMode::Jsonl) {
            let mut record = fields.as_object().cloned().unwrap_or_else(Map::new);
            record.insert("v".into(), json!(1));
            record.insert("turn_id".into(), json!(self.turn_id));
            record.insert("seq".into(), json!(self.seq));
            record.insert("type".into(), json!(kind));
            serde_json::to_writer(&mut self.out, &record)?;
            self.out.write_all(b"\n")?;
            self.out.flush()?;
        }
        self.seq += 1;
        Ok(())
    }

    pub fn text(&mut self, text: &str) -> io::Result<()> {
        match self.mode {
            OutputMode::Plain => self.out.write_all(text.as_bytes())?,
            OutputMode::Terminal => self.out.write_all(terminal_text(text).as_bytes())?,
            OutputMode::Jsonl => return self.event("text.delta", json!({"text": text})),
        }
        self.out.flush()
    }
}

pub fn terminal_text(text: &str) -> String {
    text.chars()
        .filter(|&ch| !ch.is_control() || matches!(ch, '\t' | '\n'))
        .collect()
}
