use inquire::ui::RenderConfig;
use inquire::{Autocomplete, CustomUserError, InquireError, Select, Text};
use std::collections::VecDeque;
use std::env;
use std::io::{self, IsTerminal};

const HISTORY_LIMIT: usize = 24;
const VISIBLE_SUGGESTIONS: usize = 4;

pub(crate) fn enabled() -> bool {
    io::stdin().is_terminal()
        && io::stdout().is_terminal()
        && io::stderr().is_terminal()
        && env::var_os("TERM").is_none_or(|term| term != "dumb")
}

#[derive(Default)]
pub(crate) struct Input {
    history: VecDeque<String>,
}

impl Input {
    pub(crate) fn read_line(
        &mut self,
        prompt: &str,
        slash_commands: &[&str],
    ) -> io::Result<Option<String>> {
        let line = Text::new(prompt)
            .with_autocomplete(Suggestions {
                slash_commands,
                history: &self.history,
            })
            .with_page_size(VISIBLE_SUGGESTIONS)
            .with_render_config(render_config())
            .prompt_skippable()
            .map_err(prompt_error)?;
        if let Some(line) = &line {
            self.remember(line);
        }
        Ok(line)
    }

    fn remember(&mut self, line: &str) {
        let command = line.trim();
        if command.is_empty() || command.starts_with('/') {
            return;
        }
        self.history.retain(|previous| previous != line);
        self.history.push_front(line.to_owned());
        self.history.truncate(HISTORY_LIMIT);
    }
}

pub(crate) fn select(
    prompt: &str,
    choices: &[String],
    initial: usize,
) -> io::Result<Option<usize>> {
    if choices.is_empty() {
        return Ok(None);
    }
    Select::new(prompt, choices.iter().map(String::as_str).collect())
        .with_starting_cursor(initial.min(choices.len() - 1))
        .without_filtering()
        .with_help_message("↑/↓ choose · Enter confirm · Esc cancel")
        .with_render_config(render_config())
        .raw_prompt_skippable()
        .map(|option| option.map(|choice| choice.index))
        .map_err(prompt_error)
}

#[derive(Clone, Copy)]
struct Suggestions<'a> {
    slash_commands: &'a [&'a str],
    history: &'a VecDeque<String>,
}

impl Suggestions<'_> {
    fn matches(&self, input: &str) -> Vec<String> {
        let matches = |candidate: &str| {
            (candidate != input && candidate.starts_with(input)).then(|| candidate.to_owned())
        };
        if input.starts_with('/') {
            self.slash_commands
                .iter()
                .filter_map(|&candidate| matches(candidate))
                .collect()
        } else {
            self.history
                .iter()
                .filter_map(|candidate| matches(candidate))
                .collect()
        }
    }
}

impl Autocomplete for Suggestions<'_> {
    fn get_suggestions(&mut self, input: &str) -> Result<Vec<String>, CustomUserError> {
        Ok(self.matches(input))
    }

    fn get_completion(
        &mut self,
        input: &str,
        highlighted: Option<String>,
    ) -> Result<Option<String>, CustomUserError> {
        if highlighted.is_some() || !input.starts_with('/') {
            return Ok(highlighted);
        }

        // A command such as /model takes priority over its argument suggestions.
        let mut commands = self
            .slash_commands
            .iter()
            .copied()
            .filter(|command| !command.contains(' ') && command.starts_with(input));
        if let Some(command) = commands.next().filter(|_| commands.next().is_none()) {
            return Ok((command != input).then(|| command.to_owned()));
        }

        let mut matching = self.matches(input).into_iter();
        let first = matching.next();
        Ok(first.filter(|_| matching.next().is_none()))
    }
}

fn render_config() -> RenderConfig<'static> {
    if env::var_os("NO_COLOR").is_some() {
        RenderConfig::empty()
    } else {
        RenderConfig::default_colored()
    }
}

fn prompt_error(error: InquireError) -> io::Error {
    match error {
        InquireError::OperationInterrupted => io::ErrorKind::Interrupted.into(),
        InquireError::IO(error) => error,
        other => io::Error::other(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completes_only_unambiguous_slash_commands_without_a_selection() {
        let mut suggestions = Suggestions {
            slash_commands: &["/model", "/model local", "/status", "/set", "/help"],
            history: &VecDeque::from(["hello".to_owned()]),
        };
        assert_eq!(
            suggestions.get_suggestions("/s").unwrap(),
            ["/status", "/set"]
        );
        assert_eq!(suggestions.get_completion("/s", None).unwrap(), None);
        assert_eq!(
            suggestions.get_completion("/mo", None).unwrap().as_deref(),
            Some("/model")
        );
        assert_eq!(suggestions.get_completion("/model", None).unwrap(), None);
        assert_eq!(
            suggestions
                .get_completion("/model l", None)
                .unwrap()
                .as_deref(),
            Some("/model local")
        );
        assert_eq!(suggestions.get_completion("h", None).unwrap(), None);
        assert_eq!(
            suggestions
                .get_completion("h", Some("hello".to_owned()))
                .unwrap()
                .as_deref(),
            Some("hello")
        );
    }

    #[test]
    fn keeps_only_recent_distinct_prompts_in_memory() {
        let mut input = Input::default();
        for count in 0..HISTORY_LIMIT + 1 {
            input.remember(&format!("prompt {count}"));
        }
        input.remember("   ");
        input.remember(" /help");
        input.remember("prompt 1");
        assert_eq!(input.history.len(), HISTORY_LIMIT);
        assert_eq!(input.history.front().map(String::as_str), Some("prompt 1"));
        assert!(!input.history.iter().any(|prompt| prompt == "prompt 0"));
    }

    #[test]
    fn empty_selector_and_interrupted_input_have_distinct_results() {
        assert_eq!(select("Model", &[], 0).unwrap(), None);
        assert_eq!(
            prompt_error(InquireError::OperationInterrupted).kind(),
            io::ErrorKind::Interrupted
        );
    }
}
