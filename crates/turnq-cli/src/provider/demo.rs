use super::{check_cancel, Completion, Error, Request};
use std::io;
use std::sync::atomic::AtomicBool;

pub(super) fn generate(
    request: Request<'_>,
    cancel: &AtomicBool,
    mut emit: impl FnMut(&str) -> io::Result<()>,
) -> Result<Completion, Error> {
    let mut prompts = request
        .messages
        .iter()
        .filter(|message| message["role"] == "user")
        .filter_map(|message| message["content"].as_str());
    let Some(prompt) = prompts.next_back() else {
        return Err(Error::new(
            "provider_protocol",
            "The demo needs a text prompt.",
        ));
    };
    let turns = prompts.count() + 1;
    let noun = if turns == 1 { "prompt" } else { "prompts" };
    let ending = format!("\n\nYou’ve sent {turns} {noun} in this session.");
    for text in ["Offline demo · You wrote: ", prompt, &ending] {
        check_cancel(cancel)?;
        emit(text).map_err(|error| Error::new("output", error.to_string()))?;
    }
    Ok(Completion::default())
}
