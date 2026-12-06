use super::{check_cancel, Completion, Error, Request};
use std::io;
use std::sync::atomic::AtomicBool;

pub(super) fn generate(
    request: Request<'_>,
    cancel: &AtomicBool,
    mut emit: impl FnMut(&str) -> io::Result<()>,
) -> Result<Completion, Error> {
    let mut prompts: Vec<(String, usize)> = request
        .messages
        .iter()
        .filter(|message| message["role"] == "user")
        .filter_map(|message| {
            let text = crate::images::message_text(&message["content"])?;
            let image_count = crate::images::count_images(&message["content"]);
            Some((text, image_count))
        })
        .collect();
    let Some((prompt, image_count)) = prompts.pop() else {
        return Err(Error::new(
            "provider_protocol",
            "The demo needs a text prompt.",
        ));
    };
    let turns = prompts.len() + 1;
    let noun = if turns == 1 { "prompt" } else { "prompts" };
    let image_note = match image_count {
        0 => String::new(),
        1 => " (1 image attached)".to_owned(),
        n => format!(" ({n} images attached)"),
    };
    let ending = format!("{image_note}\n\nYou’ve sent {turns} {noun} in this session.");
    for text in ["Offline demo · You wrote: ", prompt.as_str(), &ending] {
        check_cancel(cancel)?;
        emit(text).map_err(|error| Error::new("output", error.to_string()))?;
    }
    Ok(Completion::default())
}
