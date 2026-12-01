use super::{clip, Frame, Tone};
use crate::tasklist::Status;
use crate::terminal::{display_line, Chat};
use std::io;

/// Reserve the bottom of the transcript for progress without moving a plugin's rail.
pub(super) fn draw(
    frame: &mut Frame,
    chat: &Chat,
    start: usize,
    end: usize,
    width: usize,
) -> io::Result<usize> {
    let list = &chat.tasklist;
    let summary = list.summary.as_deref().filter(|s| !s.trim().is_empty());
    let budget = ((end - start) / 2).min(5);
    if budget == 0 || (list.tasks.is_empty() && summary.is_none()) {
        return Ok(end);
    }
    let (done, total) = list.progress();
    let items = list.tasks.len().min(3).min(budget - 1);
    let summary = summary.filter(|_| budget > items + 1);
    let top = end - 1 - items - usize::from(summary.is_some());
    let glyphs = &chat.glyphs;
    let title = if total == 0 {
        "Task summary".to_owned()
    } else {
        format!("Tasks {done}/{total} done")
    };
    frame.write(
        0,
        top,
        &clip(&title, width, glyphs),
        Tone::Soft,
        true,
        glyphs,
    )?;
    let ordered = [Status::InProgress, Status::Pending, Status::Done];
    let visible = ordered
        .iter()
        .flat_map(|status| list.tasks.iter().filter(move |item| &item.status == status));
    for (offset, item) in visible.take(items).enumerate() {
        let tone = match item.status {
            Status::InProgress => Tone::Accent,
            Status::Pending => Tone::Body,
            Status::Done => Tone::Muted,
        };
        let row = format!(
            "{} {}. {}",
            item.status.marker(),
            item.id,
            display_line(&item.title)
        );
        frame.write(
            0,
            top + 1 + offset,
            &clip(&row, width, glyphs),
            tone,
            false,
            glyphs,
        )?;
    }
    if let Some(summary) = summary {
        frame.write(
            0,
            end - 1,
            &clip(&display_line(summary), width, glyphs),
            Tone::Soft,
            false,
            glyphs,
        )?;
    }
    Ok(top)
}
