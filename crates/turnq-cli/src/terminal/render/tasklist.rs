use super::{clip, width, wrapped_rows, Frame, Tone};
use crate::tasklist::{State, Status, Task};
use crate::terminal::{display_line, Chat, Glyphs};
use std::io;

fn ordered_tasks(list: &State) -> impl Iterator<Item = &Task> {
    [Status::InProgress, Status::Pending, Status::Done]
        .into_iter()
        .flat_map(|status| list.tasks.iter().filter(move |task| task.status == status))
}

pub(super) fn draw_rail(
    frame: &mut Frame,
    chat: &Chat,
    x: usize,
    y: usize,
    rail_width: usize,
    height: usize,
) -> io::Result<()> {
    let list = &chat.tasklist;
    let (done, total) = list.progress();
    if height == 0 || rail_width == 0 || done == total {
        return Ok(());
    }

    let glyphs = &chat.glyphs;
    let count = format!("{done}/{total} done");
    let padding = rail_width.saturating_sub(5 + count.len()).max(1);
    let heading = format!("Tasks{}{count}", " ".repeat(padding));
    frame.write(
        x,
        y,
        &clip(&heading, rail_width, glyphs),
        Tone::Soft,
        true,
        glyphs,
    )?;
    if height == 1 {
        return Ok(());
    }

    let mut row = y + 1;
    if height >= 3 {
        let (filled, empty) = if glyphs.line == "-" {
            ("#", "-")
        } else {
            ("━", "┄")
        };
        // Keep the last cell open until the final task is complete.
        let cells = (done * rail_width).div_ceil(total).min(rail_width - 1);
        frame.write(x, row, &filled.repeat(cells), Tone::Accent, false, glyphs)?;
        frame.write(
            x + cells,
            row,
            &empty.repeat(rail_width - cells),
            Tone::Rule,
            false,
            glyphs,
        )?;
        row += 1;
    }
    let end = y + height;
    if end - row > total {
        row += 1;
    }

    let available = end - row;
    let show_overflow = total > available && available > 1;
    let visible = total.min(available - usize::from(show_overflow));
    for (index, task) in ordered_tasks(list).take(visible).enumerate() {
        let space_for_rest = visible - index - 1 + usize::from(show_overflow);
        let can_wrap = end - row - space_for_rest >= 2;
        let (first, continuation) = task_lines(task, rail_width, can_wrap, glyphs);
        let tone = match task.status {
            Status::InProgress => Tone::Accent,
            Status::Pending => Tone::Body,
            Status::Done => Tone::Muted,
        };
        let bold = task.status == Status::InProgress;
        frame.write(x, row, &first, tone, bold, glyphs)?;
        row += 1;
        if let Some(line) = continuation {
            frame.write(x, row, &line, tone, bold, glyphs)?;
            row += 1;
        }
    }
    if show_overflow {
        let more = format!("+{} more", total - visible);
        frame.write(
            x,
            row,
            &clip(&more, rail_width, glyphs),
            Tone::Muted,
            false,
            glyphs,
        )?;
    } else if let Some(summary) = list.summary.as_deref().filter(|_| end - row >= 2) {
        frame.write(
            x,
            row + 1,
            &clip(&display_line(summary), rail_width, glyphs),
            Tone::Soft,
            false,
            glyphs,
        )?;
    }
    Ok(())
}

fn task_lines(
    task: &Task,
    width_limit: usize,
    can_wrap: bool,
    glyphs: &Glyphs,
) -> (String, Option<String>) {
    let prefix = format!("{} {}. ", task.status.marker(), task.id);
    let title = display_line(&task.title);
    if !can_wrap || width(&prefix) >= width_limit {
        return (clip(&format!("{prefix}{title}"), width_limit, glyphs), None);
    }
    let indent = width(&prefix);
    let text_width = width_limit - indent;
    let first = &wrapped_rows(&title, text_width)[0];
    let row = format!("{prefix}{}", &title[first.clone()]);
    let remaining = title[first.end..].trim_start();
    let continuation = (!remaining.is_empty()).then(|| {
        format!(
            "{}{}",
            " ".repeat(indent),
            clip(remaining, text_width, glyphs)
        )
    });
    (clip(&row, width_limit, glyphs), continuation)
}

pub(super) fn draw_compact(
    frame: &mut Frame,
    chat: &Chat,
    start: usize,
    end: usize,
    width_limit: usize,
) -> io::Result<usize> {
    // Preserve a row for the transcript even in a short terminal or with an open palette.
    if end.saturating_sub(start) < 2 || width_limit == 0 {
        return Ok(end);
    }
    let list = &chat.tasklist;
    let Some(current) = ordered_tasks(list)
        .next()
        .filter(|task| task.status != Status::Done)
    else {
        return Ok(end);
    };
    let (done, total) = list.progress();
    let glyphs = &chat.glyphs;
    let count = if width_limit >= 28 {
        let separator = if glyphs.line == "-" { "|" } else { "·" };
        format!("Tasks {done}/{total} {separator} ")
    } else {
        format!("{done}/{total} ")
    };
    let label = format!(
        "{} {}",
        current.status.marker(),
        display_line(&current.title)
    );
    let row = end - 1;
    frame.write(
        0,
        row,
        &clip(&count, width_limit, glyphs),
        Tone::Soft,
        true,
        glyphs,
    )?;
    let offset = width(&count);
    let tone = if current.status == Status::InProgress {
        Tone::Accent
    } else {
        Tone::Body
    };
    frame.write(
        offset,
        row,
        &clip(&label, width_limit.saturating_sub(offset), glyphs),
        tone,
        false,
        glyphs,
    )?;
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_titles_keep_the_marker_and_align_the_continuation() {
        let task = Task {
            id: 12,
            status: Status::InProgress,
            title: "Check the 界面 and review output".into(),
        };
        let (first, second) = task_lines(&task, 20, true, &Glyphs::UNICODE);
        assert_eq!(first, "[~] 12. Check the");
        assert_eq!(second.as_deref(), Some("        界面 and re…"));
        let (single, second) = task_lines(&task, 20, false, &Glyphs::UNICODE);
        assert_eq!(single, "[~] 12. Check the …");
        assert!(second.is_none());
    }
}
