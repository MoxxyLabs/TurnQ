//! A single editable row for recovering failed input in a linear terminal.
use super::{
    active, control, editor::Editor, render::width, terminal_size, ChatInput, RawTerminal,
};
use crate::events::terminal_text;
use crossterm::cursor::MoveToColumn;
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::queue;
use crossterm::terminal::{Clear, ClearType};
use std::io::{self, Write};
use unicode_segmentation::UnicodeSegmentation;

pub(crate) fn read(failed: &ChatInput, ui: &mut impl Write) -> io::Result<Option<ChatInput>> {
    let _raw = RawTerminal::open(false)?;
    let mut editor = Editor::default();
    let mut columns = terminal_size().0;
    write!(ui, "\r\n")?;
    loop {
        let (row, caret) = viewport(editor.text(), editor.cursor(), columns);
        queue!(ui, MoveToColumn(0), Clear(ClearType::CurrentLine))?;
        write!(ui, "{row}")?;
        queue!(ui, MoveToColumn(caret as u16))?;
        ui.flush()?;
        match event::read() {
            Ok(Event::Key(key)) if active(key) => match key.code {
                KeyCode::Up if editor.text().is_empty() => editor.replace(failed.clone()),
                KeyCode::Char('c') if control(key) => {
                    write!(ui, "\r\n")?;
                    return Ok(Some(ChatInput::default()));
                }
                KeyCode::Char('d') if control(key) && editor.text().is_empty() => {
                    write!(ui, "\r\n")?;
                    return Ok(None);
                }
                KeyCode::Enter
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) =>
                {
                    let line = editor.take(false);
                    queue!(ui, MoveToColumn(0), Clear(ClearType::CurrentLine))?;
                    write!(
                        ui,
                        "turnq > {}\r\n",
                        terminal_text(&line.text).replace('\n', "\r\n")
                    )?;
                    ui.flush()?;
                    return Ok(Some(line));
                }
                _ => {
                    editor.edit(key, false);
                }
            },
            Ok(Event::Paste(text)) => editor.paste(&text),
            Ok(Event::Resize(cols, _)) => columns = usize::from(cols.max(1)),
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
            _ => (),
        }
    }
}

// Show the portion around the cursor on one physical terminal row. Leave the
// last cell unused to avoid autowrap, including during a terminal resize.
fn viewport(text: &str, cursor: usize, columns: usize) -> (String, usize) {
    let available = columns.saturating_sub(1);
    let prompt = if available >= 12 {
        "turnq > "
    } else if available >= 3 {
        "> "
    } else {
        ""
    };
    let room = available - prompt.len();
    let mut before = 0;
    let mut start = cursor;
    for (index, grapheme) in text[..cursor].grapheme_indices(true).rev() {
        let cells = width(display(grapheme));
        if before + cells > room {
            break;
        }
        before += cells;
        start = index;
    }

    let mut row = prompt.to_owned();
    let mut used = 0;
    for grapheme in text[start..].graphemes(true) {
        let shown = display(grapheme);
        used += width(shown);
        if used > room {
            break;
        }
        row.push_str(shown);
    }
    (row, prompt.len() + before)
}

fn display(grapheme: &str) -> &str {
    match grapheme {
        "\n" | "\r\n" => "↵",
        "\t" => " ",
        g if g.chars().any(char::is_control) => "�",
        g => g,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_view_keeps_caret_and_graphemes_on_one_row() {
        let text = "many cells\n界e\u{301}!x";
        let cursor = text.len() - 2;
        let (row, caret) = viewport(text, cursor, 8);
        assert!(row.contains("界e\u{301}"));
        assert!(!row.contains('\n'));
        assert!(width(&row) < 8 && caret < 8);
        assert_eq!(viewport("界", "界".len(), 1), (String::new(), 0));
    }

    #[test]
    fn recovery_renders_multiline_input_without_control_sequences() {
        let (row, caret) = viewport("A\nB\t\x1b[31m", 2, 80);
        assert_eq!(row, "turnq > A↵B �[31m");
        assert_eq!(caret, "turnq > A".len() + 1);
    }
}
