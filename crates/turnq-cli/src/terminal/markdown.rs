//! The parts of Markdown a coding reply uses, read one source line at a time so a
//! reply can be laid out again on every frame while it streams.

use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Emphasis {
    Strong,
    Code,
}

/// An open fenced code block.
pub(super) struct Fence {
    mark: u8,
    length: usize,
    indent: usize,
}

pub(super) enum Row<'a> {
    Prose(Prose),
    /// A line inside a fence, without the fence's own indent.
    Code(&'a str),
    /// The language named on an opening fence, possibly empty.
    FenceOpen(&'a str),
    FenceClose,
}

/// A line of prose with its markers removed.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Prose {
    pub text: String,
    pub marks: Vec<(Range<usize>, Emphasis)>,
    pub heading: bool,
    /// Bytes of `text` taken by the indent and marker of a list item.
    pub lead: usize,
    /// The marker of that list item is a bullet, not a number.
    pub bullet: bool,
    // (source start, display start, length) of each copied run. Links are found in
    // the source, so their ranges have to be moved onto the displayed text.
    runs: Vec<(usize, usize, usize)>,
}

impl Prose {
    pub fn display_range(&self, source: Range<usize>) -> Range<usize> {
        let start = self.display_offset(source.start, false);
        start..self.display_offset(source.end, true).max(start)
    }

    fn display_offset(&self, source: usize, is_end: bool) -> usize {
        for &(from, to, length) in &self.runs {
            if source < from {
                return to;
            }
            if source < from + length || (is_end && source == from + length) {
                return to + source - from;
            }
        }
        self.text.len()
    }

    fn copy(&mut self, line: &str, source: Range<usize>) {
        if source.is_empty() {
            return;
        }
        self.runs
            .push((source.start, self.text.len(), source.len()));
        self.text.push_str(&line[source]);
    }
}

pub(super) fn row<'a>(line: &'a str, fence: &mut Option<Fence>) -> Row<'a> {
    let unindented = line.trim_start_matches(' ');
    let indent = line.len() - unindented.len();
    let mark = unindented.bytes().next().unwrap_or_default();
    let length = if matches!(mark, b'`' | b'~') {
        unindented.bytes().take_while(|byte| *byte == mark).count()
    } else {
        0
    };
    let is_fence = length >= 3;
    let rest = if is_fence {
        unindented[length..].trim()
    } else {
        ""
    };
    match fence {
        Some(open) if is_fence && mark == open.mark && length >= open.length && rest.is_empty() => {
            *fence = None;
            Row::FenceClose
        }
        Some(open) => {
            let own = indent.min(open.indent);
            Row::Code(&line[own..])
        }
        None if is_fence && !(mark == b'`' && rest.contains('`')) => {
            *fence = Some(Fence {
                mark,
                length,
                indent,
            });
            Row::FenceOpen(rest)
        }
        None => Row::Prose(prose(line)),
    }
}

fn prose(line: &str) -> Prose {
    let bytes = line.as_bytes();
    let mut prose = Prose::default();
    let mut index = 0;
    let unindented = line.trim_start_matches(' ');
    let indent = line.len() - unindented.len();
    let hashes = unindented.bytes().take_while(|byte| *byte == b'#').count();
    if indent <= 3 && (1..=6).contains(&hashes) && unindented[hashes..].starts_with(' ') {
        prose.heading = true;
        index = line.len() - unindented[hashes..].trim_start().len();
    } else if let Some((marker, bullet)) = list_marker(unindented) {
        prose.lead = indent + marker;
        prose.bullet = bullet;
    }
    let mut copied = index;
    // Display offset where the open bold run began, and where its closer is.
    let mut strong: Option<(usize, usize)> = None;
    while index < bytes.len() {
        match bytes[index] {
            b'`' => match code_span(bytes, index) {
                Some(end) => {
                    prose.copy(line, copied..index);
                    let from = prose.text.len();
                    prose.copy(line, index..end);
                    prose.marks.push((from..prose.text.len(), Emphasis::Code));
                    index = end;
                    copied = end;
                }
                None => {
                    index += bytes[index..]
                        .iter()
                        .take_while(|byte| **byte == b'`')
                        .count()
                }
            },
            b'*' if bytes.get(index + 1) == Some(&b'*') => {
                match strong {
                    Some((from, closer)) if closer == index => {
                        prose.copy(line, copied..index);
                        prose.marks.push((from..prose.text.len(), Emphasis::Strong));
                        strong = None;
                        copied = index + 2;
                    }
                    None => {
                        if let Some(closer) = strong_closer(bytes, index + 2) {
                            prose.copy(line, copied..index);
                            strong = Some((prose.text.len(), closer));
                            copied = index + 2;
                        }
                    }
                    Some(_) => {}
                }
                index += 2;
            }
            _ => index += 1,
        }
    }
    prose.copy(line, copied..bytes.len());
    prose
}

/// The bytes of the marker that opens a list item, with its space, and whether it
/// is a bullet.
fn list_marker(text: &str) -> Option<(usize, bool)> {
    let bytes = text.as_bytes();
    let digits = bytes
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    let (marker, bullet) = match bytes.first()? {
        b'-' | b'*' | b'+' => (1, true),
        _ if (1..=9).contains(&digits) && matches!(bytes.get(digits), Some(b'.' | b')')) => {
            (digits + 1, false)
        }
        _ => return None,
    };
    let rest = text.get(marker..)?;
    (rest.starts_with(' ') && !rest.trim().is_empty()).then_some((marker + 1, bullet))
}

/// A parsed Markdown table: a header row and zero or more body rows.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Table {
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

/// A run of source lines that is either a table block or plain prose.
pub(super) enum Block {
    Table(Table),
    Prose(String),
}

/// Splits a reply into table blocks and prose runs. A table block is a header
/// line, a separator line (`| --- | --- |`), and any number of body lines, all
/// containing `|`. Anything else stays prose.
pub(super) fn blocks(text: &str) -> Vec<Block> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut out = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        if let Some((table, consumed)) = parse_table(&lines[index..]) {
            out.push(Block::Table(table));
            index += consumed;
        } else {
            // Collect a run of non-table lines as one prose block.
            let start = index;
            while index < lines.len() && parse_table(&lines[index..]).is_none() {
                index += 1;
            }
            out.push(Block::Prose(lines[start..index].join("\n")));
        }
    }
    out
}

/// Parses a table starting at the first line of `lines`, if one is there.
/// Returns the table and how many source lines it consumed.
fn parse_table(lines: &[&str]) -> Option<(Table, usize)> {
    let header = table_cells(lines.first()?)?;
    let separator = table_separator(lines.get(1)?)?;
    if header.len() != separator.len() {
        return None;
    }
    let mut rows = Vec::new();
    let mut consumed = 2;
    while consumed < lines.len() {
        let Some(cells) = table_cells(lines[consumed]) else {
            break;
        };
        rows.push(cells);
        consumed += 1;
    }
    Some((Table { header, rows }, consumed))
}

/// The cells of a table row, or `None` if the line is not a table row.
fn table_cells(line: &str) -> Option<Vec<String>> {
    let trimmed = line.trim();
    if !trimmed.contains('|') {
        return None;
    }
    let cells: Vec<String> = trimmed
        .trim_matches('|')
        .split('|')
        .map(|cell| cell.trim().to_owned())
        .collect();
    if cells.is_empty() {
        return None;
    }
    // A row with a single cell and no pipes is not a table row.
    if cells.len() == 1 && !trimmed.contains('|') {
        return None;
    }
    Some(cells)
}

/// The cells of a separator line (`| --- | :---: |`), or `None` if not a separator.
fn table_separator(line: &str) -> Option<Vec<String>> {
    let trimmed = line.trim();
    if !trimmed.contains('|') && !trimmed.contains('-') {
        return None;
    }
    let cells: Vec<String> = trimmed
        .trim_matches('|')
        .split('|')
        .map(|cell| cell.trim().to_owned())
        .collect();
    if cells.is_empty() {
        return None;
    }
    for cell in &cells {
        let stripped = cell.replace(':', "").replace('-', "");
        if !stripped.is_empty() || cell.is_empty() {
            return None;
        }
    }
    Some(cells)
}

/// The end of the code span that opens at `start`, if it closes on this line.
fn code_span(bytes: &[u8], start: usize) -> Option<usize> {
    let ticks = bytes[start..]
        .iter()
        .take_while(|byte| **byte == b'`')
        .count();
    let mut index = start + ticks;
    while index < bytes.len() {
        if bytes[index] != b'`' {
            index += 1;
            continue;
        }
        let run = bytes[index..]
            .iter()
            .take_while(|byte| **byte == b'`')
            .count();
        if run == ticks {
            return Some(index + run);
        }
        index += run;
    }
    None
}

/// Where the `**` that closes a bold run opened just before `start` sits. The run
/// has to begin and end on text, and code spans inside it are skipped.
fn strong_closer(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes
        .get(start)
        .is_none_or(|byte| byte.is_ascii_whitespace() || *byte == b'*')
    {
        return None;
    }
    let mut index = start;
    while index < bytes.len() {
        match bytes[index] {
            b'`' => {
                index = code_span(bytes, index).unwrap_or_else(|| {
                    index
                        + bytes[index..]
                            .iter()
                            .take_while(|byte| **byte == b'`')
                            .count()
                })
            }
            b'*' if bytes.get(index + 1) == Some(&b'*') => {
                if !bytes[index - 1].is_ascii_whitespace() {
                    return Some(index);
                }
                index += 2;
            }
            _ => index += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(line: &str) -> Prose {
        match row(line, &mut None) {
            Row::Prose(prose) => prose,
            _ => panic!("{line:?} is not prose"),
        }
    }

    #[test]
    fn bold_markers_go_and_code_keeps_its_backticks() {
        let prose = read("Run **cargo test** then `git status` and **`both`** here");
        assert_eq!(
            prose.text,
            "Run cargo test then `git status` and `both` here"
        );
        let marked: Vec<_> = prose
            .marks
            .iter()
            .map(|(range, emphasis)| (&prose.text[range.clone()], *emphasis))
            .collect();
        assert_eq!(
            marked,
            [
                ("cargo test", Emphasis::Strong),
                ("`git status`", Emphasis::Code),
                ("`both`", Emphasis::Code),
                ("`both`", Emphasis::Strong),
            ]
        );
        // A link found in the source lands on the same words in the display.
        let source = "Run **cargo test** then `git status`";
        let link = source.find("cargo").unwrap()..source.find(" then").unwrap();
        assert_eq!(&prose.text[prose.display_range(link)], "cargo test");
    }

    #[test]
    fn markers_that_do_not_pair_stay_as_written() {
        for line in [
            "2 ** 8 is 256",
            "a ** b ** c",
            "an **unfinished thought",
            "one ` stray tick",
            "snake_case_name and *single* stars",
            "**",
        ] {
            let prose = read(line);
            assert_eq!(prose.text, line);
            assert!(prose.marks.is_empty(), "{line}");
        }
        // Stars inside code are code.
        assert_eq!(read("`a ** b` and **c**").text, "`a ** b` and c");
    }

    #[test]
    fn headings_lose_their_hashes() {
        let prose = read("## Next steps");
        assert!(prose.heading);
        assert_eq!(prose.text, "Next steps");
        assert!(!read("#hashtag").heading);
        assert!(!read("####### seven").heading);
    }

    #[test]
    fn fences_hold_code_until_a_matching_fence_closes_them() {
        let source =
            "Before\n  ```rust\n  fn main() {}\n    // **not bold**\n  ~~~\n  ```\nAfter `x`";
        let mut fence = None;
        let rows: Vec<String> = source
            .split('\n')
            .map(|line| match row(line, &mut fence) {
                Row::Prose(prose) => format!("prose:{}", prose.text),
                Row::Code(code) => format!("code:{code}"),
                Row::FenceOpen(language) => format!("open:{language}"),
                Row::FenceClose => "close".into(),
            })
            .collect();
        assert_eq!(
            rows,
            [
                "prose:Before",
                "open:rust",
                "code:fn main() {}",
                "code:  // **not bold**",
                "code:~~~",
                "close",
                "prose:After `x`",
            ]
        );
        // A reply still streaming has not closed its fence yet.
        let mut open = None;
        assert!(matches!(row("```", &mut open), Row::FenceOpen("")));
        assert!(matches!(
            row("let x = 1;", &mut open),
            Row::Code("let x = 1;")
        ));
        // Three backticks around text on one line are a code span.
        assert!(matches!(row("```inline```", &mut None), Row::Prose(_)));
    }

    #[test]
    fn tables_are_parsed_into_header_and_rows() {
        let text = "| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |";
        let blocks = blocks(text);
        assert_eq!(blocks.len(), 1);
        match &blocks[0] {
            Block::Table(table) => {
                assert_eq!(table.header, ["A", "B"]);
                assert_eq!(table.rows, [["1", "2"], ["3", "4"]]);
            }
            _ => panic!("expected a table"),
        }
    }

    #[test]
    fn a_table_block_is_separated_from_prose() {
        let text = "Before\n| A | B |\n| --- | --- |\n| 1 | 2 |\nAfter";
        let blocks = blocks(text);
        assert_eq!(blocks.len(), 3);
        assert!(matches!(&blocks[0], Block::Prose(s) if s == "Before"));
        assert!(matches!(&blocks[1], Block::Table(_)));
        assert!(matches!(&blocks[2], Block::Prose(s) if s == "After"));
    }

    #[test]
    fn a_line_with_a_single_pipe_is_not_a_table() {
        let text = "a | b";
        let blocks = blocks(text);
        assert_eq!(blocks.len(), 1);
        assert!(matches!(&blocks[0], Block::Prose(_)));
    }

    #[test]
    fn lines_starting_with_multibyte_utf8_do_not_panic() {
        for line in [
            "ż",
            "Żółć i gęśla jaźń",
            "  środowisko **testowe** i `ż`",
            "— myślnik",
            "🚀 start",
        ] {
            let prose = read(line);
            assert!(!prose.text.is_empty(), "{line}");
        }

        let mut fence = None;
        assert!(matches!(row("```", &mut fence), Row::FenceOpen("")));
        assert!(matches!(row("ż = 1", &mut fence), Row::Code("ż = 1")));
        assert!(matches!(row("  Żółw", &mut fence), Row::Code("  Żółw")));
        assert!(matches!(row("```", &mut fence), Row::FenceClose));
    }
}
