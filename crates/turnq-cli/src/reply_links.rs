use pulldown_cmark::{Event, Parser, Tag, TagEnd};
use reqwest::Url;
use std::io::{self, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct Link {
    pub bytes: Range<usize>,
    pub target: Arc<str>,
}

pub(crate) fn write_link(out: &mut dyn Write, target: &str, label: &str) -> io::Result<()> {
    write!(out, "\x1b]8;;{target}\x1b\\{label}\x1b]8;;\x1b\\")
}

fn working_directory() -> Option<Url> {
    std::env::current_dir()
        .ok()
        .and_then(|path| Url::from_directory_path(path).ok())
}

pub(crate) fn find(text: &str) -> Vec<Link> {
    let cwd = working_directory();
    let mut links = Vec::new();
    let mut link_depth = 0;
    let mut offset = 0;
    for (event, bytes) in Parser::new(text).into_offset_iter() {
        match event {
            Event::Start(Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. }) => {
                if link_depth == 0 {
                    bare_links(&text[offset..bytes.start], offset, cwd.as_ref(), &mut links);
                    offset = bytes.end;
                    if let Some(target) = target(&dest_url, cwd.as_ref()) {
                        links.push(Link { bytes, target });
                    }
                }
                link_depth += 1;
            }
            Event::End(TagEnd::Link | TagEnd::Image) => link_depth -= 1,
            _ => {}
        }
    }
    bare_links(&text[offset..], offset, cwd.as_ref(), &mut links);
    links
}

fn bare_links(text: &str, offset: usize, cwd: Option<&Url>, links: &mut Vec<Link>) {
    let mut start = 0;
    let separator = |ch: char| ch.is_whitespace() || matches!(ch, '<' | '>' | '"' | '\'' | '`');
    for piece in text.split_inclusive(separator) {
        let bare = piece.trim_end_matches(separator);
        let unquoted = bare.trim_start_matches(['(', '[', '{']);
        let from = offset + start + bare.len() - unquoted.len();
        let mut token = unquoted.trim_end_matches(['.', ',', ';', ':', '!', '?']);
        for (open, close) in [('(', ')'), ('[', ']'), ('{', '}')] {
            if token.ends_with(close) {
                let extra = token
                    .matches(close)
                    .count()
                    .saturating_sub(token.matches(open).count());
                let trailing = token.len() - token.trim_end_matches(close).len();
                token = &token[..token.len() - extra.min(trailing)];
            }
        }
        if let Some(target) = target(token, cwd) {
            links.push(Link {
                bytes: from..from + token.len(),
                target,
            });
        }
        start += piece.len();
    }
}

fn target(raw: &str, cwd: Option<&Url>) -> Option<Arc<str>> {
    if raw.is_empty() || raw.len() > 8192 || raw.chars().any(char::is_control) {
        return None;
    }
    // A terminal follows these on explicit activation. Never pass model-provided
    // OSC bytes, executable URI schemes, or network file shares to its launcher.
    let url = if raw
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("http://"))
        || raw
            .get(..8)
            .is_some_and(|s| s.eq_ignore_ascii_case("https://"))
    {
        let url = Url::parse(raw).ok()?;
        url.host_str()?;
        url
    } else {
        if raw.starts_with("//") || raw.starts_with("\\\\") {
            return None;
        }
        if !is_image(raw.split(['?', '#']).next()?) {
            return None;
        }
        let url = if cfg!(windows) && Path::new(raw).is_absolute() && !raw.starts_with('/') {
            Url::from_file_path(raw).ok()?
        } else {
            Url::options().base_url(cwd).parse(raw).ok()?
        };
        if url.scheme() != "file"
            || url.host_str().is_some()
            || url.path().starts_with("//")
            || !is_image(url.path())
        {
            return None;
        }
        url
    };
    Some(Arc::from(url.as_str()))
}

fn is_image(path: &str) -> bool {
    let Some((_, ext)) = path.rsplit_once('.') else {
        return false;
    };
    [
        "png", "jpg", "jpeg", "gif", "webp", "svg", "avif", "bmp", "tiff", "tif", "ico", "heic",
        "heif",
    ]
    .iter()
    .any(|allowed| ext.eq_ignore_ascii_case(allowed))
}

// A linear terminal cannot restyle earlier bytes. Buffer one candidate until its
// destination is known, including an angle-bracketed Markdown path with spaces.
pub(crate) struct StreamingLinks {
    word: String,
    angle: bool,
    literal: bool,
    cwd: Option<Url>,
}

impl StreamingLinks {
    pub fn new() -> Self {
        Self {
            word: String::new(),
            angle: false,
            literal: false,
            cwd: working_directory(),
        }
    }

    pub fn push(&mut self, out: &mut dyn Write, text: &str) -> io::Result<()> {
        for ch in text.chars() {
            if ch == '\n' || (ch.is_whitespace() && !self.angle) {
                self.finish(out)?;
                write!(out, "{ch}")?;
            } else if self.literal {
                write!(out, "{ch}")?;
            } else if ch == '(' && self.word.ends_with(']') {
                // Markdown's destination starts immediately after the label.
                self.finish(out)?;
                out.write_all(b"(")?;
            } else if ch == '<' || matches!(ch, '`' | '"') && !self.angle {
                self.finish(out)?;
                self.angle = ch == '<';
                write!(out, "{ch}")?;
            } else if ch == '>' && self.angle {
                self.flush_word(out, true)?;
                self.angle = false;
                write!(out, "{ch}")?;
            } else {
                self.word.push(ch);
                if self.word.len() > 8192 {
                    out.write_all(self.word.as_bytes())?;
                    self.word.clear();
                    self.angle = false;
                    self.literal = true;
                }
            }
        }
        Ok(())
    }

    pub fn finish(&mut self, out: &mut dyn Write) -> io::Result<()> {
        self.flush_word(out, false)?;
        self.angle = false;
        self.literal = false;
        Ok(())
    }

    fn flush_word(&mut self, out: &mut dyn Write, angle: bool) -> io::Result<()> {
        if self.word.is_empty() {
            return Ok(());
        }
        if angle {
            if let Some(target) = target(&self.word, self.cwd.as_ref()) {
                write_link(out, &target, &self.word)?;
            } else {
                out.write_all(self.word.as_bytes())?;
            }
        } else {
            let mut links = Vec::new();
            bare_links(&self.word, 0, self.cwd.as_ref(), &mut links);
            let mut start = 0;
            for link in links {
                out.write_all(&self.word.as_bytes()[start..link.bytes.start])?;
                write_link(out, &link.target, &self.word[link.bytes.clone()])?;
                start = link.bytes.end;
            }
            out.write_all(&self.word.as_bytes()[start..])?;
        }
        self.word.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_output_links_fragmented_destinations_and_preserves_surrounding_text() {
        let mut writer = StreamingLinks::new();
        writer.cwd = Some(Url::parse("file:///work/").unwrap());
        let mut output = Vec::new();
        for part in [
            "See [my ",
            "site](htt",
            "ps://example.org/a_(b)) and ![a plot](",
            "<plots/my ch",
            "art.png>)",
        ] {
            writer.push(&mut output, part).unwrap();
        }
        writer.finish(&mut output).unwrap();
        assert_eq!(String::from_utf8(output).unwrap(),
            "See [my site](\x1b]8;;https://example.org/a_(b)\x1b\\https://example.org/a_(b)\x1b]8;;\x1b\\) and ![a plot](<\x1b]8;;file:///work/plots/my%20chart.png\x1b\\plots/my chart.png\x1b]8;;\x1b\\>)");
    }

    #[test]
    fn prose_markdown_images_and_code_paths_have_destinations() {
        let text = "Visit https://example.org/a_(b). [docs](https://example.org/x)\n\n![图](<my plots/one.png>) and `a/b.jpg`.";
        let links = find(text);
        let labels: Vec<_> = links.iter().map(|link| &text[link.bytes.clone()]).collect();
        assert_eq!(
            labels,
            [
                "https://example.org/a_(b)",
                "[docs](https://example.org/x)",
                "![图](<my plots/one.png>)",
                "a/b.jpg"
            ]
        );
        assert_eq!(&*links[0].target, "https://example.org/a_(b)");
        assert!(links[2].target.starts_with("file:///"));
        assert!(links[2].target.ends_with("/my%20plots/one.png"));
        assert!(links[3].target.ends_with("/a/b.jpg"));
    }

    #[test]
    fn only_allow_web_and_local_image_destinations() {
        let cwd = Url::parse("file:///work/project/").unwrap();
        for unsafe_value in [
            "data:image/png,hello.png",
            "//server/private.png",
            "file://evil/x.jpg",
            "file:///etc/profile",
            "a.sh",
            "javascript:f.png",
            "https://example.org/\x1btarget",
            "\\\\evil\\remote.jpg",
        ] {
            assert!(target(unsafe_value, Some(&cwd)).is_none(), "{unsafe_value}");
        }
        assert_eq!(
            target("../out/chart.png", Some(&cwd)).as_deref(),
            Some("file:///work/out/chart.png")
        );
    }
}
