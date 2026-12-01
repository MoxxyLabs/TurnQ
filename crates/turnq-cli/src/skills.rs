use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::config::Profile;

const MAX_SKILLS: usize = 32;
const MAX_ROOT_ENTRIES: usize = 512;
const MAX_SKILL_BYTES: usize = 64 << 10;
const MAX_HEADER_BYTES: usize = 8 << 10;
const SKILL_FILE: &str = "SKILL.md";
pub(crate) const TOOL_NAME: &str = "load_skill";

pub(crate) struct Skill {
    pub description: String,
    pub instructions: String,
}

#[derive(Deserialize)]
struct Metadata {
    name: String,
    description: String,
}

pub(crate) fn inventory(profile: &Profile) -> Result<BTreeMap<String, Skill>, String> {
    inventory_paths(&profile.skills)
}

fn inventory_paths(paths: &[PathBuf]) -> Result<BTreeMap<String, Skill>, String> {
    if paths.len() > MAX_SKILLS {
        return Err(format!(
            "A profile can configure up to {MAX_SKILLS} skill paths."
        ));
    }
    let mut skills = BTreeMap::new();
    for path in paths {
        let files =
            skill_files(path).map_err(|error| format!("Skills {}: {error}", path.display()))?;
        if files.len() > MAX_SKILLS - skills.len() {
            return Err(format!("A profile can include up to {MAX_SKILLS} skills."));
        }
        for file in files {
            let (name, skill) =
                read_skill(&file).map_err(|error| format!("Skill {}: {error}", file.display()))?;
            if skills.insert(name.clone(), skill).is_some() {
                return Err(format!("Duplicate skill name {name:?}."));
            }
        }
    }
    Ok(skills)
}

pub(crate) fn selected(profile: &Profile, name: &str) -> Result<Skill, String> {
    inventory(profile)?.remove(name).ok_or_else(|| {
        format!(
            "Unknown skill {name:?}. List the profile's skills with /skills or turnq skills list."
        )
    })
}

pub(crate) fn tool_definition(skills: &BTreeMap<String, Skill>) -> Option<Value> {
    if skills.is_empty() {
        return None;
    }
    let names: Vec<_> = skills.keys().collect();
    let catalog = skills
        .iter()
        .map(|(name, skill)| {
            let summary: String = skill.description.chars().take(240).collect();
            format!("{name} — {summary}")
        })
        .collect::<Vec<_>>()
        .join("\n");
    Some(json!({"type": "function", "function": {
        "name": TOOL_NAME,
        "description": "Read a skill's instructions for the current turn. Choose a skill that matches the user's request.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string", "enum": names, "description": catalog}},
            "required": ["name"],
            "additionalProperties": false
        }
    }}))
}

pub(crate) fn tool_call(
    skills: &BTreeMap<String, Skill>,
    arguments: &Value,
) -> Result<Value, String> {
    let name = arguments
        .as_object()
        .filter(|fields| fields.len() == 1)
        .and_then(|fields| fields.get("name"))
        .and_then(Value::as_str)
        .ok_or("load_skill requires an object with one name string.")?;
    let skill = skills.get(name).ok_or_else(|| {
        format!("Unknown skill {name:?}. Choose a name from the available skills.")
    })?;
    Ok(json!({"content": [{"type": "text", "text": skill.instructions}]}))
}

fn skill_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    let metadata = fs::metadata(path).map_err(|error| error.to_string())?;
    if metadata.is_file() && path.file_name().is_some_and(|name| name == SKILL_FILE) {
        return Ok(vec![path.to_owned()]);
    }
    if !metadata.is_dir() {
        return Err(
            "Expected a skill directory, a collection directory, or a SKILL.md file.".into(),
        );
    }
    let direct = path.join(SKILL_FILE);
    if has_entry(&direct).map_err(|error| error.to_string())? {
        return Ok(vec![direct]);
    }
    let mut files = Vec::new();
    let children = fs::read_dir(path).map_err(|error| error.to_string())?;
    for (index, child) in children.enumerate() {
        if index == MAX_ROOT_ENTRIES {
            return Err(format!(
                "A skill collection can contain up to {MAX_ROOT_ENTRIES} entries."
            ));
        }
        let child = child.map_err(|error| error.to_string())?;
        if child
            .file_type()
            .map_err(|error| error.to_string())?
            .is_dir()
        {
            let file = child.path().join(SKILL_FILE);
            if has_entry(&file).map_err(|error| error.to_string())? {
                files.push(file);
                if files.len() > MAX_SKILLS {
                    return Err(format!("A profile can include up to {MAX_SKILLS} skills."));
                }
            }
        }
    }
    if files.is_empty() {
        return Err(
            "No SKILL.md found in this directory or its immediate child directories.".into(),
        );
    }
    files.sort_unstable();
    Ok(files)
}

fn has_entry(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn read_skill(file: &Path) -> Result<(String, Skill), String> {
    let root = file
        .parent()
        .ok_or("SKILL.md requires a parent directory.")?
        .canonicalize()
        .map_err(|error| error.to_string())?;
    let path = file
        .canonicalize()
        .map_err(|error| format!("cannot resolve SKILL.md ({error})"))?;
    if path.parent() != Some(&root) {
        return Err("SKILL.md must stay within the configured directory.".into());
    }
    let metadata = fs::metadata(&path).map_err(|error| error.to_string())?;
    if !metadata.is_file() || metadata.len() > MAX_SKILL_BYTES as u64 {
        return Err("SKILL.md must be a regular file of up to 64 KiB.".into());
    }
    let mut text = String::new();
    File::open(path)
        .map_err(|error| error.to_string())?
        .take((MAX_SKILL_BYTES + 1) as u64)
        .read_to_string(&mut text)
        .map_err(|error| format!("cannot read SKILL.md as UTF-8 ({error})"))?;
    if text.len() > MAX_SKILL_BYTES {
        return Err("SKILL.md exceeds 64 KiB.".into());
    }
    parse_skill(&text)
}

fn parse_skill(text: &str) -> Result<(String, Skill), String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text.split_inclusive('\n');
    let first = lines
        .next()
        .filter(|line| is_delimiter(line))
        .ok_or("SKILL.md must begin with YAML front matter delimited by --- lines.")?;
    let start = first.len();
    let mut end = start;
    for line in lines {
        if is_delimiter(line) {
            let header = &text[start..end];
            let body = &text[end + line.len()..];
            return parse_sections(header, body);
        }
        end += line.len();
        if end - start > MAX_HEADER_BYTES {
            return Err("SKILL.md front matter exceeds 8 KiB.".into());
        }
    }
    Err("SKILL.md front matter needs a closing --- line.".into())
}

fn is_delimiter(line: &str) -> bool {
    line.trim_end_matches(['\r', '\n', ' ', '\t']) == "---"
}

fn parse_sections(header: &str, body: &str) -> Result<(String, Skill), String> {
    let Metadata { name, description } = serde_yaml_ng::from_str(header).map_err(|error| {
        let location = error.location().map_or_else(String::new, |location| {
            format!(" at line {}", location.line() + 1)
        });
        format!("Invalid SKILL.md YAML{location}. Name and description must be strings.")
    })?;
    if name.is_empty()
        || name.len() > 64
        || name.starts_with('-')
        || name.ends_with('-')
        || name.contains("--")
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err("Skill name must contain 1 to 64 lowercase letters, digits or single separating dashes.".into());
    }
    let description = description.split_whitespace().collect::<Vec<_>>().join(" ");
    if description.is_empty()
        || description.chars().count() > 1024
        || description.chars().any(char::is_control)
    {
        return Err("Skill description must contain 1 to 1024 printable characters.".into());
    }
    let instructions = body.trim_matches(['\n', '\r']);
    if instructions.trim().is_empty() {
        return Err("SKILL.md requires instructions after its front matter.".into());
    }
    Ok((
        name,
        Skill {
            description,
            instructions: instructions.to_owned(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_portable_yaml_and_leaves_the_markdown_body_intact() {
        let (name, skill) = parse_skill(concat!(
            "\u{feff}---\r\nname: 'release-notes'\r\n",
            "description: >-\r\n  Draft a release: summarize\r\n  impact and tests.\r\n",
            "metadata:\r\n  version: 1\r\nallowed-tools: Bash\r\n",
            "---\r\n\r\n# Instructions\r\n\r\n```sh\r\ncommand example\r\n```\r\n"
        ))
        .unwrap();
        assert_eq!(name, "release-notes");
        assert_eq!(
            skill.description,
            "Draft a release: summarize impact and tests."
        );
        assert_eq!(
            skill.instructions,
            "# Instructions\r\n\r\n```sh\r\ncommand example\r\n```"
        );
    }

    #[test]
    fn rejects_invalid_front_matter_and_empty_instructions() {
        for invalid in [
            "name: skill\ndescription: sample\n---\nBody",
            "---\nname: MixedCase\ndescription: sample\n---\nBody",
            "---\nname: skill\ndescription: [a, b]\n---\nBody",
            "---\nname: skill\ndescription: sample\n---\n\n",
        ] {
            assert!(parse_skill(invalid).is_err());
        }
        assert!(parse_skill(&format!("---\n{}\n---\nBody", "a".repeat(MAX_HEADER_BYTES))).is_err());
    }
}
