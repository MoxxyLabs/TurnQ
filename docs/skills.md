# Skills

A skill is a directory containing a `SKILL.md` file. TurnQ reads the file's YAML front matter and supplies its Markdown instructions to the model when the skill is selected. See the [release notes example](../examples/skills/release-notes/SKILL.md).

## Configure a skill

Add the `SKILL.md` file, its directory, or a collection directory to a profile. TurnQ looks for a collection's skills in the immediate child directories. Relative paths resolve from the configuration file's directory.

```toml
[profiles.local]
provider = "llama.cpp"
base_url = "http://127.0.0.1:8080/v1"
model = "chat"
skills = ["./skills"]
```

```markdown
---
name: release-notes
description: >-
  Turn a list of changes into concise release notes for users.
  Use when asked to draft or review a changelog entry.
---

Start with a short summary of user-visible changes.
```

Use a unique `name` with up to 64 lowercase letters, digits and single separating dashes. The `description` is a string with up to 1,024 characters. YAML supports quoted strings, folded and literal blocks, and extra keys such as `metadata`. TurnQ uses `name` and `description` and applies the Markdown body as written. A profile can load up to 32 skills. Each document is limited to 64 KiB, including up to 8 KiB of front matter. A collection directory can contain up to 512 entries. TurnQ opens child directories directly in the collection and confines each `SKILL.md` to its own directory.

## Select or discover a skill

In a session, `/skills` lists available skills. `/skill release-notes Draft notes from these fixes` applies one skill to that turn. In a script, use the matching CLI commands.

```sh
turnq skills list --profile local
turnq run --profile local --skill release-notes "Draft notes from these fixes"
```

On a profile with `tools = true` and a tool-capable model, TurnQ also exposes a built-in `load_skill` tool. Its schema lists available names and descriptions so the model can request the instructions it needs. Each request accepts one configured name. Audio, images, referenced files, and scripts are outside this interface. The loader reads only the configured `SKILL.md` files, and extra front matter fields grant no permissions. The model's existing tool settings still apply.

The instructions are scoped to the current turn. On a remote or process-provider profile, the selected model receives the instructions as part of the current turn. TurnQ retains the resulting conversation and removes the `load_skill` instruction payload from retained history.
