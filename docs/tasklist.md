# Plan, build and track a checklist

Start with `/mode plan` when you want the model to investigate a request and propose steps. Use `/mode build` when you want it to carry out the work. New conversations start in Build mode. The user controls the mode, including when a checklist finishes. For a profile with an explicit capability policy, use `/mode managed`. [Managed mode](managed.md)

```text
/mode plan Review the onboarding copy and propose three edits.
/tasks
/mode build Apply the first approved edit.
/mode
```

Enter `/mode` to see the active mode and available choices. Use `/mode plan` or `/mode build` on its own to switch before writing a prompt. In Plan mode the model can read selected skills, call the profile’s native tools declared read-only and use enabled subagents, subject to the profile’s capabilities. TurnQ withholds MCP tools and the persistent statusline editing tool. Delegated workers inherit Plan mode. Build mode restores the configured tools and keeps the checklist. Configured plugins and hooks run as local processes with their usual operating system permissions.

## Work with the checklist

`/mode plan` enables checklist use for the conversation. To enable it when a conversation starts, add `tasklist = true` to the active profile in your configuration. You can also start a checklist by adding a task manually in Build mode. `/tasks` displays the full list and its summary.

```text
/tasks add Review the first-run instructions
/tasks add Rewrite the installation example
/tasks start 1
/tasks done 1
/tasks summary Instructions checked. The example still needs a Windows command.
```

| Command | Action |
| --- | --- |
| `/tasks create TITLE` | Start an empty list with its first item. |
| `/tasks add TITLE` | Append a pending item and assign it an ID. |
| `/tasks start ID`, `/tasks done ID`, `/tasks reopen ID` | Mark one or more IDs in progress, done or pending. Separate IDs with spaces. |
| `/tasks set ID STATUS` | Set the state to `pending`, `in_progress` or `done`. |
| `/tasks rename ID TITLE`, `/tasks remove ID` | Edit or remove an item. |
| `/tasks summary TEXT` | Update the short progress summary. |
| `/tasks clear` | Clear the checklist. |

While tasks remain pending or in progress, a wide terminal shows them in the right rail, with in-progress tasks first and a count of completed items. A pinned extension can share that column when space permits. On a narrow terminal, one progress line shows the count and current task.

When the last active task is complete, the checklist releases its space automatically. If the model completes the list, a completion summary appears in the transcript. Use `/tasks` at any time to see the full list and task IDs, including completed items. Use `/tasks reopen ID` to return an item to the active list.

A saved conversation retains the checklist and mode. IDs remain stable as items change state or are removed. A list can hold 64 items, including completed ones. A title can contain up to 512 UTF-8 bytes and the summary up to 2048 bytes.

## Model and plugin interfaces

With `tools = true`, an enabled profile exposes a native `tasklist` function. A model on a text-only tool interface can issue the same request by producing the following two lines as its complete response.

```text
TURNQ_TASKLIST
{"op":"add","tasks":["Review the first-run instructions","Rewrite the installation example"]}
```

The host feeds the result back to the model for its next generation step. On the text protocol, the result begins with `TURNQ_TASKLIST_RESULT` followed by a newline and JSON. The model can list or update the checklist in either Plan or Build mode.

The bundled extension is `turnq/tasklist`. Set `tasklist_plugin = "plugins/my-list/turnq-plugin.toml"` under a profile to select a trusted replacement. A plugin can order the rows and generate a progress summary. The host checks that it applied the requested edit and retained the expected IDs and task contents. The extension uses the standard stdio handshake and implements `tasks/apply`. The host supplies the current state and an update, and the extension returns the resulting state.

```json
{"state":{"next_id":1,"tasks":[],"summary":null},"update":{"op":"add","tasks":["Review the first-run instructions"]}}
```

```json
{"state":{"next_id":2,"tasks":[{"id":1,"title":"Review the first-run instructions","status":"pending"}],"summary":null}}
```

Supported operations are `list`, `add`, `create`, `set`, `rename`, `remove`, `clear` and `summary`. For `add` and `create`, supply a `tasks` array of titles. For `set`, supply `status` with either an `id` or an `ids` array. Use `id` and `title` for `rename`, `id` for `remove` and `text` for `summary`. Each item has a positive integer ID below `next_id`. Removing items or clearing the list preserves the next available ID.

A model-driven change emits a JSONL `tasklist.updated` event during the turn with `next_id`, `tasks` and `summary` alongside the normal event envelope. The event describes the resulting checklist. A manual edit updates the interface directly. [Plugin and turn event protocol](protocol.md)
