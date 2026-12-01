# Slash actions and prompt hooks

A trusted TurnQ process plugin can add slash actions to the terminal or transform the current user prompt before generation. Actions can show plain text, add a context rail, or open a modal. Choose which features to enable per profile. [Prompt Style example](../examples/prompt-style/)

## Enable an extension

```toml
[[profiles.local.extensions]]
manifest = "./extensions/prompt-style/turnq-plugin.toml"
actions = true
prompt_hook = true
```

Both flags default to `false`. List only packages you trust. Extension executables run with your OS permissions. The actions flag enables the plugin's custom commands in the terminal. The prompt hook flag lets that executable receive and replace the current user text on each turn. The hook receives the output of the previous hook when the profile enables multiple hooks. The host calls hooks in configuration order. Profile instructions, skill bodies, conversation history and tool results are outside the hook request. For an image prompt, the hook receives its text with markers such as `[Image#1]`. Preserve each attached marker exactly once. TurnQ inserts the image at that position after the hooks complete.

## Plugin protocol

Follow the [shared manifest and stdio transport](protocol.md) and include `extension` in the manifest's `kinds` array. The plugin returns the same kind or kinds from `initialize`. The host opens a process per call, completes the same handshake as a tool plugin and enforces a 30-second call deadline. Use JSON-RPC errors for rejected requests.

| Method | Request `params` | Success `result` |
| --- | --- | --- |
| `actions/list` | `{}` | `{"actions":[{"name":"style","description":"Preview the style."}]}` |
| `actions/call` | `{"name":"style","text":"Preview text"}` | `{"text":"Answer concisely. Preview: Preview text"}` |
| `hooks/prompt` | `{"prompt":"Draft a heading"}` | `{"prompt":"Answer concisely.\n\nDraft a heading"}` |

Define each slash action name without the slash. It can contain up to 32 lowercase letters, digits and dashes. Its description is a single line of up to 160 characters. Names must be unique within the profile, including TurnQ's built-in commands. The terminal includes the enabled actions in its command list. TurnQ passes the text after the action name or an empty string. An action produces no model turn.

## Action presentations

Use the existing `{"text":"..."}` result to display ordinary console text. An explicit `placement` selects structured presentation. Set it to `rail` to pin context beside the conversation or `modal` to open a dismissible view.

```json
{
  "placement": "rail",
  "title": "Review status",
  "text": "The notes are ready to review.",
  "fields": [{"label": "State", "value": "Ready"}],
  "sections": [{"title": "Next step", "text": "Check the changes before publishing."}]
}
```

Provide a title and at least one nonblank text, field, or section. `text`, `fields`, and `sections` may be omitted. Field and section order is preserved within each list. The host renders all strings as text. It rejects unknown properties in typed results, terminal control characters, empty labels and titles, malformed objects, and unsupported placements. `placement: "inline"` also accepts plain `text`.

Each field supplies exactly one of `value` (literal text) or `source` (a host value). For example, `{"label":"Estimated context","source":"context.percent"}` displays the active conversation’s estimated context utilization. Supported sources are `model`, `provider`, `adapter`, `context.used`, `context.limit`, and `context.percent`. The latter three use the same estimated input token count and configured budget as the chat header. `usage.input`, `usage.output`, and `usage.total` show the provider-reported token counts from the most recent completed turn’s last reported generation step. They show `Unavailable` until the provider supplies the corresponding counts. For compatible endpoints enable `include_usage = true`. Open panels refresh when the host updates the conversation or active adapter. The linear console prints a snapshot when the action runs. Bindings resolve inside TurnQ and require no additional calls to the plugin.

Wide terminals display a rail next to the conversation. When a checklist is active, it shares the right column with pinned extension context if there is enough room. On a short terminal, focusing the extension can give it the available panel space. Ctrl+F focuses it, and Esc returns to the composer. Narrow terminals show the equivalent context in an overlay. Use the arrow keys or Page Up and Page Down to scroll a focused view. Esc dismisses a modal or overlay and restores the composer. Linear and piped sessions print the title, text, label/value pairs, and sections as plain text. Panel content stays in the terminal and never becomes a model message.

An action can include up to 24 fields and 12 sections. Titles and labels are single lines of up to 160 UTF-8 bytes. Field values are single lines of up to 4 KiB. Text and section bodies can contain newlines. The combined size of all result strings is limited to 64 KiB.

The host accepts up to eight extension packages and 64 actions per profile. Action input and prompt-hook input and output are each limited to 64 KiB. Return a nonempty prompt from a hook. A failed hook stops the turn and reports the error before the provider receives the prompt.
