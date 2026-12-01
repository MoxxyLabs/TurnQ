# Slash actions and prompt hooks

A trusted TurnQ process plugin can add slash actions to the terminal or transform the current user prompt before generation. Choose which features to enable per profile. The [Prompt Style example](../examples/prompt-style/) implements both.

## Enable an extension

```toml
[[profiles.local.extensions]]
manifest = "./extensions/prompt-style/turnq-plugin.toml"
actions = true
prompt_hook = true
```

Both flags default to `false`. List only packages you trust. Extension executables run with your OS permissions. The actions flag enables the plugin's custom commands in the terminal. The prompt hook flag lets that executable receive and replace the current user text on each turn. The hook receives the output of the previous hook when the profile enables multiple hooks. The host calls hooks in configuration order. Profile instructions, skill bodies, conversation history and tool results are outside the hook request.

## Plugin protocol

Follow the [shared manifest and stdio transport](protocol.md) and include `extension` in the manifest's `kinds` array. The plugin returns the same kind or kinds from `initialize`. The host opens a process per call, completes the same handshake as a tool plugin and enforces a 30-second call deadline. Use JSON-RPC errors for rejected requests.

| Method | Request `params` | Success `result` |
| --- | --- | --- |
| `actions/list` | `{}` | `{"actions":[{"name":"style","description":"Preview the style."}]}` |
| `actions/call` | `{"name":"style","text":"Preview text"}` | `{"text":"Answer concisely. Preview: Preview text"}` |
| `hooks/prompt` | `{"prompt":"Draft a heading"}` | `{"prompt":"Answer concisely.\n\nDraft a heading"}` |

Define each slash action name without the slash. It can contain up to 32 lowercase letters, digits and dashes. Its description is a single line of up to 160 characters. Names must be unique within the profile, including TurnQ's built-in commands. The terminal includes the enabled actions in its command list. TurnQ passes the text after the action name or an empty string and displays the returned text in the console. An action produces no model turn.

The host accepts up to eight extension packages and 64 actions per profile. Action input and output and prompt-hook input and output are each limited to 64 KiB. Return a nonempty prompt from a hook. A failed hook stops the turn and reports the error before the provider receives the prompt.
