# Clarifying questions and private credentials

In Plan and Build modes, the model can pause an interactive chat to ask you a question. In Managed mode its policy must grant `ask_user`. The terminal shows the question and opens an answer field. Enter a response and press Enter to continue the turn. The model receives your answer. For example, it might ask which audience to address before drafting a release announcement. Use the private credential prompt for API keys and other secrets.

## Store a credential for this chat

Run `/vault set NAME` and enter the value in the masked field. For example, `/vault set OPENAI_API_KEY` opens the prompt for that name. Check the displayed profile and destination before submitting a key. This command also works before the model can authenticate its first request. The command line takes the name only.

| Command | Action |
| --- | --- |
| `/vault set NAME` | Open a masked input field to store a value for the active profile and destination. |
| `/vault list` | Inspect the stored entries for the active scope. |
| `/vault forget NAME` | Remove the named entry from that scope. |

The model can also request a credential by name and explain why it needs it. In Managed mode its policy must allow both `request_secret` and that name in `vault_keys`. The host displays that reason and the target before taking input. Press Enter to submit a nonempty value. Esc, Ctrl+C, Ctrl+D or an empty submission declines the request. The secret field masks the value as you type or paste. The model receives an opaque `vault://` reference on success. Replacing the value creates a new reference. A reference does not reveal the value or provide a general-purpose way to retrieve it.

The vault lives in TurnQ’s process memory. If the name matches the selected HTTP profile’s API key variable, the host can use the value for authentication to that profile’s bound destination. This applies to the `openai-compatible` profile with `api_key_env` configured, and the native OpenAI and Anthropic API profiles. The matching vault credential takes precedence over that environment variable for the request. CLI, plugin, managed GGUF and `local-openai-compatible` profiles do not consume vault credentials. Other stored values remain private. TurnQ keeps entered values out of the parent model conversation, plugin RPC, logs, saved conversation files and OS environment. Worker sessions do not share the parent vault. Starting a new conversation, resuming a saved conversation, or exiting discards the stored values.

## Configuration and model interfaces

The bundled `turnq/vault` extension is enabled for suitable interactive chats by default. Set `vault = false` on a profile to disable credential entry through the model or `/vault set`. The user can still list and forget existing entries. To choose a trusted replacement, set `vault_plugin = "plugins/my-vault/turnq-plugin.toml"` on that profile.

Tool-capable parent profiles can call `ask_user` with `{"question":"Which audience should I address?"}` or `request_secret` with `{"name":"OPENAI_API_KEY","reason":"Authenticate the next request to the selected API profile."}`. With native tools disabled, the model can request the same interactions as an entire two-line answer. It places `TURNQ_ASK` or `TURNQ_SECRET` on the first line and the corresponding JSON object on the second. The host prefixes the JSON result with `TURNQ_ASK_RESULT` or `TURNQ_SECRET_RESULT` for the model’s next step. A successful question returns `{"answer":"…"}`. A successful credential request returns `{"reference":"vault://…"}`. Declining returns `{"status":"declined"}`. Interactive prompts require a terminal that can take input during the turn. Piped scripts and delegated workers do not read answers from stdin.

A replacement plugin negotiates the stdio extension protocol. It receives `vault/request` with only the requested name and reason, and can approve that pair or reject the request. The host owns the input field, scope, value and reference. Names use ASCII letters, digits and underscores, start with a letter or underscore, and contain at most 128 characters. The reason is nonempty single-line text up to 512 UTF-8 bytes. [Extension transport and handshake](protocol.md)
