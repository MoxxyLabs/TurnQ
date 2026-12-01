# Managed mode

Use Managed mode when a conversation should work with a specific set of host capabilities and named resources. The policy belongs to the active profile. It also governs workers spawned by that conversation.

## Try a policy

Point an existing profile at a TOML policy file. A relative `managed_policy` path resolves from the configuration file’s directory.

```toml
[profiles.local]
# Keep this profile’s existing provider and model settings.
managed_policy = "managed-policy.toml"
```

The example policy in this repository permits asking a question, tracking tasks, and reading one named file, the Echo plugin guide. On entry TurnQ reads the named files into memory. Each must be a regular UTF-8 file of up to 64 KiB inside the policy directory. A policy can name up to 32 files. Re-enter Managed mode after editing a resource to load its new content. Paths in `read_files` resolve from the policy file. To use the example elsewhere, place the policy and its referenced file together with the same relative layout. [Example policy](../examples/managed-policy.toml)

Start an interactive session with `turnq --mode managed` or run a single prompt with `turnq run --mode managed "Summarize the guide"`. The same flag accepts `plan` and `build`. In an open chat, use `/mode managed` on its own or switch modes and send a prompt in one step.

```text
/mode managed Read the resource named guide and summarize how the Echo plugin is used.
/mode
```

TurnQ loads and validates the policy before accepting the mode change and optional prompt. A failed activation stops a piped chat before consuming subsequent commands. Re-enter `/mode managed` to reload an edited policy. Changing modes or reloading Managed mode cancels active workers and clears their job records. Use `/mode plan` or `/mode build` to leave Managed mode. The model cannot change modes. Resuming a conversation saved in Managed mode requires a valid policy. Missing or invalid policy stops the restore. Older snapshots that predate mode selection open in Build mode.

Changing a policy applies to subsequent operations. Messages and tool results already in the conversation stay in context. Use `/new` in Managed mode to start with empty history under the active policy.

## Grant capabilities

Start with `schema = 1` and grant the capabilities needed for the task. This example shows how individual controls fit together.

```toml
schema = 1
tools = ["ask_user", "tasklist", "subagent", "read_resource", "request_secret", "load_skill"]
read_files = { brief = "brief.md" }
profiles = ["reviewer"]
vault_keys = ["API_TOKEN"]
skills = ["release-notes"]

[plugin_tools]
"turnq/echo" = ["echo"]

[mcp_tools]
local = ["lookup_receipt"]
```

| Field | What it permits |
| --- | --- |
| `tools` | Named TurnQ operations. Available names include `ask_user`, `tasklist`, `subagent`, `read_resource`, `request_secret`, `load_skill`, `select_adapter` and `configure_statusline`. |
| `read_files` | Fixed file paths the model can request by alias through `read_resource`. |
| `profiles` | Alternate worker profiles. The parent profile must also enable subagents and list the target in `subagent_profiles`. With the `subagent` tool granted, the active profile is an available target. |
| `vault_keys` | Credential names the model can request through the approved vault capability. Managed HTTP requests can use a stored key only when its name is allowed here. Actual values stay in the host’s masked-input flow. |
| `skills` | Enabled skill names the model can request with `load_skill`. |
| `plugin_tools` | Individual native tool names grouped by plugin ID. |
| `mcp_tools` | Individual approved MCP aliases grouped by the configured server name. |

The native file tool accepts a resource name, for example `read_resource({"name":"brief"})`. A parent model on the text interface can issue the following complete response.

```text
TURNQ_RESOURCE
{"name":"brief"}
```

Policy permissions combine with the target profile’s provider, model and enabled capabilities. Workers inherit the originating policy, including when a permitted worker uses a different profile. TurnQ disables prompt hooks and uses the bundled planners and compactor in Managed mode.

The host provides file access through the named resources. It supplies no general shell or arbitrary network tool through this policy. Approved native executables and MCP servers run with their existing OS permissions, including file or network access implemented by those processes. Choose their operations accordingly. [Subagent execution](subagents.md) · [Interactive inputs](interactive-input.md)
