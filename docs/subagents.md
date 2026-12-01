# Subagents

A subagent is a worker with its own conversation for one assignment. You can keep chatting while it runs, inspect its progress, and collect its answer in the main conversation. For example, give one worker the labels “Clear chat” and “New chat” and ask which better describes a button that starts an empty conversation.

## Enable a profile

Add `subagents = true` to an existing profile. Workers use that profile’s model and provider by default. This minimal configuration lets you try the slash commands with TurnQ’s offline demo.

```toml
schema = 1
default_profile = "local"

[profiles.local]
provider = "demo"
model = "offline-demo"
subagents = true
```

To allow a worker to use another configured model or provider, add `subagent_profiles = ["reviewer"]` under the **parent** profile. Define `[profiles.reviewer]` in the same config with the provider and model you want to use. The worker profile can keep delegation disabled.

A worker receives the assigned text in a fresh conversation. Include any excerpt it needs in the task. The parent keeps its transcript and image attachments. The worker uses the target profile’s model, prompt hooks, adapter settings and enabled tools or skills. It cannot start another worker or edit your statusline. Choosing a remote worker sends the task to that profile’s destination using its credentials and may incur additional API charges. The allowlist applies to requests from the model as well as requests from the user. Subagents are disabled by default.

## Start and follow a task

```text
/agent spawn --name labels Compare “Clear chat” and “New chat” as labels for starting an empty conversation. Answer in one sentence.
/agent status agent-1
/agent wait agent-1
```

Use the ID returned by `spawn`. To select an allowed profile, place `--profile reviewer` before the task. To start a task with text that looks like an option, put `--` before it.

| Command | Action |
| --- | --- |
| `/agent spawn [--name NAME] [--profile PROFILE] TASK` | Start a worker and receive its ID. |
| `/agent list` | List workers and their progress previews. |
| `/agent status ID` | Inspect the target, elapsed time, progress and available result or error. |
| `/agent wait ID` | Wait for that worker’s result. |
| `/agent cancel ID` | Request cancellation of that worker. |

TurnQ derives a short name from the task when you omit `--name`. Names can repeat. Use the ID to address an individual worker. In full-screen chat, `/agent` opens the worker list. Select a worker to inspect its output and recent tool activity. Completion summaries appear in the main chat while the composer is open. In a linear terminal they appear at the next prompt. Interrupting a wait leaves the worker running. Use `/agent cancel ID` to stop it.

Each chat allows four active workers and retains up to 32 job records. A task may contain up to 16 KiB of text and must fit the target’s input budget. Workers and their IDs belong to the current session. A mode change or reload of Managed mode clears the jobs and cancels outstanding work. A conversation snapshot does not restart jobs in a later process.

## Model-initiated delegation

With subagents enabled, you can ask for delegated research in ordinary language. For example, “Use subagents to compare one eight-hour migration window with four two-hour windows. Research customer disruption and rollback options separately.” The parent is instructed to spawn workers for concrete assignments, wait for their returned IDs and synthesize the findings it actually receives. If delegation fails, it should identify the missing result. You can follow each job with `/agent list`. You can also ask the model to work alone.

When you leave the choice open, the main model considers whether a worker can complete a useful piece independently and whether the result justifies another generation. The optional `assess` operation checks proposed tasks against current jobs and capacity. With automatic selection, the built-in policy recommends new workers when at least two distinct, independent assignments are eligible to run in parallel. Explicitly requesting delegation can justify a worker for one independent assignment. Assessment runs locally. The parent’s next response can still use provider tokens, and only a separate `spawn` call starts a worker.

A profile with `tools = true` exposes the native function `subagent` to its parent model. Profiles with `tools = false` can request the same operations by returning the following two lines as their complete answer.

```text
TURNQ_SUBAGENT
{"op":"spawn","name":"labels","task":"Compare Clear chat and New chat as button labels."}
```

TurnQ executes a valid request and supplies the result to the parent for its next generation step. On the text protocol this is a `TURNQ_SUBAGENT_RESULT` line followed by JSON. Native tool calls receive a tool result. A worker can report its state, progress preview, tool activity and any completion output or error. The model can ask for `{"op":"status","id":"agent-1"}` or `{"op":"wait","id":"agent-1"}` to obtain the output. Model-facing results use excerpts to fit the parent’s context. Use `/agent status ID` or `/agent wait ID` to read the complete retained output. The text protocol depends on the model following the exact format. Slash commands are available independently of model tool support.

When the target model supports tools, a worker can use native plugin tools declared read-only, the target profile’s selected skills, and its allowlisted MCP tools. MCP tools can have side effects. Inspect the target profile’s tool permissions before allowing it to receive tasks. Workers inherit the parent mode. Plan mode withholds MCP tools, and Managed mode applies the originating policy to the target’s tools and resources. Each worker has its own generation and tool-call budget. A tool call may require a follow-up model request.

## Replace the bundled plugin

TurnQ ships `turnq/subagents`. To replace its planning logic, set `subagent_plugin = "plugins/my-agents/turnq-plugin.toml"` on the enabled parent profile. The replacement runs as a local executable with the TurnQ user’s operating system permissions and receives the delegation request. Choose a trusted plugin. The host owns worker execution, target checks, limits, results and cancellation.

The plugin uses the stdio extension manifest and protocol 1.0 handshake. It implements these methods.

| Method | Parameters | Result |
| --- | --- | --- |
| `agents/definition` | `{}` | A function definition with `type: "function"`, name `subagent`, a description and parameter schema. |
| `agents/plan` | `{"source":"slash","text":"list"}` or `{"source":"model","arguments":{"op":"list"}}` | A normalized operation such as `{"op":"list"}`. |

The bundled planner also accepts the following model request. `independent` says whether the candidate can produce its answer without waiting for another task. An optional `profile` selects an allowed worker target.

```json
{"op":"assess","intent":"auto","tasks":[{"task":"Compare customer disruption for one eight-hour migration window and four two-hour windows.","independent":true}]}
```

Use `requested` for an explicit delegation request, `solo` for an explicit request to work alone, and `auto` when the parent decides. One assessment accepts up to eight candidates with a combined task-text limit of 16 KiB. Results include `active`, `limit`, `available` and an indexed `decisions` list. A recommendation can be `spawn`, `reuse`, `local`, `blocked` or `wait`. For `reuse`, use the returned worker ID to collect the existing assignment’s result. Assessment is optional for replacement planners. Existing replacements can continue advertising their supported operations.

A spawn plan requires `op: "spawn"` and a string `task`, with optional `name` and `profile`. A status, wait or cancellation plan requires the respective operation and a worker `id`. [Plugin manifests and JSON-RPC framing](protocol.md)
