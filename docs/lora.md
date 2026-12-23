# Automatic LoRA routing

A managed llama.cpp profile can select a compatible LoRA adapter on each turn. The first matching rule sets the starting adapter. The configured default applies when no rule matches. By default, the starting point is the base model.

3B, 7B, and other model variants can have different underlying weights. Register an adapter for the exact base model and revision used by the profile. Set available file and base SHA-256 digests in the adapter registration. The managed server keeps the configured model and its adapters loaded across turns and applies scales per request.

```toml
[profiles.local]
provider = "llama.cpp"
engine = "llama-server"
model = "local-model"
adapters = ["frontend", "documentation"]
tools = true

[profiles.local.lora_routing]
default = "off"
model_select = true

[profiles.local.lora_routing.descriptions]
frontend = "UI layout, web components, and accessibility."
documentation = "Developer guides and API reference prose."

[[profiles.local.lora_routing.rules]]
contains = ["accessibility", "CSS", "web component"]
adapter = "frontend"
scale = 0.8

[[profiles.local.lora_routing.rules]]
files = ["next.config.*", "app/layout.tsx"]
adapter = "frontend"
scale = 1.0

[[profiles.local.lora_routing.rules]]
packages = ["next"]
adapter = "frontend"

[[profiles.local.lora_routing.rules]]
packs = ["react19", "tailwind4"]
adapter = "frontend"
```

[Complete configuration example](../examples/lora-routing.toml)

## Rule order and overrides

| Priority | Selection |
| --- | --- |
| Manual | `/adapter NAME [SCALE]` pins an adapter for the profile in the current session. `/adapter off` pins the base model. Use `/adapter auto` to return to automatic routing. For one scripted turn, use `--adapter NAME --scale 0.8` or `--adapter off`. |
| Rule | The first matching rule in configuration order wins. A rule's `contains` list matches any of its case-insensitive phrases in the user's prompt. A rule's `files` list matches any workspace-relative file path or wildcard pattern (such as `next.config.*` or `Cargo.toml`). A rule's `packages` list matches when a `package.json` in the workspace, or in a folder up to two levels below it such as a monorepo's `apps/web`, depends on one of the npm packages (`dependencies`, `devDependencies` or `peerDependencies`; `node_modules` is not searched). A rule's `packs` list matches when one of the named doc packs fits the workspace, which also checks the version the project declares (a React 19 pack does not match a React 18 project). `turnq pull` writes this rule for an adapter whose release recommends doc packs and that has no file or package rule of its own. When several `packs` rules match, the adapter whose rule names the most matching packs is used. A rule needs at least one of the four, and every list it has must match. |
| Default | The value of `default` applies when no rule matches. Omit it or use `"off"` for the base model. Set `default_scale` for an adapter default. |

Adapter scales are finite numbers from 0 to 2. A named adapter defaults to scale 1. The base selection uses scale 0. Rules and defaults may refer only to adapters enabled for the profile and registered against its base model.

## Model-assisted selection

Set `model_select = true` together with `tools = true` to offer a tool-capable model the built-in `select_adapter` tool. The tool receives the enabled aliases, `off`, and any configured descriptions. Provide concise, task-oriented descriptions so the model can choose when an adapter fits. The model may keep the configured selection by answering directly. An adapter that has rules with `files` or `packages` and no `contains` is meant for a kind of project, so the model can pick it only in a workspace where one of those rules matches. Adapters without such rules can always be picked.

`/adapter NAME` still pins any adapter. When the pinned adapter is meant for another kind of project than the workspace, TurnQ says so: a domain adapter can make unrelated work worse.

A valid call has the shape `{"adapter":"frontend","scale":0.8}`. The model can make one adapter decision per automatic turn. Its choice applies to the very next model request and later requests in that turn, using the same managed process. The next user turn evaluates the rules again. A manual pin takes precedence and removes the selector from the model's available tools. TurnQ removes the adapter control call and its result before retaining the completed conversation turn.

## JSONL events

With `--jsonl`, an automatic-routing profile emits `adapter.selected` before a model request takes its initial or changed selection. The `reason` is `default`, `rule`, `model`, or `manual`. The `alias` is null for the base model and `scale` is 0. For example:

```json
{"v":1,"turn_id":"t1","seq":1,"type":"adapter.selected","alias":"frontend","scale":0.8,"reason":"rule"}
```

Profiles without a `lora_routing` section continue to use their existing explicit adapter selection.

## Patch cartridges

Some cartridges are not LoRA files. A patch cartridge replaces chosen experts inside the base model, so the engine cannot switch it per request. `turnq pull` builds a copy of the base model file with the patch written in and registers it under `[cartridges]`:

```toml
[cartridges.react-esft]
file = "registry/mod-react-esft/0.1.0/model.gguf"
base = "kern-qwen4"
sha256 = "..."
base_sha256 = "..."
packs = ["react19"]
```

TurnQ starts the patched file in place of the base model when the folder it runs in matches one of the cartridge's doc packs. When several cartridges match, the one with the most matching packs wins. Other folders keep the base model, and `/status` names the mounted cartridge on its `Model` line. Adapters registered for the base model load on the patched file too.

A patch fits one exact base file. TurnQ refuses a cartridge made for another quantization, and stops mounting a cartridge after you install a different file for its base model. On APFS and other file systems that share blocks between copies, the copy costs only the size of the patch (about 1 GiB for KERN-35B). Elsewhere it needs room for a second copy of the model. Opening a project that changes the mounted file restarts the engine, like a model switch does.
