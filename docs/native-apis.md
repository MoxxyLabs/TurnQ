# OpenAI and Claude APIs

Choose these profiles for API-key access. The OpenAI profile sends requests to the Responses API. The Claude profile uses the Anthropic Messages API with version `2026-10-21`. Set the key in the named environment variable before launching TurnQ. [OpenAI Responses API](https://developers.openai.com/api/docs/guides/responses) · [Claude API versions](https://platform.claude.com/docs/en/api/versioning)

```toml
[profiles.openai]
provider = "openai"
model = "gpt-6-luna"
api_key_env = "OPENAI_API_KEY"
context_tokens = 32768
max_output_tokens = 8192
include_reasoning = true

[profiles.claude]
provider = "anthropic"
model = "claude-haiku-5-5"
api_key_env = "ANTHROPIC_API_KEY"
context_tokens = 32768
max_output_tokens = 8192
include_reasoning = true
```

By default, the OpenAI API base URL is `https://api.openai.com/v1` and the Claude API base URL is `https://api.anthropic.com/v1`. For a compatible gateway, set both `base_url` and `api_key_env`. TurnQ appends `/responses` or `/messages` and requires HTTPS for non-loopback hosts. The selected model must be available to your API account. [OpenAI model catalog](https://developers.openai.com/api/docs/models) · [Claude model catalog](https://platform.claude.com/docs/en/about-claude/models/overview)

## Public reasoning

`include_reasoning` defaults to false. On a supported OpenAI model, enabling it requests low reasoning effort and the public `auto` summary. On a supported Claude model, it requests adaptive thinking with summarized display. Providers can return an empty summary. Reasoning and answer tokens share the configured output limit, and enabling a reasoning mode can affect usage. Use an output budget appropriate to the model. [OpenAI reasoning](https://developers.openai.com/api/docs/guides/reasoning) · [Claude thinking](https://platform.claude.com/docs/en/build-with-claude/thinking)

For managed or generic OpenAI-compatible profiles, the same setting displays structured reasoning text when the server already emits it. It adds no field to a compatible request. The terminal and JSONL keep public reasoning separate from the answer. `reasoning.started` identifies an explicit provider phase. `reasoning.summary` and `reasoning.delta` carry the provider's text chunks in `text`. Plain scripted output contains the answer. [llama.cpp reasoning fields](https://github.com/ggml-org/llama.cpp/tree/master/tools/server#api-endpoints)

## Tools and context

Set `tools = true` and register the tools you allow for this profile. TurnQ sends native tool schemas and results while keeping the tool's source permissions. OpenAI requests set `store = false`. When a tool needs a follow-up, TurnQ returns the vendor's required encrypted or signed continuation in the same turn only. Later turns use the ordinary conversation history. [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling) · [Claude tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)

When usage is available, the final JSONL event includes prompt, completion, and total tokens reported for the last model request. The terminal context meter estimates the tokens in the retained conversation and draft. A native stream that reaches its output limit ends with `output_limit`. [OpenAI streaming](https://developers.openai.com/api/docs/guides/streaming-responses) · [Claude streaming](https://platform.claude.com/docs/en/build-with-claude/streaming)

## Images in a conversation

Paste an image into the full-screen chat and type your question before or after its marker. Deleting a marker from the draft removes its attachment. A follow-up question can refer to a screenshot while its turn remains in model context. Carrying history to another provider also carries its retained images. The compaction plugin receives a text marker for each image in the turns it summarizes. Paste the screenshot again if you want the model to inspect it after that turn has been summarized.

| Profile | Image input |
| --- | --- |
| OpenAI Responses | Native `input_image` blocks |
| Anthropic Messages | Base64 `image` blocks |
| Local and remote OpenAI-compatible servers, including an existing llama.cpp server configured with `base_url` | Chat Completions `image_url` blocks with inline data URLs |
| Codex and Claude Code | Native CLI attachments when the selected model accepts images |
| Demo, managed GGUF, protocol 1.0 process providers | Text only |

TurnQ tries image input on supported transports. If a deployment only accepts text, add `image_input = false` under its `[profiles.NAME]` entry to report the limitation locally before sending a request. Image cost in the context meter is an estimate. The model and image dimensions determine actual usage.
