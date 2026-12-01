# Prompt Style extension

This example implements a [TurnQ extension](../../docs/extensions.md) in Python 3. `/style [TEXT]` shows a plain-text preview, `/style-panel [TEXT]` pins context in the rail, and `/style-details [TEXT]` opens a modal. Its prompt hook prepends `Answer concisely.` to each user message before generation.

The example configuration uses the synthetic [Echo provider](../provider-echo/), which shows the transformed prompt. Run TurnQ from the repository root.

```sh
turnq --config examples/prompt-style/config.toml --profile echo
```

Enter `/style-panel` to pin the prefix and current context percentage. Send `Draft a heading for a release note about the new screenshot paste feature.` to see Echo return the transformed prompt. TurnQ updates the rail’s **Context estimate** after the turn. To display the same field in your footer, enter `/statusline add Context {rail.Context estimate}` while the rail is open.

Try `/style Preview text` for an inline preview and `/style-details` for the modal. Ctrl+F focuses a wide rail and Esc dismisses the modal. The linear interface prints a snapshot of each action when it runs. Use `/skills` to inspect the sample skill. To see the skill influence generation, configure an inference-capable provider for the profile.
