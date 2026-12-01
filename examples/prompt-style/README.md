# Prompt Style extension

This example implements a [TurnQ extension](../../docs/extensions.md) in Python 3. `/style [TEXT]` shows a plain-text preview, `/style-panel [TEXT]` pins context in the rail, and `/style-details [TEXT]` opens a modal. Its prompt hook prepends `Answer concisely.` to each user message before generation.

The example configuration uses the synthetic [Echo provider](../provider-echo/), which shows the transformed prompt. Run TurnQ from the repository root.

```sh
turnq --config examples/prompt-style/config.toml --profile echo
```

Enter `/style Preview text`, `/style-panel`, and `/style-details` to try the three presentations. Use Ctrl+F to focus a wide rail and Esc to dismiss a modal. The same actions print their text in a linear session. Enter `Draft a heading` to see the hook's effect. Use `/skills` to inspect the sample skill. To see the skill influence generation, configure an inference-capable provider for the profile.
