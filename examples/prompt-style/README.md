# Prompt Style extension

This example implements a [TurnQ extension](../../docs/extensions.md) in Python 3. It adds `/style [TEXT]`, which shows the style and any preview text in the console. Its prompt hook prepends `Answer concisely.` to each user message before generation.

The example configuration uses the synthetic [Echo provider](../provider-echo/), which shows the transformed prompt. Run TurnQ from the repository root.

```sh
turnq --config examples/prompt-style/config.toml --profile echo
```

Enter `/style Preview text` to try the action, then enter `Draft a heading` to see the hook's effect. Use `/skills` to inspect the sample skill. To see the skill influence generation, configure an inference-capable provider for the profile.
