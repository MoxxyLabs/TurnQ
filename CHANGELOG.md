# Changelog

Changes not yet in a release. Each release's notes are on the [releases page](https://github.com/MoxxyLabs/TurnQ/releases).

## Unreleased

### Fixed

- A coding turn whose model keeps analysing without calling a tool is now stopped after about 12 KB of text since the turn last made progress, instead of only when a paragraph or sentence repeats word for word. Reading a file again that nothing has changed no longer counts as progress. In the recorded KERN run on `session-window-debug`, one reply wrote 33 KB before the old check fired.
- After such a stall TurnQ resumes the turn and tells the model the one next step from what the turn already did: make the fix, run the tests or give the answer. Files, the conversation and earlier tool results are kept and nothing is run again. A resume that leads nowhere is not repeated: a second stall before the turn made any progress since ends the turn with `loop_detected`, the reason and the files the turn changed. Before, a turn was steered twice with the same general request and then failed, even when it had made progress in between.
- A coding turn whose model keeps reaching the same finding in step after step, each time with another command and other numbers, now gets the same one next step once, after its tool calls are answered. In the KERN run on `session-window-debug` that timed out, the model tried nine bridge values over 170 seconds and wrote the same paragraph each time; the check would have stepped in 140 seconds before the time limit. Across 96 recorded runs it fires in no other run.
- A long, correct answer in a coding turn is no longer cut at 12 KB. Past that size a reply now stops only once it has said a sentence again, even with other numbers. In the recorded runs every long loop does that, the KERN one after 7 KB; the one long correct answer, 18.7 KB, never does.
- Steps worded alike no longer count as the same finding when a check in between shows fewer failing tests out of the same total, as when failures go 7, 5, 3, 1, 0.
- After a stall, a coding turn that edited files is no longer told to give its answer because any command ran after the edit. `git status` or importing the code does not count as a check, a test that failed after the edit leads to one fix and the same test again, and only a passing test or assertion leads to the answer, with what it checked and what it did not confirm. A project without tests gets one assertion of the described behavior to run before and after the fix.
- A coding turn whose model keeps reaching the same finding after the next step it was given now ends with `loop_detected` two steps later. Every command was new, so the check for repeated tool calls does not see it, and a turn has no step limit any more. In the recorded KERN run that did this, the model wrote the same paragraph before eleven different commands until the step limit it then had stopped it at 400 s; the turn now ends at 268 s with the same files. A drop in failing tests or a changed file still starts the count over.

### Added

- `turnq run --jsonl` reports each stall as a `loop.detected` event with `resumed` and `reason`.
