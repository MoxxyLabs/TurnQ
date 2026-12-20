#![cfg(unix)]

use serde_json::Value;
use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const ASK: &str = "The conversation above is about to be removed";
// The engine renders and counts a prompt before it is sent.
const COUNTS: &str = r#"extra_args = ["--counts"]"#;
const DROPPED_PREFIX: &str = "[Result trimmed to free context";

struct Fixture(PathBuf);

impl Fixture {
    fn new(settings: &str) -> Self {
        let mut random = [0; 16];
        getrandom::fill(&mut random).unwrap();
        let root = std::env::temp_dir().join(format!(
            "turnq-context-{:032x}",
            u128::from_ne_bytes(random)
        ));
        fs::create_dir(&root).unwrap();
        let fixture = Self(root);
        let executable =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/llama_context.py");
        // A sibling fork may inherit a temporary executable's write handle and make exec fail.
        symlink(executable, fixture.0.join("mock-llama.py")).unwrap();
        fs::write(fixture.0.join("base.gguf"), b"GGUF fixture").unwrap();
        let config = format!(
            r#"schema = 1
default_profile = "local"

[profiles.local]
provider = "llama.cpp"
engine = "./mock-llama.py"
model = "base"
context_tokens = 8192
max_output_tokens = 2048
reasoning = "off"
{settings}

[models.base]
file = "base.gguf"
"#
        );
        fs::write(fixture.0.join("config.toml"), config).unwrap();
        fixture
    }

    /// Sends one message per line. Returns the output and what the engine was
    /// asked, without the warm-up.
    fn session(&self, lines: &[String]) -> (Output, Vec<Value>) {
        self.session_with_args(&[], lines)
    }

    fn session_with_args(&self, extra_args: &[&str], lines: &[String]) -> (Output, Vec<Value>) {
        let mut command = Command::new(env!("CARGO_BIN_EXE_turnq"));
        command
            .env_remove("TURNQ_PROFILE")
            .env("TURNQ_STATE_DIR", self.0.join("state"))
            .env("TURNQ_ALLOW_UNSAFE_CTX", "1")
            .arg("--config")
            .arg(self.0.join("config.toml"));
        for arg in extra_args {
            command.arg(arg);
        }
        let mut child = command
            .current_dir(&self.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let input = lines.join("\n") + "\n";
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        let requests = fs::read_to_string(self.0.join("requests.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|request| {
                request["body"]["messages"]
                    .as_array()
                    .and_then(|msgs| msgs.last())
                    .and_then(|msg| msg["content"].as_str())
                    != Some("Hi")
            })
            .collect();
        (output, requests)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn messages(request: &Value) -> &[Value] {
    request["body"]["messages"].as_array().unwrap()
}

fn asks_for_summary(request: &Value) -> bool {
    messages(request)
        .last()
        .and_then(|message| message["content"].as_str())
        .is_some_and(|text| text.starts_with(ASK))
}

fn prompt(n: usize) -> String {
    format!(
        "Use port {} for service {n}. {}",
        7000 + n,
        "Explain how it is validated and logged. ".repeat(16)
    )
}

#[test]
fn the_model_writes_the_summary_that_replaces_older_turns() {
    for settings in ["", COUNTS] {
        writes_the_summary(settings);
    }
}

fn writes_the_summary(settings: &str) {
    let fixture = Fixture::new(settings);
    let prompts: Vec<_> = (1..=20).map(prompt).collect();
    let (output, requests) = fixture.session(&prompts);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("Automatically compacted conversation history from"),
        "{stderr}"
    );
    assert!(requests.iter().all(|request| request["outcome"] == "stop"));
    let asked: Vec<_> = (0..requests.len())
        .filter(|&index| asks_for_summary(&requests[index]))
        .collect();
    assert_eq!(asked.len(), 1, "one compaction in twenty turns");
    let at = asked[0];

    // The request starts as the one before it did, so the engine reads only the question.
    let ask = messages(&requests[at]);
    let covered = ask.len() - 1;
    assert_eq!(ask[..covered], messages(&requests[at - 1])[..covered]);
    let body = &requests[at]["body"];
    assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
    assert!(body["max_tokens"].as_u64().unwrap() < 2048);

    // The summary names what the replaced turns held. Newer turns stay word for word.
    let replaced = covered / 2;
    let kept = messages(&requests[at + 1]);
    let summary = kept[0]["content"].as_str().unwrap();
    assert!(
        summary.starts_with("Earlier conversation:\nModel summary. The user chose port 7001"),
        "{summary}"
    );
    assert!(summary.contains(&format!("port {}", 7000 + replaced)));
    assert!(!summary.contains(&format!("port {}", 7001 + replaced)));
    assert_eq!(kept[1]["content"], "Understood.");
    assert_eq!(kept[2]["content"], prompt(replaced + 1));
    let asked_turn = at + 1;
    assert_eq!(kept.last().unwrap()["content"], prompt(asked_turn));
    assert!(replaced > 1 && replaced + 1 < asked_turn);
    assert_eq!(kept.len(), 2 + 2 * (asked_turn - 1 - replaced) + 1);
    // What is left takes about a quarter of the window.
    let after = requests[at + 1]["prompt_tokens"].as_u64().unwrap();
    assert!(after <= 8192 / 4, "{after}");
}

#[test]
fn a_turn_that_reads_many_files_drops_old_results_and_finishes() {
    for counts in ["", COUNTS] {
        reads_many_files(&format!("coding_tools = true\n{counts}"));
    }
}

fn reads_many_files(settings: &str) {
    let fixture = Fixture::new(settings);
    let mut names = Vec::new();
    for n in 1..=8 {
        let name = format!("f{n}.txt");
        let text: String = (0..100)
            .map(|line| format!("f{n} line {line:03} {}\n", "-".repeat(30)))
            .collect();
        fs::write(fixture.0.join(&name), text).unwrap();
        names.push(name);
    }
    let (output, requests) = fixture.session(&[format!("READ {}", names.join(" "))]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(!stderr.contains("context_limit"), "{stderr}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("All files read."));
    assert!(requests
        .iter()
        .all(|request| request["outcome"] != "rejected"));
    assert_eq!(requests.len(), 9);

    let results: Vec<_> = messages(requests.last().unwrap())
        .iter()
        .filter(|message| message["role"] == "tool")
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(results.len(), 8);
    let dropped = results
        .iter()
        .filter(|text| text.starts_with(DROPPED_PREFIX))
        .count();
    assert!((3..8).contains(&dropped), "{dropped}");
    assert!(results[..dropped]
        .iter()
        .all(|text| text.starts_with(DROPPED_PREFIX)));
    assert!(results[7].contains("f8 line 099"));
    // Each call still names the file it read.
    let calls = messages(requests.last().unwrap())
        .iter()
        .filter(|message| message["tool_calls"].is_array())
        .count();
    assert_eq!(calls, 8);
}

#[test]
fn a_prompt_the_engine_turns_down_is_resized_by_its_count() {
    let fixture = Fixture::new("");
    let mut prompts: Vec<_> = (1..=9).map(prompt).collect();
    // Denser than anything the estimate allows for.
    let dense = format!("DENSE {}", "ab ".repeat(1535));
    prompts.push(dense.clone());
    prompts.push(prompt(11));
    let (output, requests) = fixture.session(&prompts);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(!stderr.contains("context_limit"), "{stderr}");
    let outcomes: Vec<_> = requests
        .iter()
        .map(|request| request["outcome"].as_str().unwrap())
        .collect();
    assert_eq!(outcomes[9], "rejected", "{outcomes:?}");
    assert_eq!(outcomes.iter().filter(|o| **o == "rejected").count(), 1);
    assert!(asks_for_summary(&requests[10]));

    // The same message goes again with the earlier turns summarized.
    let retried = messages(&requests[11]);
    let summary = retried[0]["content"].as_str().unwrap();
    assert!(summary.contains("port 7001") && summary.contains("port 7009"));
    assert_eq!(retried[2]["content"], dense);
    assert_eq!(retried.len(), 3);
    // The next turn rests on the engine's count and compacts nothing.
    assert_eq!(messages(&requests[12]).len(), 5);
    assert_eq!(requests.len(), 13);
}

#[test]
fn a_compaction_is_reported_when_the_turn_then_fails() {
    let fixture = Fixture::new("");
    let mut prompts: Vec<_> = (1..=9).map(prompt).collect();
    // Fits by every estimate and is larger than the window by the engine's count.
    prompts.push(format!("DENSE {}", "ab ".repeat(3000)));
    let (output, requests) = fixture.session(&prompts);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("context_limit"), "{stderr}");
    assert!(requests.iter().any(asks_for_summary));
    assert!(
        stderr.contains("Automatically compacted conversation history from"),
        "{stderr}"
    );
}

#[test]
fn a_long_prompt_is_refused_only_when_plain_text_would_not_fit() {
    let fixture = Fixture::new("");
    let prose = |bytes: usize| "Explain how it is validated and logged. ".repeat(bytes / 40);
    // 20000 bytes of prose cannot fit beside a reply. 15000 bytes can, though
    // not if they were as dense as a lock file.
    let (output, requests) = fixture.session(&[prose(20_000), prose(15_000)]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.matches("context_limit").count(), 1, "{stderr}");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["outcome"], "stop");
    assert_eq!(messages(&requests[0])[0]["content"], prose(15_000));
}

#[test]
fn a_turn_stopped_for_a_tool_loop_stays_in_the_conversation() {
    let fixture = Fixture::new("coding_tools = true");
    fs::write(fixture.0.join("f1.txt"), "the only line\n").unwrap();
    let (output, requests) = fixture.session(&["LOOP".to_owned(), "What did you read?".to_owned()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("tool_loop"), "{stderr}");
    assert_eq!(requests.len(), 7);
    let roles: Vec<_> = messages(&requests[6])
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    // Of the four identical reads the first stays, next to the call that was skipped.
    assert_eq!(
        roles,
        [
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
            "user"
        ]
    );
    let kept = messages(&requests[6]);
    assert!(kept[3]["content"]
        .as_str()
        .unwrap()
        .contains("the only line"));
    let skipped = kept[5]["content"].as_str().unwrap();
    assert!(skipped.contains("Skipped repeated tool call"), "{skipped}");
    assert!(
        skipped.contains("removed the 3 repeated step(s) from this conversation."),
        "{skipped}"
    );
    assert_eq!(
        kept[6]["content"],
        "[Turn interrupted. The model kept repeating the same tool calls without making progress.]"
    );
    assert_eq!(kept[7]["content"], "What did you read?");
}

#[test]
fn a_tool_loop_that_edits_a_file_is_taken_back_to_its_first_pass() {
    let fixture = Fixture::new("coding_tools = true");
    let file = fixture.0.join("f1.txt");
    fs::write(&file, "the only line\n").unwrap();
    let (output, requests) = fixture.session_with_args(&["--yolo"], &["EDITLOOP".to_owned()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("tool_loop"), "{stderr}");
    // Four passes ran. The three that repeated the first are undone.
    assert_eq!(fs::read_to_string(&file).unwrap(), "the same only line\n");
    let last = messages(requests.last().unwrap());
    let skipped = last.last().unwrap()["content"].as_str().unwrap();
    assert!(
        skipped.contains("and undid their edits to: f1.txt."),
        "{skipped}"
    );
}

/// What the engine counted before requests were sent, in order.
fn counted(fixture: &Fixture) -> Vec<u64> {
    fs::read_to_string(fixture.0.join("counts.jsonl"))
        .unwrap_or_default()
        .lines()
        .map(|line| {
            serde_json::from_str::<Value>(line).unwrap()["tokens"]
                .as_u64()
                .unwrap()
        })
        .collect()
}

#[test]
fn a_message_that_leaves_no_room_for_the_reply_is_refused_by_the_engines_count() {
    let fixture = Fixture::new(COUNTS);
    // Fits in the context, at a byte a token, with less room than the reply needs.
    let dense = format!("DENSE {}", "ab ".repeat(2300));
    let (output, requests) = fixture.session(&[dense, "Hello".to_owned()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("context_limit"), "{stderr}");
    assert!(stderr.contains("The message takes 69"), "{stderr}");
    assert!(
        stderr.contains(
            "tokens and the reply needs room for 2048, more than the context of 8192 tokens"
        ),
        "{stderr}"
    );
    assert_eq!(requests.len(), 1);
    assert_eq!(messages(&requests[0])[0]["content"], "Hello");
    // The request, then the message alone. The refused message leaves nothing
    // behind, so the next one fits without a count.
    assert_eq!(counted(&fixture).len(), 2);
}

#[test]
fn a_long_message_is_counted_and_compaction_waits_for_the_count() {
    let fixture = Fixture::new(COUNTS);
    let mut prompts: Vec<_> = (1..=9).map(prompt).collect();
    // Plain prose that the cautious estimate takes for more than the room left.
    prompts.push("Explain how it is validated and logged. ".repeat(175));
    prompts.push(prompt(11));
    let (output, requests) = fixture.session(&prompts);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let outcomes: Vec<_> = requests
        .iter()
        .map(|request| request["outcome"].as_str().unwrap())
        .collect();
    assert!(
        outcomes.iter().all(|outcome| *outcome == "stop"),
        "{outcomes:?}"
    );
    assert_eq!(requests.len(), 12);
    let tokens = |index: usize| requests[index]["prompt_tokens"].as_u64().unwrap();

    // The long message goes as it is: counted, it fits beside the reply.
    assert!(!asks_for_summary(&requests[9]));
    assert!(
        tokens(9) > 4000 && tokens(9) <= 8192 - 2048,
        "{}",
        tokens(9)
    );
    // The next one does not, and the summary makes room for it.
    assert!(asks_for_summary(&requests[10]));
    assert_eq!(
        messages(&requests[11]).last().unwrap()["content"],
        prompt(11)
    );
    assert!(tokens(11) <= 8192 / 4, "{}", tokens(11));
    // Each count is what the engine then read.
    let counted = counted(&fixture);
    assert_eq!(counted.first(), Some(&tokens(9)));
    assert_eq!(counted.last(), Some(&tokens(11)));
}

#[test]
fn slash_context_resizes_engine_persists_config_and_keeps_history() {
    let fixture = Fixture::new("");
    let (output, requests) = fixture.session(&[
        "First message".to_owned(),
        "/context 16k".to_owned(),
        "/status".to_owned(),
        "Second message".to_owned(),
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("Context set to 16K (16384 tokens)."),
        "{stderr}"
    );
    assert!(stderr.contains("/16384 tokens"), "{stderr}");

    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["ctx_size"], 8192);
    assert_eq!(requests[1]["ctx_size"], 16384);
    assert_ne!(
        requests[0]["pid"], requests[1]["pid"],
        "changing context should restart llama-server"
    );
    // Conversation history survives the context resize and engine restart.
    let second_msgs = messages(&requests[1]);
    assert_eq!(second_msgs.len(), 3);
    assert_eq!(second_msgs[0]["content"], "First message");
    assert_eq!(second_msgs[2]["content"], "Second message");

    let saved = fs::read_to_string(fixture.0.join("config.toml")).unwrap();
    assert!(saved.contains("context_tokens = 16384"), "{saved}");
}

#[test]
fn slash_context_auto_sizes_the_engine_for_this_machine_and_saves_auto() {
    let fixture = Fixture::new("");
    let (output, requests) = fixture.session(&[
        "First message".to_owned(),
        "/context auto".to_owned(),
        "Second message".to_owned(),
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let notice = stderr
        .lines()
        .find(|line| line.contains("Context set to auto: "))
        .unwrap_or_else(|| panic!("{stderr}"));
    let tokens: u64 = notice
        .split_once('(')
        .and_then(|(_, rest)| rest.split(' ').next())
        .and_then(|count| count.parse().ok())
        .unwrap_or_else(|| panic!("{notice}"));
    assert!(tokens >= 16_384, "{notice}");

    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["ctx_size"], 8192);
    assert_eq!(requests[1]["ctx_size"], tokens);

    let saved = fs::read_to_string(fixture.0.join("config.toml")).unwrap();
    assert!(saved.contains(r#"context_tokens = "auto""#), "{saved}");

    let (output, _) = fixture.session(&["/context auto".to_owned()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("Context is already auto: "), "{stderr}");
}

#[test]
fn slash_context_session_only_leaves_config_untouched_and_survives_think_reload() {
    let fixture = Fixture::new("");
    let (output, requests) = fixture.session(&[
        "Turn one".to_owned(),
        "/context 4k --session".to_owned(),
        "/think low".to_owned(),
        "/status".to_owned(),
        "Turn two".to_owned(),
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("Context set to 4K (4096 tokens) for this session."),
        "{stderr}"
    );
    assert!(stderr.contains("/4096 tokens"), "{stderr}");

    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["ctx_size"], 8192);
    assert_eq!(requests[1]["ctx_size"], 4096);

    // Config still has the original context_tokens (while reasoning was saved).
    let saved = fs::read_to_string(fixture.0.join("config.toml")).unwrap();
    assert!(saved.contains("context_tokens = 8192"), "{saved}");
    assert!(saved.contains(r#"reasoning = "low""#), "{saved}");
}

#[test]
fn slash_context_adjusts_max_output_tokens_when_shrinking_below_it() {
    let fixture = Fixture::new("");
    // Fixture starts with context_tokens = 8192, max_output_tokens = 2048.
    let (output, requests) =
        fixture.session(&["/context 1024".to_owned(), "Short prompt".to_owned()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("Context set to 1K (1024 tokens). Adjusted max_output_tokens to 512."),
        "{stderr}"
    );
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["ctx_size"], 1024);
    assert_eq!(requests[0]["body"]["max_tokens"], 512);

    let saved = fs::read_to_string(fixture.0.join("config.toml")).unwrap();
    assert!(saved.contains("context_tokens = 1024"), "{saved}");
    assert!(saved.contains("max_output_tokens = 512"), "{saved}");
}

#[test]
fn cli_context_flag_overrides_interactive_and_run_without_editing_config() {
    let fixture = Fixture::new("");
    let (output, requests) = fixture.session_with_args(
        &["--context", "4k"],
        &["/status".to_owned(), "Hello".to_owned()],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("/4096 tokens"), "{stderr}");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["ctx_size"], 4096);

    // Also test `turnq run --ctx 16k`
    let run_out = Command::new(env!("CARGO_BIN_EXE_turnq"))
        .env_remove("TURNQ_PROFILE")
        .env("TURNQ_STATE_DIR", fixture.0.join("state"))
        .env("TURNQ_ALLOW_UNSAFE_CTX", "1")
        .args(["run", "--config"])
        .arg(fixture.0.join("config.toml"))
        .args(["--ctx", "16k", "One shot"])
        .current_dir(&fixture.0)
        .output()
        .unwrap();
    let run_stderr = String::from_utf8_lossy(&run_out.stderr);
    assert!(run_out.status.success(), "{run_stderr}");

    let all_requests: Vec<Value> = fs::read_to_string(fixture.0.join("requests.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|request| request["body"]["messages"][0]["content"] != "Hi")
        .collect();
    assert_eq!(all_requests.len(), 2);
    assert_eq!(all_requests[1]["ctx_size"], 16384);

    // Config remained unchanged at 8192.
    let saved = fs::read_to_string(fixture.0.join("config.toml")).unwrap();
    assert!(saved.contains("context_tokens = 8192"), "{saved}");

    // Invalid subcommand & invalid size produce exit code 2.
    let bad_cmd = Command::new(env!("CARGO_BIN_EXE_turnq"))
        .args(["doctor", "--context", "4k"])
        .output()
        .unwrap();
    assert_eq!(bad_cmd.status.code(), Some(2));

    let bad_val = Command::new(env!("CARGO_BIN_EXE_turnq"))
        .args(["run", "--context", "64", "Hi"])
        .output()
        .unwrap();
    assert_eq!(bad_val.status.code(), Some(2));
}
