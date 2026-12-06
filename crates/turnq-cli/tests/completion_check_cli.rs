//! The completion check, end to end: a scripted model edits a TypeScript project,
//! claims success, and TurnQ runs the project's checks before it accepts the answer.
#![cfg(unix)]

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static NEXT: AtomicU64 = AtomicU64::new(0);
// Stands in for the compiler: one diagnostic for every file that holds the marker.
const FAKE_TSC: &str = r#"#!/bin/sh
status=0
for file in src/*.ts; do
  if grep -q TYPE_ERROR "$file"; then echo "$file(1,1): error TS2322: Type 'string' is not assignable to type 'number'."; status=2; fi
done
exit $status
"#;
// Stands in for the package manager: `npm run --silent lint` fails while a file holds
// one marker and never ends while a file holds the other.
const FAKE_NPM: &str = r#"#!/bin/sh
if grep -q LINT_ERROR src/*.ts; then echo "src/a.ts  1:1  error  'unused' is defined but never used  no-unused-vars"; exit 1; fi
if grep -q HANG src/*.ts; then sleep 30; fi
exit 0
"#;

struct Project {
    root: PathBuf,
}

impl Project {
    fn new(url: &str, profile: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "turnq-check-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let project = Self { root };
        project.write(
            "config.toml",
            &format!(
                "schema = 1\ndefault_profile = 'local'\n[profiles.local]\nprovider = 'llama.cpp'\nbase_url = '{url}'\n\
                 model = 'fixture'\nseed = 1\ntemperature = 0.0\ncoding_tools = true\n{profile}"
            ),
        );
        project.write("tsconfig.json", "{}");
        project.write("src/a.ts", "export const a = 1;\n");
        project.executable("node_modules/.bin/tsc", FAKE_TSC);
        project
    }

    fn write(&self, relative: &str, contents: &str) {
        let path = self.root.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }

    fn executable(&self, relative: &str, contents: &str) {
        self.write(relative, contents);
        fs::set_permissions(self.root.join(relative), fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn git(&self, args: &[&str]) {
        let status = Command::new("git")
            .current_dir(&self.root)
            .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
            .args(args)
            .output()
            .expect("start git")
            .status;
        assert!(status.success(), "git {args:?}");
    }

    fn run(&self, args: &[&str]) -> Output {
        let path = format!(
            "{}:{}",
            self.root.join("bin").display(),
            std::env::var("PATH").unwrap_or_default()
        );
        Command::new(env!("CARGO_BIN_EXE_turnq"))
            .env_remove("TURNQ_CONFIG")
            .env_remove("TURNQ_PROFILE")
            .env("PATH", path)
            .current_dir(&self.root)
            .arg("--config")
            .arg(self.root.join("config.toml"))
            .args(args)
            .output()
            .expect("start turnq")
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn writes(id: &str, contents: &str) -> String {
    let arguments = json!({"path": "src/a.ts", "content": contents}).to_string();
    let call = json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": id, "type": "function",
        "function": {"name": "write_file", "arguments": arguments}}]}, "finish_reason": "tool_calls"}]});
    format!("data: {call}\r\n\r\ndata: [DONE]\r\n\r\n")
}

fn runs(id: &str, command: &str) -> String {
    let arguments = json!({"command": command}).to_string();
    let call = json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": id, "type": "function",
        "function": {"name": "run_command", "arguments": arguments}}]}, "finish_reason": "tool_calls"}]});
    format!("data: {call}\r\n\r\ndata: [DONE]\r\n\r\n")
}

fn says(text: &str) -> String {
    let reply = json!({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]});
    format!("data: {reply}\r\n\r\ndata: [DONE]\r\n\r\n")
}

/// A model that answers each request with the next scripted reply and returns the
/// requests it got. A request past the end of the script is refused, which fails the run.
fn scripted_model(replies: Vec<String>) -> (String, thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock endpoint");
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let mut requests = Vec::new();
        for reply in replies {
            let Some(mut connection) = accept(&listener) else {
                break;
            };
            requests.push(read_request(&connection));
            write!(
                connection,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();
        }
        requests
    });
    (format!("http://127.0.0.1:{port}/v1/"), server)
}

fn accept(listener: &TcpListener) -> Option<TcpStream> {
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        match listener.accept() {
            Ok((connection, _)) => {
                connection.set_nonblocking(false).unwrap();
                connection
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                return Some(connection);
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return None;
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => panic!("mock endpoint: {error}"),
        }
    }
}

fn read_request(connection: &TcpStream) -> Value {
    let mut reader = BufReader::new(connection);
    let mut line = String::new();
    let mut size = 0;
    loop {
        line.clear();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some(length) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            size = length.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; size];
    reader.read_exact(&mut body).unwrap();
    serde_json::from_slice(&body).expect("decode model request")
}

fn last_message(request: &Value) -> &Value {
    request["messages"].as_array().unwrap().last().unwrap()
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn read(project: &Project, relative: &str) -> String {
    fs::read_to_string(Path::new(&project.root).join(relative)).unwrap()
}

#[test]
fn a_claim_that_all_is_well_is_checked_sent_back_and_reported_from_the_exit_code() {
    let (url, model) = scripted_model(vec![
        writes("w1", "TYPE_ERROR\n"),
        says("Done. Lint passes and everything is green."),
        writes("w2", "export const a = 2;\n"),
        says("Fixed the type error."),
    ]);
    let project = Project::new(&url, "");
    let result = project.run(&["run", "Change a to 2."]);
    assert!(result.status.success(), "{result:?}");
    let requests = model.join().unwrap();
    assert_eq!(requests.len(), 4, "the first answer was not accepted");

    let sent_back = &requests[2]["messages"];
    let count = sent_back.as_array().unwrap().len();
    assert_eq!(sent_back[count - 2]["role"], "assistant");
    assert_eq!(
        sent_back[count - 2]["content"],
        "Done. Lint passes and everything is green."
    );
    let repair = last_message(&requests[2]);
    assert_eq!(repair["role"], "user");
    let repair = repair["content"].as_str().unwrap();
    assert!(repair.starts_with("[TurnQ completion check]"), "{repair}");
    assert!(
        repair.contains(
            "src/a.ts(1,1): error TS2322: Type 'string' is not assignable to type 'number'."
        ),
        "{repair}"
    );
    assert!(repair.contains("repair round 1 of 2"), "{repair}");

    let shown = stdout(&result);
    let (claim, rest) = shown
        .split_once("TurnQ did not accept this answer. typecheck: FAILED, 1 new of 1 error.")
        .expect("the claim is marked as not accepted");
    assert!(
        claim.contains("Lint passes and everything is green."),
        "{shown}"
    );
    assert!(rest.contains("repair round 1 of 2"), "{shown}");
    assert!(rest.contains("Fixed the type error."), "{shown}");
    assert!(
        shown.contains("Checks run by TurnQ after the last edit:"),
        "{shown}"
    );
    assert!(
        shown.contains("- typecheck: passed (`node_modules/.bin/tsc --noEmit"),
        "{shown}"
    );
    assert!(
        shown.contains("- lint: not run (no lint script in package.json)"),
        "{shown}"
    );
    assert_eq!(read(&project, "src/a.ts"), "export const a = 2;\n");
}

#[test]
fn a_model_that_never_repairs_gets_two_rounds_and_the_answer_says_failed() {
    let mut script = Vec::new();
    for round in 0..3 {
        script.push(writes(
            &format!("w{round}"),
            &format!("TYPE_ERROR {round}\n"),
        ));
        script.push(says("All checks pass."));
    }
    let (url, model) = scripted_model(script);
    let project = Project::new(&url, "");
    let result = project.run(&["run", "--jsonl", "Change a."]);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(
        model.join().unwrap().len(),
        6,
        "two repair rounds, then the turn ends"
    );

    let events: Vec<Value> = stdout(&result)
        .lines()
        .map(|line| serde_json::from_str(line).expect("decode event"))
        .collect();
    let checks: Vec<_> = events
        .iter()
        .filter(|event| event["type"] == "checks.completed")
        .collect();
    assert_eq!(checks.len(), 1);
    assert_eq!(checks[0]["repair_rounds"], 2);
    let sent_back: Vec<_> = events
        .iter()
        .filter(|event| event["type"] == "checks.failed")
        .map(|event| event["repair_round"].as_u64().unwrap())
        .collect();
    assert_eq!(sent_back, [1, 2]);
    let typecheck = &checks[0]["checks"][0];
    assert_eq!(
        (
            &typecheck["kind"],
            &typecheck["status"],
            &typecheck["exit_code"],
            &typecheck["broken_by_the_turn"]
        ),
        (
            &json!("typecheck"),
            &json!("failed"),
            &json!(2),
            &json!(true)
        )
    );
    assert_eq!(checks[0]["checks"][1]["status"], "not_run");
    let by_turnq = events
        .iter()
        .filter(|event| event["type"] == "tool.completed" && event["harness"] == true)
        .count();
    assert_eq!(
        by_turnq, 4,
        "once before the first edit, then after each answer"
    );
    let text: String = events
        .iter()
        .filter(|event| event["type"] == "text.delta")
        .filter_map(|event| event["text"].as_str())
        .collect();
    assert!(
        text.contains("- typecheck: FAILED, 1 new of 1 error"),
        "{text}"
    );
}

#[test]
fn a_lint_script_that_passed_before_the_edit_is_reported_as_broken_by_it() {
    let (url, model) = scripted_model(vec![
        writes("w1", "LINT_ERROR\n"),
        says("Done."),
        writes("w2", "export const a = 3;\n"),
        says("Lint is clean now."),
    ]);
    let project = Project::new(&url, "completion_check = ['lint']\n");
    project.write("package.json", r#"{"scripts": {"lint": "eslint ."}}"#);
    project.executable("bin/npm", FAKE_NPM);
    let result = project.run(&["run", "Change a to 3."]);
    assert!(result.status.success(), "{result:?}");
    let requests = model.join().unwrap();
    assert_eq!(requests.len(), 4);
    let repair = last_message(&requests[2])["content"].as_str().unwrap();
    assert!(
        repair.contains(
            "lint (`npm run --silent lint`): FAILED (exit 1). It passed before your edits."
        ),
        "{repair}"
    );
    assert!(repair.contains("no-unused-vars"), "{repair}");
    assert!(!repair.contains("typecheck"), "{repair}");
    let shown = stdout(&result);
    assert!(
        shown.contains("- lint: passed (`npm run --silent lint`"),
        "{shown}"
    );
    assert!(!shown.contains("typecheck"), "{shown}");
}

#[test]
fn the_check_can_be_switched_off_and_a_wrong_value_is_explained() {
    let (url, model) = scripted_model(vec![
        writes("w1", "TYPE_ERROR\n"),
        says("Done. Everything is green."),
    ]);
    let project = Project::new(&url, "completion_check = false\n");
    let result = project.run(&["run", "Change a."]);
    assert!(result.status.success(), "{result:?}");
    assert_eq!(model.join().unwrap().len(), 2);
    assert_eq!(stdout(&result).trim(), "Done. Everything is green.");

    let project = Project::new("http://127.0.0.1:9/v1/", "completion_check = ['types']\n");
    let result = project.run(&["run", "Change a."]);
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains(
            r#"completion_check takes true, false or a list of "typecheck", "lint" and "test""#
        ),
        "{error}"
    );
}

#[test]
fn an_edit_made_with_a_shell_command_is_checked_like_one_made_with_the_file_tools() {
    let (url, model) = scripted_model(vec![
        runs("c1", "printf 'TYPE_ERROR\n' > src/a.ts"),
        says("Done, types are fine."),
        runs("c2", "printf 'export const a = 4;\n' > src/a.ts"),
        says("Fixed."),
    ]);
    let project = Project::new(&url, "");
    project.write("src/legacy.ts", "TYPE_ERROR\n");
    let result = project.run(&["run", "Change a to 4."]);
    assert!(result.status.success(), "{result:?}");
    let requests = model.join().unwrap();
    assert_eq!(requests.len(), 4);
    let repair = last_message(&requests[2])["content"].as_str().unwrap();
    assert!(
        repair.contains("FAILED. Not there before your edits (1 of 2 errors):"),
        "{repair}"
    );
    assert!(repair.contains("src/a.ts(1,1): error TS2322"), "{repair}");
    assert!(!repair.contains("src/legacy.ts"), "{repair}");
    let shown = stdout(&result);
    assert!(
        shown.contains("- typecheck: failing, 1 error, none new in this turn"),
        "{shown}"
    );
}

#[test]
fn git_shows_what_a_script_changed_and_the_failure_goes_back_once() {
    let (url, model) = scripted_model(vec![
        runs("c1", "sh tools/change.sh"),
        says("The script ran and the types are fine."),
        says("The error in legacy.ts was there before, I left it."),
    ]);
    let project = Project::new(&url, "");
    project.write("src/legacy.ts", "TYPE_ERROR\n");
    project.write(
        "tools/change.sh",
        "printf 'export const a = 5;\\n' > src/a.ts\n",
    );
    project.write(".gitignore", "node_modules\n");
    project.git(&["init", "-q"]);
    project.git(&["add", "-A"]);
    project.git(&["commit", "-q", "-m", "fixture"]);
    let result = project.run(&["run", "--jsonl", "Run the change script."]);
    assert!(result.status.success(), "{result:?}");
    let requests = model.join().unwrap();
    assert_eq!(requests.len(), 3, "sent back once, then the answer stands");
    let repair = last_message(&requests[2])["content"].as_str().unwrap();
    assert!(
        repair.contains("TurnQ has no result from before your changes for this check"),
        "{repair}"
    );
    assert!(
        repair.contains("src/legacy.ts(1,1): error TS2322"),
        "{repair}"
    );

    let events: Vec<Value> = stdout(&result)
        .lines()
        .map(|line| serde_json::from_str(line).expect("decode event"))
        .collect();
    let checks = events
        .iter()
        .find(|event| event["type"] == "checks.completed")
        .expect("the turn ends with the checks");
    let typecheck = &checks["checks"][0];
    assert_eq!(
        (
            &typecheck["project"],
            &typecheck["status"],
            &typecheck["broken_by_the_turn"]
        ),
        (&json!("."), &json!("failed"), &Value::Null)
    );
    let by_turnq = events
        .iter()
        .filter(|event| event["type"] == "tool.completed" && event["harness"] == true)
        .count();
    assert_eq!(by_turnq, 1, "one type check, after the script");
}

#[test]
fn with_no_time_before_an_edit_a_failure_goes_back_once_as_possibly_older() {
    let (url, model) = scripted_model(vec![
        writes("w1", "TYPE_ERROR\n"),
        says("Done."),
        writes("w2", "export const a = 7;\n"),
        says("Fixed mine. The error in legacy.ts was there before."),
    ]);
    let project = Project::new(&url, "completion_check_before_secs = 0\n");
    project.write("src/legacy.ts", "TYPE_ERROR\n");
    let result = project.run(&["run", "--jsonl", "Change a to 7."]);
    assert!(result.status.success(), "{result:?}");
    let requests = model.join().unwrap();
    assert_eq!(requests.len(), 4, "sent back once, then the answer stands");
    let repair = last_message(&requests[2])["content"].as_str().unwrap();
    assert!(
        repair.contains("TurnQ has no result from before your changes for this check"),
        "{repair}"
    );
    assert!(repair.contains("src/a.ts(1,1): error TS2322"), "{repair}");
    assert!(
        repair.contains("src/legacy.ts(1,1): error TS2322"),
        "{repair}"
    );

    let events: Vec<Value> = stdout(&result)
        .lines()
        .map(|line| serde_json::from_str(line).expect("decode event"))
        .collect();
    let by_turnq: Vec<&str> = events
        .iter()
        .filter(|event| event["type"] == "tool.completed" && event["harness"] == true)
        .map(|event| event["detail"].as_str().unwrap())
        .collect();
    assert_eq!(by_turnq.len(), 2, "{by_turnq:?}");
    assert!(
        by_turnq
            .iter()
            .all(|detail| detail.ends_with("after the last edit")),
        "{by_turnq:?}"
    );
    let checks = events
        .iter()
        .find(|event| event["type"] == "checks.completed")
        .expect("the turn ends with the checks");
    assert_eq!(checks["repair_rounds"], 1);
    assert_eq!(
        (
            &checks["checks"][0]["status"],
            &checks["checks"][0]["broken_by_the_turn"]
        ),
        (&json!("failed"), &Value::Null)
    );

    let project = Project::new(
        "http://127.0.0.1:9/v1/",
        "completion_check_before_secs = 86401\n",
    );
    let result = project.run(&["run", "Change a."]);
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    assert!(
        String::from_utf8_lossy(&result.stderr)
            .contains("completion_check_before_secs must be between 0 and 86400."),
        "{result:?}"
    );
}

#[test]
fn a_check_that_stops_ending_after_an_edit_goes_back_within_the_configured_limit() {
    let (url, model) = scripted_model(vec![
        writes("w1", "HANG\n"),
        says("Done."),
        writes("w2", "export const a = 6;\n"),
        says("Lint ends again."),
    ]);
    let project = Project::new(
        &url,
        "completion_check = ['lint']\ncompletion_check_timeout_secs = 2\n",
    );
    project.write("package.json", r#"{"scripts": {"lint": "eslint ."}}"#);
    project.executable("bin/npm", FAKE_NPM);
    let started = Instant::now();
    let result = project.run(&["run", "Change a to 6."]);
    assert!(result.status.success(), "{result:?}");
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "the hung check was stopped"
    );
    let requests = model.join().unwrap();
    assert_eq!(requests.len(), 4);
    let repair = last_message(&requests[2])["content"].as_str().unwrap();
    assert!(
        repair.contains("lint (`npm run --silent lint`): FAILED. It did not finish in 2 s. Before your edits it finished in"),
        "{repair}"
    );
    assert!(stdout(&result).contains("- lint: passed"), "{result:?}");

    let project = Project::new(
        "http://127.0.0.1:9/v1/",
        "completion_check_timeout_secs = 0\n",
    );
    let result = project.run(&["run", "Change a."]);
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    assert!(
        String::from_utf8_lossy(&result.stderr)
            .contains("completion_check_timeout_secs must be between 1 and 86400."),
        "{result:?}"
    );
}
