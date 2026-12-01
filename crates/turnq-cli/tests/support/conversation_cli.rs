//! Shared process and loopback fixtures for conversation features.
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

pub const DEADLINE: Duration = Duration::from_secs(15);
static FIXTURE_ID: AtomicUsize = AtomicUsize::new(0);

pub enum Reply {
    Text(String),
    Call(&'static str, &'static str, Value),
    Rejected,
    Pending,
}

impl From<&str> for Reply {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

pub struct Endpoint {
    pub url: String,
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<Vec<Value>>>,
}

impl Endpoint {
    pub fn new(mut respond: impl FnMut(&Value) -> Reply + Send + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = stop.clone();
        let worker = thread::spawn(move || {
            let mut requests = Vec::new();
            let mut pending = Vec::new();
            while !stopping.load(Ordering::Acquire) {
                let mut stream = match listener.accept() {
                    Ok((stream, _)) => stream,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    Err(error) => panic!("loopback listener failed: {error}"),
                };
                stream.set_nonblocking(false).unwrap();
                stream.set_read_timeout(Some(DEADLINE)).unwrap();
                let mut input = BufReader::new(&stream);
                let mut length = 0;
                let mut line = String::new();
                loop {
                    line.clear();
                    if !matches!(input.read_line(&mut line), Ok(n) if n > 0)
                        || line.trim_end().is_empty()
                    {
                        break;
                    }
                    if let Some(size) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = size.trim().parse().unwrap();
                    }
                }
                // A cancelled worker may disconnect before it sends its request.
                if length == 0 {
                    continue;
                }
                let mut body = vec![0; length];
                if input.read_exact(&mut body).is_err() {
                    continue;
                }
                let request = serde_json::from_slice(&body).unwrap();
                let reply = respond(&request);
                requests.push(request);
                let (delta, reason) = match reply {
                    Reply::Text(text) => (json!({"content":text}), "stop"),
                    Reply::Call(id, name, arguments) => (
                        json!({"tool_calls":[{
                            "index":0, "id":id, "type":"function", "function":{
                                "name":name, "arguments":arguments.to_string()
                            }
                        }]}),
                        "tool_calls",
                    ),
                    Reply::Rejected => {
                        let _ = write!(stream, "HTTP/1.1 402 Payment Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        continue;
                    }
                    Reply::Pending => {
                        // Leave this stream open until the host cancels or exits.
                        pending.push(stream);
                        continue;
                    }
                };
                let response = json!({"choices":[{"delta":delta, "finish_reason":reason}]});
                let sse = format!("data: {response}\n\ndata: [DONE]\n\n");
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}", sse.len());
            }
            requests
        });
        Self {
            url,
            stop,
            worker: Some(worker),
        }
    }

    pub fn finish(mut self) -> Vec<Value> {
        self.stop.store(true, Ordering::Release);
        self.worker.take().unwrap().join().unwrap()
    }
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub struct Harness(pub PathBuf);

impl Harness {
    pub fn new(config: &str) -> Self {
        let directory = std::env::temp_dir().join(format!(
            "turnq-conversation-{}-{}",
            std::process::id(),
            FIXTURE_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("config.toml"), config).unwrap();
        Self(directory)
    }

    pub fn run(&self, script: &str) -> (String, String) {
        self.drive(&[], |stdin| stdin.write_all(script.as_bytes()).unwrap())
    }

    pub fn drive(
        &self,
        args: &[&str],
        interact: impl FnOnce(&mut std::process::ChildStdin),
    ) -> (String, String) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_turnq"))
            .current_dir(&self.0)
            .args(["--config", "config.toml", "--profile", "main"])
            .args(args)
            .env("XDG_STATE_HOME", self.0.join("state"))
            .env("LOCALAPPDATA", self.0.join("state"))
            .env("TURNQ_PLAIN", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = child.stdout.take().unwrap();
        let mut err = child.stderr.take().unwrap();
        thread::scope(|scope| {
            let stdout = scope.spawn(move || text(&mut out));
            let stderr = scope.spawn(move || text(&mut err));
            interact(&mut child.stdin.take().unwrap());
            let deadline = Instant::now() + DEADLINE;
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break status;
                }
                if Instant::now() > deadline {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("TurnQ did not finish within {DEADLINE:?}");
                }
                thread::sleep(Duration::from_millis(10));
            };
            let (stdout, stderr) = (stdout.join().unwrap(), stderr.join().unwrap());
            assert!(status.success(), "TurnQ exited {status}: {stderr}");
            (stdout, stderr)
        })
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn text(reader: &mut impl Read) -> String {
    let mut output = String::new();
    reader.read_to_string(&mut output).unwrap();
    output
}

pub fn last_message(request: &Value) -> &Value {
    request["messages"].as_array().unwrap().last().unwrap()
}
