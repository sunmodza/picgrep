//! The JSON-RPC 2.0 loop over stdin and stdout.
//!
//! The calling thread reads and answers everything that is quick, so a ping never waits for a search. One worker
//! runs the tool calls strictly in order, because an agent may send an install and the search that needs it together.

use std::any::Any;
use std::io::{self, BufRead, Read, Write};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{json, Map, Value};

use crate::{tool_definitions, tool_err, MCP_TOOLS};

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

/// Newest last. A client that asks for another version is offered the newest one.
const PROTOCOL_VERSIONS: [&str; 3] = ["2024-11-05", "2025-03-26", "2025-06-18"];
/// The answer to a client that names no version.
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

/// Far more than any request needs, so that a line without an end cannot fill the memory.
const MAX_LINE_BYTES: u64 = 16 * 1024 * 1024;
/// Cancelled searches that may still run in the background when a new one starts. Each one can hold models in memory.
const MAX_ABANDONED: usize = 2;
/// How often a search that waits for them looks whether one has ended.
const ABANDONED_CHECK: Duration = Duration::from_millis(20);
/// Like the main thread on Linux. The default for threads is smaller.
const TOOL_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Runs a tool: name, arguments, and the signal that nobody waits for the result any more.
pub(crate) type ToolRunner = dyn Fn(&str, &Map<String, Value>, &Cancelled) -> Value + Send + Sync;

/// Set when the client cancels a call.
#[derive(Clone, Default)]
pub(crate) struct Cancelled {
    flag: Arc<AtomicBool>,
    /// Held while the call writes its result to the disk.
    writing: Arc<Mutex<()>>,
}

impl Cancelled {
    pub(crate) fn is_set(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    /// For [`SearchOptions::cancel`](picgrep_engine::SearchOptions::cancel).
    pub(crate) fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.flag)
    }

    /// Ends the tool if the call was cancelled, also from a callback that cannot return an error.
    pub(crate) fn stop_if_set(&self) {
        if self.is_set() {
            // Unlike `panic!`, this prints nothing.
            resume_unwind(Box::new("cancelled"));
        }
    }

    /// Runs `write`, or ends the tool if the call was cancelled. The next call starts while a cancelled one may still
    /// run, so without this an old result could replace a newer one. Keep it short: a cancellation waits for it.
    pub(crate) fn write_unless_set<T>(&self, write: impl FnOnce() -> T) -> T {
        let _writing = lock(&self.writing);
        self.stop_if_set();
        write()
    }

    pub(crate) fn set(&self) {
        let _writing = lock(&self.writing);
        self.flag.store(true, Ordering::Relaxed);
    }
}

/// Answers every message on `reader` until it ends, then finishes the calls that are still waiting.
pub(crate) fn serve<R: BufRead, W: Write + Send>(
    mut reader: R,
    writer: &mut W,
    run_tool: Arc<ToolRunner>,
) -> io::Result<()> {
    let output = Output(Mutex::new((writer, Ok(()))));
    let (jobs, queue) = channel();
    let session = Session {
        output: &output,
        pending: Mutex::new(Vec::new()),
    };
    let read = thread::scope(|scope| {
        scope.spawn(|| session.work(queue, &run_tool));
        // Moved in, so that the queue ends when the input does.
        let jobs = jobs;
        let mut line = Vec::new();
        loop {
            match read_line(&mut reader, &mut line) {
                Ok(Line::End) => break Ok(()),
                Ok(Line::TooLong) => {
                    let reason = format!("a message is longer than {MAX_LINE_BYTES} bytes");
                    output.write(&error(&Value::Null, INVALID_REQUEST, &reason));
                }
                Ok(Line::Complete) => session.receive_line(line.trim_ascii(), &jobs),
                Err(e) => break Err(e),
            }
        }
    });
    let (_, written) = output
        .0
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    read.and(written)
}

enum Line {
    Complete,
    TooLong,
    End,
}

/// Reads bytes, because a line that is not UTF-8 is a mistake to report and not the end of the input.
fn read_line(reader: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<Line> {
    line.clear();
    let mut is_too_long = false;
    loop {
        let read = reader
            .by_ref()
            .take(MAX_LINE_BYTES)
            .read_until(b'\n', line)?;
        let is_complete = line.last() == Some(&b'\n') || (read as u64) < MAX_LINE_BYTES;
        if is_complete {
            return Ok(match (is_too_long, line.is_empty()) {
                (true, _) => Line::TooLong,
                (false, true) => Line::End,
                (false, false) => Line::Complete,
            });
        }
        is_too_long = true;
        line.clear();
    }
}

/// One message per line. The first error is kept, because nobody reads the output after it.
struct Output<'w, W>(Mutex<(&'w mut W, io::Result<()>)>);

impl<W: Write> Output<'_, W> {
    fn write(&self, message: &Value) {
        let mut output = lock(&self.0);
        let (writer, result) = &mut *output;
        if result.is_ok() {
            *result = writeln!(writer, "{message}").and_then(|()| writer.flush());
        }
    }

    fn is_closed(&self) -> bool {
        lock(&self.0).1.is_err()
    }
}

/// Where the answer to a message goes.
#[derive(Clone)]
enum ReplyTo {
    Line,
    /// The answers to a batch share one line, which is written after the last of them.
    Batch(Arc<Mutex<Batch>>),
}

struct Batch {
    unanswered: usize,
    replies: Vec<Value>,
}

/// A tool call that waits or runs.
struct Job {
    id: Value,
    tool: String,
    arguments: Map<String, Value>,
    cancelled: Cancelled,
    reply_to: ReplyTo,
    done: Sender<Event>,
    events: Receiver<Event>,
}

enum Event {
    Done(Value),
    Cancelled,
}

/// What the reader needs to cancel a job.
struct Pending {
    id: Value,
    cancelled: Cancelled,
    events: Sender<Event>,
}

struct Session<'s, 'w, W> {
    output: &'s Output<'w, W>,
    pending: Mutex<Vec<Pending>>,
}

impl<W: Write> Session<'_, '_, W> {
    fn receive_line(&self, line: &[u8], jobs: &Sender<Job>) {
        if line.is_empty() {
            return;
        }
        match serde_json::from_slice(line) {
            Ok(Value::Array(messages)) if !messages.is_empty() => {
                let batch = ReplyTo::Batch(Arc::new(Mutex::new(Batch {
                    unanswered: messages.len(),
                    replies: Vec::new(),
                })));
                for message in &messages {
                    self.receive(message, batch.clone(), jobs);
                }
            }
            Ok(message) => self.receive(&message, ReplyTo::Line, jobs),
            Err(e) => {
                let reason = format!("parse error: {e}");
                self.output
                    .write(&error(&Value::Null, PARSE_ERROR, &reason));
            }
        }
    }

    /// Answers a message, or hands it to the worker.
    fn receive(&self, message: &Value, reply_to: ReplyTo, jobs: &Sender<Job>) {
        let id = message.get("id").filter(|id| !id.is_null());
        let known_id = id.filter(|id| id.is_string() || id.is_number());
        let is_valid_id = id == known_id;
        let known_id = known_id.unwrap_or(&Value::Null);
        let method = match message.get("method") {
            Some(Value::String(method)) if is_valid_id => method.as_str(),
            // An answer to a request that this server never sends.
            None if message.get("result").is_some() || message.get("error").is_some() => {
                return self.reply(&reply_to, None);
            }
            _ => {
                let reason = "invalid request: expected an object with a string `method` and a string or number `id`";
                return self.reply(&reply_to, Some(error(known_id, INVALID_REQUEST, reason)));
            }
        };
        let params = message.get("params").unwrap_or(&Value::Null);
        // Messages without an id expect no answer.
        let Some(id) = id else {
            if method == "notifications/cancelled" {
                self.cancel(params.get("requestId"));
            }
            return self.reply(&reply_to, None);
        };
        let answer = match method {
            "initialize" => success(id, initialize(params)),
            "ping" => success(id, json!({})),
            "tools/list" => success(id, json!({ "tools": tool_definitions() })),
            "tools/call" => match tool_call(params) {
                Ok((tool, arguments)) => {
                    return self.enqueue(id, tool, arguments, reply_to, jobs);
                }
                Err(reason) => error(id, INVALID_PARAMS, &reason),
            },
            other => error(
                id,
                METHOD_NOT_FOUND,
                &format!("method not found: `{other}`"),
            ),
        };
        self.reply(&reply_to, Some(answer));
    }

    fn enqueue(
        &self,
        id: &Value,
        tool: &str,
        arguments: Map<String, Value>,
        reply_to: ReplyTo,
        jobs: &Sender<Job>,
    ) {
        let (done, events) = channel();
        let cancelled = Cancelled::default();
        lock(&self.pending).push(Pending {
            id: id.clone(),
            cancelled: cancelled.clone(),
            events: done.clone(),
        });
        // Fails only without a worker, and then the session is over.
        let _ = jobs.send(Job {
            id: id.clone(),
            tool: tool.to_string(),
            arguments,
            cancelled,
            reply_to,
            done,
            events,
        });
    }

    fn cancel(&self, id: Option<&Value>) {
        let pending = lock(&self.pending);
        for call in pending.iter().filter(|call| Some(&call.id) == id) {
            call.cancelled.set();
            let _ = call.events.send(Event::Cancelled);
        }
    }

    fn work(&self, queue: Receiver<Job>, run_tool: &Arc<ToolRunner>) {
        let mut abandoned = Vec::new();
        for job in queue {
            let (id, reply_to) = (job.id.clone(), job.reply_to.clone());
            let result = if self.output.is_closed() {
                None
            } else {
                run_job(job, run_tool, &mut abandoned)
            };
            let mut pending = lock(&self.pending);
            if let Some(at) = pending.iter().position(|call| call.id == id) {
                pending.remove(at);
            }
            drop(pending);
            self.reply(&reply_to, result.map(|result| success(&id, result)));
        }
    }

    /// Without an answer, a batch still counts the message as handled.
    fn reply(&self, reply_to: &ReplyTo, answer: Option<Value>) {
        let ReplyTo::Batch(batch) = reply_to else {
            if let Some(answer) = answer {
                self.output.write(&answer);
            }
            return;
        };
        let mut batch = lock(batch);
        batch.unanswered -= 1;
        batch.replies.extend(answer);
        if batch.unanswered == 0 && !batch.replies.is_empty() {
            self.output.write(&json!(batch.replies));
        }
    }
}

/// Runs one tool on its own thread. Returns `None` for a cancelled call, which gets no answer.
fn run_job(
    job: Job,
    run_tool: &Arc<ToolRunner>,
    abandoned: &mut Vec<JoinHandle<()>>,
) -> Option<Value> {
    abandoned.retain(|thread| !thread.is_finished());
    // Only for these, because the other tools are quick and need little memory.
    let is_search = matches!(
        job.tool.as_str(),
        "picgrep_search" | "picgrep_contact_sheet"
    );
    while is_search && abandoned.len() >= MAX_ABANDONED && !job.cancelled.is_set() {
        // A cancellation ends the wait at once.
        let _ = job.events.recv_timeout(ABANDONED_CHECK);
        abandoned.retain(|thread| !thread.is_finished());
    }
    if job.cancelled.is_set() {
        return None;
    }
    // Nothing may change the installed packs while the next call already runs.
    let can_be_abandoned = !matches!(job.tool.as_str(), "picgrep_install" | "picgrep_add_pack");
    let Job {
        tool,
        arguments,
        cancelled,
        done,
        events,
        ..
    } = job;
    let (run_tool, signal) = (Arc::clone(run_tool), cancelled.clone());
    let thread = thread::Builder::new()
        .name(tool.clone())
        .stack_size(TOOL_STACK_BYTES)
        .spawn(move || {
            let result = catch_unwind(AssertUnwindSafe(|| run_tool(&tool, &arguments, &signal)));
            let _ =
                done.send(Event::Done(result.unwrap_or_else(|panic| {
                    tool_err(internal_error(&tool, panic.as_ref()))
                })));
        });
    let thread = match thread {
        Ok(thread) => thread,
        Err(e) => return Some(tool_err(format!("cannot start the tool: {e}"))),
    };
    loop {
        match events.recv() {
            Ok(Event::Done(result)) => return (!cancelled.is_set()).then_some(result),
            Ok(Event::Cancelled) if !can_be_abandoned => {}
            _ => {
                abandoned.push(thread);
                return None;
            }
        }
    }
}

/// Only a defect in picgrep gets here. The server goes on with the next call.
fn internal_error(tool: &str, panic: &(dyn Any + Send)) -> String {
    let text = panic.downcast_ref::<String>().map(String::as_str);
    let text = text.or_else(|| panic.downcast_ref::<&str>().copied());
    format!(
        "internal error in `{tool}`: {}. This is a bug in picgrep; please report it at https://github.com/sunmodza/picgrep/issues",
        text.unwrap_or("no details")
    )
}

fn initialize(params: &Value) -> Value {
    let version = match params.get("protocolVersion").and_then(Value::as_str) {
        None => DEFAULT_PROTOCOL_VERSION,
        Some(asked) => PROTOCOL_VERSIONS
            .into_iter()
            .find(|known| *known == asked)
            .unwrap_or(PROTOCOL_VERSIONS[PROTOCOL_VERSIONS.len() - 1]),
    };
    json!({
        "protocolVersion": version,
        "capabilities": { "tools": {} },
        "serverInfo": { "name": "picgrep", "version": env!("CARGO_PKG_VERSION") }
    })
}

fn tool_call(params: &Value) -> Result<(&str, Map<String, Value>), String> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or("missing tool `name`")?;
    if !MCP_TOOLS.contains(&name) {
        return Err(format!(
            "unknown tool `{name}`; the tools are {}",
            MCP_TOOLS.join(", ")
        ));
    }
    match params.get("arguments") {
        None | Some(Value::Null) => Ok((name, Map::new())),
        Some(Value::Object(arguments)) => Ok((name, arguments.clone())),
        Some(_) => Err("`arguments` must be an object".into()),
    }
}

fn success(id: &Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error(id: &Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::io::{pipe, BufReader, Cursor, PipeWriter};
    use std::sync::mpsc::{RecvTimeoutError, SyncSender};
    use std::time::{Duration, Instant};

    use super::*;

    /// Only reached when something is broken.
    const PATIENCE: Duration = Duration::from_secs(30);

    fn echo(tool: &str, arguments: &Map<String, Value>, _: &Cancelled) -> Value {
        json!({ "tool": tool, "arguments": arguments })
    }

    /// Sends all lines at once and returns the lines of the answer.
    fn answers(lines: &[&[u8]], tool: Arc<ToolRunner>) -> Vec<Value> {
        let mut output = Vec::new();
        serve(Cursor::new(lines.join(&b'\n')), &mut output, tool).unwrap();
        let output = String::from_utf8(output).unwrap();
        let lines = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap());
        lines.collect()
    }

    fn answer(line: &str) -> Option<Value> {
        let mut answers = answers(&[line.as_bytes()], Arc::new(echo));
        assert!(answers.len() <= 1, "{line} -> {answers:?}");
        answers.pop()
    }

    fn call(id: u32, tool: &str) -> String {
        json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":tool}}).to_string()
    }

    fn cancel(id: u32) -> String {
        json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":id}})
            .to_string()
    }

    #[test]
    fn invalid_messages_get_the_right_code_and_keep_their_id() {
        for (line, id, code) in [
            ("{not json", json!(null), PARSE_ERROR),
            (r#"{"jsonrpc":"2.0","id":5}"#, json!(5), INVALID_REQUEST),
            (r#"{"id":"a","method":5}"#, json!("a"), INVALID_REQUEST),
            (r#"{"id":{},"method":"ping"}"#, json!(null), INVALID_REQUEST),
            ("42", json!(null), INVALID_REQUEST),
            ("[]", json!(null), INVALID_REQUEST),
            (
                r#"{"id":1,"method":"resources/list"}"#,
                json!(1),
                METHOD_NOT_FOUND,
            ),
            (
                r#"{"id":1,"method":"tools/call"}"#,
                json!(1),
                INVALID_PARAMS,
            ),
            (
                r#"{"id":1,"method":"tools/call","params":{"name":"nope"}}"#,
                json!(1),
                INVALID_PARAMS,
            ),
            (
                r#"{"id":1,"method":"tools/call","params":{"name":"picgrep_plan","arguments":[]}}"#,
                json!(1),
                INVALID_PARAMS,
            ),
        ] {
            let answer = answer(line).unwrap_or_else(|| panic!("no answer to {line}"));
            assert_eq!(answer["id"], id, "{line}");
            assert_eq!(answer["error"]["code"], code, "{line}");
        }
        // Notifications, and an answer to a request that was never sent.
        for line in [
            "",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":6,"result":{}}"#,
            r#"{"jsonrpc":"2.0","id":6,"error":{"code":1,"message":"x"}}"#,
        ] {
            assert_eq!(answer(line), None, "{line}");
        }
    }

    #[test]
    fn missing_arguments_are_an_empty_object() {
        for line in [
            r#"{"id":1,"method":"tools/call","params":{"name":"picgrep_models"}}"#,
            r#"{"id":1,"method":"tools/call","params":{"name":"picgrep_models","arguments":null}}"#,
        ] {
            assert_eq!(answer(line).unwrap()["result"]["arguments"], json!({}));
        }
    }

    #[test]
    fn unreadable_lines_do_not_end_the_session() {
        let long = vec![b'x'; MAX_LINE_BYTES as usize + 5];
        let ping = br#"{"jsonrpc":"2.0","id":3,"method":"ping"}"#;
        let found = answers(&[&[0xff, 0xfe], &long, ping], Arc::new(echo));
        assert_eq!(found.len(), 3, "{found:?}");
        assert_eq!(found[0]["error"]["code"], PARSE_ERROR);
        assert_eq!(found[1]["error"]["code"], INVALID_REQUEST);
        assert_eq!(found[2], json!({"jsonrpc":"2.0","id":3,"result":{}}));
    }

    #[test]
    fn the_protocol_version_is_negotiated() {
        for (asked, expected) in [
            (json!({}), "2025-03-26"),
            (json!({"protocolVersion":"2024-11-05"}), "2024-11-05"),
            (json!({"protocolVersion":"2025-03-26"}), "2025-03-26"),
            (json!({"protocolVersion":"2025-06-18"}), "2025-06-18"),
            (json!({"protocolVersion":"2999-01-01"}), "2025-06-18"),
        ] {
            let request = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":asked});
            let result = &answer(&request.to_string()).unwrap()["result"];
            assert_eq!(result["protocolVersion"], expected, "{request}");
        }
    }

    #[test]
    fn a_batch_gets_one_line_with_all_answers() {
        let batch = format!(
            r#"[{},{{"id":2,"method":"ping"}},{{"method":"notifications/initialized"}},7]"#,
            call(1, "picgrep_models")
        );
        let answers = answer(&batch).unwrap();
        let answers = answers.as_array().unwrap();
        assert_eq!(answers.len(), 3);
        for (id, key) in [
            (json!(1), "result"),
            (json!(2), "result"),
            (json!(null), "error"),
        ] {
            let found = answers.iter().find(|a| a["id"] == id).unwrap();
            assert!(found.get(key).is_some(), "{found}");
        }
        assert_eq!(answer(r#"[{"method":"notifications/initialized"}]"#), None);
    }

    #[test]
    fn a_panic_fails_only_its_own_call() {
        let tool = |tool: &str, _: &Map<String, Value>, _: &Cancelled| {
            assert_ne!(tool, "picgrep_plan", "broken");
            json!("fine")
        };
        let (bad, good) = (call(1, "picgrep_plan"), call(2, "picgrep_models"));
        let answers = answers(&[bad.as_bytes(), good.as_bytes()], Arc::new(tool));
        assert_eq!(answers[0]["id"], 1);
        assert_eq!(answers[0]["result"]["isError"], true);
        assert_eq!(answers[1], json!({"jsonrpc":"2.0","id":2,"result":"fine"}));
    }

    #[test]
    fn a_closed_output_ends_the_session_with_an_error() {
        struct Closed;
        impl Write for Closed {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let input = Cursor::new(r#"{"id":1,"method":"ping"}"#);
        assert!(serve(input, &mut Closed, Arc::new(echo)).is_err());
    }

    /// A session that stays open. Its tools report their start and run until the test releases them.
    /// Only `picgrep_vocab` ends at once.
    struct Live {
        input: Option<PipeWriter>,
        output: Receiver<Value>,
        started: Receiver<String>,
        /// One message ends one tool.
        release: SyncSender<()>,
        server: Option<JoinHandle<()>>,
    }

    struct Lines(Sender<Value>);

    impl Write for Lines {
        fn write(&mut self, line: &[u8]) -> io::Result<usize> {
            // `serve` may write a line in several parts.
            thread_local!(static PART: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });
            PART.with_borrow_mut(|part| {
                part.extend_from_slice(line);
                if part.ends_with(b"\n") {
                    let _ = self.0.send(serde_json::from_slice(part).unwrap());
                    part.clear();
                }
            });
            Ok(line.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Live {
        fn start() -> Self {
            let (reader, input) = pipe().unwrap();
            let (lines, output) = channel();
            let (starts, started) = channel();
            let (release, released) = std::sync::mpsc::sync_channel::<()>(8);
            let (starts, released) = (Mutex::new(starts), Mutex::new(released));
            let tool = move |tool: &str, _: &Map<String, Value>, _: &Cancelled| {
                lock(&starts).send(tool.to_string()).unwrap();
                if tool != "picgrep_vocab" {
                    let _ = lock(&released).recv_timeout(PATIENCE);
                }
                json!("done")
            };
            let server = thread::spawn(move || {
                serve(BufReader::new(reader), &mut Lines(lines), Arc::new(tool)).unwrap();
            });
            Self {
                input: Some(input),
                output,
                started,
                release,
                server: Some(server),
            }
        }

        fn send(&mut self, line: &str) {
            writeln!(self.input.as_mut().unwrap(), "{line}").unwrap();
        }

        fn next_id(&self) -> Value {
            self.output.recv_timeout(PATIENCE).unwrap()["id"].clone()
        }

        fn wait_for_start(&self) -> String {
            self.started.recv_timeout(PATIENCE).unwrap()
        }

        /// Ends the input and returns what was still answered.
        fn finish(mut self) -> Vec<Value> {
            drop(self.input.take());
            self.server.take().unwrap().join().unwrap();
            self.output.iter().map(|line| line["id"].clone()).collect()
        }
    }

    const PING: &str = r#"{"jsonrpc":"2.0","id":99,"method":"ping"}"#;

    #[test]
    fn a_ping_is_answered_while_a_tool_runs() {
        let mut live = Live::start();
        live.send(&call(1, "picgrep_search"));
        live.wait_for_start();
        live.send(PING);
        assert_eq!(live.next_id(), 99);
        live.release.send(()).unwrap();
        assert_eq!(live.next_id(), 1);
        assert!(live.finish().is_empty());
    }

    #[test]
    fn a_cancelled_search_gets_no_answer_and_does_not_block_the_next_call() {
        let mut live = Live::start();
        live.send(&call(1, "picgrep_search"));
        live.wait_for_start();
        live.send(&call(2, "picgrep_search"));
        live.send(&call(3, "picgrep_models"));
        // A call that still waits never starts.
        live.send(&cancel(2));
        live.send(&cancel(1));
        // The first tool still runs.
        assert_eq!(live.wait_for_start(), "picgrep_models");
        live.release.send(()).unwrap();
        live.release.send(()).unwrap();
        assert_eq!(live.next_id(), 3);
        assert!(live.finish().is_empty());
    }

    #[test]
    fn only_a_search_waits_for_cancelled_searches_and_the_wait_can_be_cancelled() {
        let mut live = Live::start();
        for id in [1, 2] {
            live.send(&call(id, "picgrep_search"));
            live.wait_for_start();
            live.send(&cancel(id));
        }
        // Both still run, and a quick tool does not wait for them.
        live.send(&call(3, "picgrep_vocab"));
        assert_eq!(live.wait_for_start(), "picgrep_vocab");
        assert_eq!(live.next_id(), 3);

        live.send(&call(4, "picgrep_contact_sheet"));
        let early = live.started.recv_timeout(Duration::from_millis(100));
        assert_eq!(early, Err(RecvTimeoutError::Timeout));
        live.send(&cancel(4));
        live.send(&call(5, "picgrep_vocab"));
        assert_eq!(live.wait_for_start(), "picgrep_vocab");
        assert_eq!(live.next_id(), 5);

        // The next search starts as soon as one of the old ones has ended.
        live.send(&call(6, "picgrep_search"));
        live.release.send(()).unwrap();
        assert_eq!(live.wait_for_start(), "picgrep_search");
        live.release.send(()).unwrap();
        live.release.send(()).unwrap();
        assert_eq!(live.finish(), [6]);
    }

    #[test]
    fn a_cancelled_install_ends_before_the_next_call_starts() {
        let mut live = Live::start();
        live.send(&call(1, "picgrep_install"));
        live.wait_for_start();
        live.send(&call(2, "picgrep_search"));
        live.send(&cancel(1));
        live.send(PING);
        assert_eq!(live.next_id(), 99);
        let early = live.started.recv_timeout(Duration::from_millis(100));
        assert_eq!(early, Err(RecvTimeoutError::Timeout));
        live.release.send(()).unwrap();
        assert_eq!(live.wait_for_start(), "picgrep_search");
        live.release.send(()).unwrap();
        assert_eq!(live.finish(), [2]);
    }

    #[test]
    fn a_cancelled_call_never_writes_and_a_write_ends_before_the_cancellation() {
        let cancelled = Cancelled::default();
        let (started, start) = channel();
        let writer = {
            let cancelled = cancelled.clone();
            thread::spawn(move || {
                cancelled.write_unless_set(|| {
                    started.send(()).unwrap();
                    thread::sleep(Duration::from_millis(50));
                    Instant::now()
                })
            })
        };
        start.recv_timeout(PATIENCE).unwrap();
        cancelled.set();
        let set_at = Instant::now();
        assert!(writer.join().unwrap() <= set_at);

        let written = catch_unwind(AssertUnwindSafe(|| cancelled.write_unless_set(|| ())));
        assert!(written.is_err());
        // The ended call leaves the lock usable.
        cancelled.set();
    }

    #[test]
    fn waiting_calls_are_finished_in_order_after_the_input_ends() {
        let mut live = Live::start();
        for id in 1..=3 {
            live.send(&call(id, "picgrep_search"));
            live.release.send(()).unwrap();
        }
        assert_eq!(live.finish(), [1, 2, 3]);
    }
}
