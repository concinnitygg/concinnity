//! The tools that list and install the pinned third-party components, which
//! the host answers beside its queue, so a download holds up no session.

use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use serde_json::{Map, Value, json};

use super::Caller;
use crate::api::feed::Feed;
use crate::api::topic::Topic;
use crate::api::transport::server::Reply;
use crate::api::transport::tools::call_result;
use crate::api::verb::{Access, Args, Kind, Tool, optional, required};
use crate::vendor::{self, Vendoring};

/// Which vendor tool a call is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VendorCall {
    List,
    Fetch,
}

/// A tool that lists or installs components.
pub(crate) type VendorTool = Tool<VendorCall>;

pub(crate) const VENDOR_TOOLS: &[VendorTool] = &[
    Tool {
        name: "vendor-list",
        topic: Topic::Vendor,
        description: "List the pinned third-party components this machine has a release for: each one's summary, pinned release, what of it is installed, and the terms it comes under.",
        access: Access::ReadOnly,
        params: &[],
        run: VendorCall::List,
    },
    Tool {
        name: "vendor-fetch",
        topic: Topic::Vendor,
        description: "Download one component's pinned release, check it against its pinned sha256 and install it, unless it is installed. Only the server's page may call it, so MCP clients are not offered it. Its progress is reported as status lines. An SDK applies the next time the server starts: `next_start` says so, and `stage_error` says why its libraries could not be staged.",
        access: Access::Mutating,
        params: &[
            required(
                "name",
                Kind::Choice(&vendor::NAMES),
                "The component, as `vendor-list` names it.",
            ),
            optional(
                "accept",
                Kind::Flag,
                "Accept the component's terms, which one whose terms are an agreement needs. Defaults to false.",
            ),
        ],
        run: VendorCall::Fetch,
    },
];

/// Whether `caller` is offered `tool`: listing is anyone's, installing only
/// the page's.
pub(in crate::api) fn serves(tool: &VendorTool, caller: Caller) -> bool {
    tool.run == VendorCall::List || caller == Caller::Console
}

/// The vendor tool named `name`.
pub(in crate::api) fn find(name: &str) -> Option<&'static VendorTool> {
    VENDOR_TOOLS.iter().find(|tool| tool.name == name)
}

/// Answers the vendor tools for the components in `vendoring`, reporting each
/// install's progress to `feed`.
#[derive(Clone)]
pub(in crate::api) struct Vendor {
    vendoring: Vendoring,
    feed: Feed,
    pending: Pending,
    worker: Worker,
}

impl Vendor {
    pub(in crate::api) fn new(vendoring: Vendoring, feed: Feed) -> Self {
        Self {
            vendoring,
            feed,
            pending: Pending::default(),
            worker: Worker::default(),
        }
    }

    /// Answer a call to `tool` from `caller` through `reply`: a list at once,
    /// an install once the one thread installs run on has run it.
    pub(in crate::api) fn call(
        &self,
        tool: &'static VendorTool,
        caller: Caller,
        arguments: Map<String, Value>,
        reply: Reply,
    ) {
        if !serves(tool, caller) {
            let error = format!(
                "{}: only the server's page installs components; ask the person to install it there",
                tool.name
            );
            return reply.send(call_result(Err(error)));
        }
        let args = match tool.arguments(arguments) {
            Ok(args) => args,
            Err(e) => return reply.send(call_result(Err(e))),
        };
        match tool.run {
            VendorCall::List => reply.send(call_result(Ok(self.list()))),
            VendorCall::Fetch => match fetched(args) {
                Ok((component, accept)) => {
                    let Some(pending) = self.pending.enter() else {
                        let error = "vendor-fetch: the server is ending".to_string();
                        return reply.send(call_result(Err(error)));
                    };
                    let install = Install {
                        component,
                        accept,
                        vendoring: self.vendoring.clone(),
                        status: self.feed.reporter(),
                        reply,
                        _pending: pending,
                    };
                    start(install, |install| self.worker.push(install));
                }
                Err(e) => reply.send(call_result(Err(e))),
            },
        }
    }

    /// Refuse further installs and wait until every one asked for has
    /// answered.
    pub(in crate::api) fn settle(&self) {
        self.pending.close_and_wait();
    }

    fn list(&self) -> Value {
        json!({
            "vendor": self.vendoring.root.as_deref().map(std::path::Path::to_string_lossy),
            "components": self.vendoring.list(),
        })
    }
}

// One `vendor-fetch` call, counted as pending until it has answered.
struct Install {
    component: &'static vendor::Component,
    accept: bool,
    vendoring: Vendoring,
    status: crate::status::Reporter,
    reply: Reply,
    _pending: Entered,
}

impl Install {
    fn run(self) {
        let Self {
            component,
            accept,
            vendoring,
            status,
            reply,
            _pending,
        } = self;
        answer(reply, || {
            vendoring
                .install(component, accept, &status)
                .map(|installed| reply_of(component, &installed))
                .map_err(|e| format!("vendor-fetch: {e}"))
        });
    }
}

// Answer `reply` with what `work` returns, or with an error when it panics, so
// the worker lives on to run the installs queued behind it.
fn answer(reply: Reply, work: impl FnOnce() -> Result<Value, String>) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err("vendor-fetch: the install failed unexpectedly".to_string()));
    reply.send(call_result(result));
}

// Hand `install` to `spawn`, answering it with an error when no worker takes it.
fn start(install: Install, spawn: impl FnOnce(Install) -> Result<(), Install>) {
    if let Err(refused) = spawn(install) {
        let error = "vendor-fetch: no thread could be started for the install".to_string();
        refused.reply.send(call_result(Err(error)));
    }
}

// The one thread installs run on, one after another, started by the first, so
// many calls hold no more threads than one.
#[derive(Clone, Default)]
struct Worker(Arc<Mutex<Option<Sender<Install>>>>);

impl Worker {
    // Queue `install`, or give it back when no thread can run it.
    fn push(&self, install: Install) -> Result<(), Install> {
        let mut queue = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let install = match queue.as_ref() {
            Some(running) => match running.send(install) {
                Ok(()) => return Ok(()),
                Err(refused) => refused.0,
            },
            None => install,
        };
        let (sender, taken) = channel::<Install>();
        let spawned = std::thread::Builder::new()
            .name("vendor-fetch".to_string())
            .spawn(move || taken.into_iter().for_each(Install::run));
        if spawned.is_err() {
            *queue = None;
            return Err(install);
        }
        let queued = sender.send(install).map_err(|refused| refused.0);
        *queue = Some(sender);
        queued
    }
}

// How many installs have yet to answer, and whether more are taken.
#[derive(Clone, Default)]
struct Pending(Arc<(Mutex<Count>, Condvar)>);

#[derive(Default)]
struct Count {
    pending: usize,
    closed: bool,
}

impl Pending {
    // Count one more install, unless installs are no longer taken.
    fn enter(&self) -> Option<Entered> {
        let mut count = self.count();
        if count.closed {
            return None;
        }
        count.pending += 1;
        Some(Entered(self.clone()))
    }

    fn close_and_wait(&self) {
        let (_, settled) = &*self.0;
        let mut count = self.count();
        count.closed = true;
        while count.pending > 0 {
            count = settled.wait(count).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn count(&self) -> MutexGuard<'_, Count> {
        self.0.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

// One pending install, counted until it is dropped.
struct Entered(Pending);

impl Drop for Entered {
    fn drop(&mut self) {
        self.0.count().pending -= 1;
        self.0.0.1.notify_all();
    }
}

// What `vendor-fetch` answers for `installed`: where it is, and for an SDK
// whether it applies on the next start or why its libraries were not staged.
fn reply_of(component: &vendor::Component, installed: &vendor::Installed) -> Value {
    let mut reply = json!({
        "name": component.name,
        "release": component.release,
        "dir": installed.dir.to_string_lossy(),
    });
    match &installed.staged {
        None => {}
        Some(Ok(())) => reply["next_start"] = json!(true),
        Some(Err(e)) => reply["stage_error"] = json!(e),
    }
    reply
}

// The component a `vendor-fetch` call names, and whether it accepts its terms.
fn fetched(args: Args) -> Result<(&'static vendor::Component, bool), String> {
    #[derive(serde::Deserialize)]
    struct FetchArgs {
        name: String,
        #[serde(default)]
        accept: bool,
    }
    let FetchArgs { name, accept } = args.parse()?;
    let component =
        vendor::find(&name).ok_or_else(|| format!("vendor-fetch: no component is named {name}"))?;
    Ok((component, accept))
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::vendor::Host;

    fn ask(vendor: &Vendor, name: &str, arguments: Value) -> Value {
        ask_as(vendor, Caller::Console, name, arguments)
    }

    fn ask_as(vendor: &Vendor, caller: Caller, name: &str, arguments: Value) -> Value {
        let (sender, replies) = channel();
        let Value::Object(arguments) = arguments else {
            panic!("arguments are an object");
        };
        let reply = Reply::new(move |result| sender.send(result).expect("the test waits"));
        vendor.call(find(name).expect(name), caller, arguments, reply);
        let result = replies
            .recv_timeout(Duration::from_secs(20))
            .expect("an answer");
        serde_json::from_str(result["content"][0]["text"].as_str().expect("text")).expect("JSON")
    }

    fn vendor_in(tree: &TempTree, host: Host) -> Vendor {
        let vendoring = Vendoring {
            root: Some(tree.path().to_path_buf()),
            host: Some(host),
        };
        Vendor::new(vendoring, Feed::default())
    }

    #[test]
    fn the_list_names_what_this_machine_can_install() {
        let tree = TempTree::new();
        tree.write("dxc-1.9.2607-linux-x86_64/bin/dxc", b"");
        let listed = ask(&vendor_in(&tree, Host::LinuxX64), "vendor-list", json!({}));
        assert_eq!(listed["ok"], true);
        let components = listed["components"].as_array().expect("components");
        let names: Vec<&str> = components
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        assert_eq!(names[..2], ["dxc", "tint"]);
        assert!(!names.contains(&"xess"), "no release for Linux");
        assert_eq!(components[0]["installed"]["state"], "installed");
        assert_eq!(components[1]["installed"]["state"], "missing");
    }

    #[test]
    fn an_sdk_reply_says_when_it_applies() {
        let installed = |staged| vendor::Installed {
            dir: "/vendor/xess".into(),
            staged,
        };
        let (dxc, xess) = (vendor::find("dxc").unwrap(), vendor::find("xess").unwrap());
        let tool = reply_of(dxc, &installed(None));
        assert_eq!(tool["name"], "dxc");
        assert!(tool.get("next_start").is_none() && tool.get("stage_error").is_none());
        let staged = reply_of(xess, &installed(Some(Ok(()))));
        assert_eq!(staged["next_start"], true);
        let unstaged = reply_of(xess, &installed(Some(Err("in use".to_string()))));
        assert_eq!(unstaged["stage_error"], "in use");
        assert!(unstaged.get("next_start").is_none());
    }

    #[test]
    fn an_install_no_thread_takes_is_answered_and_not_left_pending() {
        let (sender, replies) = channel();
        let pending = Pending::default();
        let install = Install {
            component: vendor::find("dxc").unwrap(),
            accept: false,
            vendoring: Vendoring {
                root: None,
                host: None,
            },
            status: crate::status::Reporter::none(),
            reply: Reply::new(move |result| sender.send(result).expect("the test waits")),
            _pending: pending.enter().unwrap(),
        };
        start(install, Err);
        let result = replies
            .recv_timeout(Duration::from_secs(5))
            .expect("an answer");
        assert_eq!(result["isError"], true);
        pending.close_and_wait();
    }

    // Installs queue on the one worker, which answers each in turn.
    #[test]
    fn installs_queue_on_one_worker() {
        let (sender, replies) = channel();
        let worker = Worker::default();
        let pending = Pending::default();
        for _ in 0..3 {
            let sender = sender.clone();
            let install = Install {
                component: vendor::find("dxc").unwrap(),
                accept: false,
                vendoring: Vendoring {
                    root: None,
                    host: None,
                },
                status: crate::status::Reporter::none(),
                reply: Reply::new(move |_| {
                    sender
                        .send(std::thread::current().id())
                        .expect("the test waits");
                }),
                _pending: pending.enter().unwrap(),
            };
            assert!(worker.push(install).is_ok());
        }
        let threads: Vec<std::thread::ThreadId> = (0..3)
            .map(|_| {
                replies
                    .recv_timeout(Duration::from_secs(5))
                    .expect("an answer")
            })
            .collect();
        assert_ne!(threads[0], std::thread::current().id());
        assert!(threads.iter().all(|thread| *thread == threads[0]));
        pending.close_and_wait();
    }

    #[test]
    fn an_install_that_panics_is_answered_with_an_error() {
        let (sender, replies) = channel();
        let reply = Reply::new(move |result| sender.send(result).expect("the test waits"));
        answer(reply, || panic!("install"));
        let result = replies
            .recv_timeout(Duration::from_secs(5))
            .expect("an answer");
        assert_eq!(result["isError"], true);
    }

    #[test]
    fn an_mcp_client_lists_components_but_cannot_install_one() {
        let tree = TempTree::new();
        let vendor = vendor_in(&tree, Host::LinuxX64);
        let listed = ask_as(&vendor, Caller::Mcp, "vendor-list", json!({}));
        assert_eq!(listed["ok"], true);
        let refused = ask_as(
            &vendor,
            Caller::Mcp,
            "vendor-fetch",
            json!({ "name": "dxc" }),
        );
        let error = refused["error"].as_str().expect("an error");
        assert!(
            error.starts_with("vendor-fetch: only the server's page"),
            "{error}"
        );
        assert!(
            !tree.path().join("vendor").exists(),
            "nothing was installed"
        );
    }

    #[test]
    fn a_fetch_after_settling_is_refused() {
        let tree = TempTree::new();
        let vendor = vendor_in(&tree, Host::LinuxX64);
        vendor.settle();
        let refused = ask(&vendor, "vendor-fetch", json!({ "name": "dxc" }));
        assert_eq!(refused["error"], "vendor-fetch: the server is ending");
    }

    #[test]
    fn settling_waits_for_each_pending_install() {
        let pending = Pending::default();
        let answered = Arc::new(Mutex::new(false));
        let entered = pending.enter().unwrap();
        let worker = {
            let answered = Arc::clone(&answered);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                *answered.lock().unwrap() = true;
                drop(entered);
            })
        };
        pending.close_and_wait();
        assert!(*answered.lock().unwrap());
        worker.join().unwrap();
        assert!(pending.enter().is_none(), "settled installs take no more");
    }

    // Each refusal comes before anything is downloaded.
    #[test]
    fn a_fetch_that_cannot_start_says_why() {
        let tree = TempTree::new();
        let windows = vendor_in(&tree, Host::WindowsX64);
        for (arguments, needle) in [
            (json!({}), "name"),
            (json!({ "name": "slang" }), "slang"),
            (json!({ "name": "streamline" }), "accept"),
        ] {
            let refused = ask(&windows, "vendor-fetch", arguments);
            assert_eq!(refused["ok"], false);
            let error = refused["error"].as_str().unwrap();
            assert!(error.contains(needle), "{error}");
        }
        let mac = vendor_in(&tree, Host::MacosArm64);
        let refused = ask(
            &mac,
            "vendor-fetch",
            json!({ "name": "xess", "accept": true }),
        );
        assert!(
            refused["error"].as_str().unwrap().contains("no release"),
            "{refused}"
        );
    }
}
