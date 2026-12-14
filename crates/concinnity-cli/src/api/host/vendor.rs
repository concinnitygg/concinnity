//! The tools that list and install the pinned third-party components, which
//! the host answers beside its queue, so a download holds up no session.

use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use serde_json::{Map, Value, json};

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
        description: "Download one component's pinned release, check it against its pinned sha256 and install it, unless it is installed. Its progress is reported as status lines. An SDK applies the next time the server starts: `next_start` says so, and `stage_error` says why its libraries could not be staged.",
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
}

impl Vendor {
    pub(in crate::api) fn new(vendoring: Vendoring, feed: Feed) -> Self {
        Self {
            vendoring,
            feed,
            pending: Pending::default(),
        }
    }

    /// Answer a call to `tool` through `reply`: a list at once, an install
    /// from a thread of its own once it is done.
    pub(in crate::api) fn call(
        &self,
        tool: &'static VendorTool,
        arguments: Map<String, Value>,
        reply: Reply,
    ) {
        let args = match tool.arguments(arguments) {
            Ok(args) => args,
            Err(e) => return reply.send(call_result(Err(e))),
        };
        match tool.run {
            VendorCall::List => reply.send(call_result(Ok(self.list()))),
            VendorCall::Fetch => match fetched(args) {
                Ok((component, accept)) => {
                    let install = Install {
                        component,
                        accept,
                        vendoring: self.vendoring.clone(),
                        status: self.feed.reporter(),
                        reply,
                        _pending: self.pending.enter(),
                    };
                    start(install, on_a_thread);
                }
                Err(e) => reply.send(call_result(Err(e))),
            },
        }
    }

    /// Wait until every install started has answered.
    pub(in crate::api) fn settle(&self) {
        self.pending.wait();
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
        let installed = self
            .vendoring
            .install(self.component, self.accept, &self.status)
            .map(|installed| reply_of(self.component, &installed))
            .map_err(|e| format!("vendor-fetch: {e}"));
        self.reply.send(call_result(installed));
    }
}

// Hand `install` to `spawn`, answering it with an error when no worker takes it.
fn start(install: Install, spawn: impl FnOnce(Install) -> Result<(), Install>) {
    if let Err(refused) = spawn(install) {
        let error = "vendor-fetch: no thread could be started for the install".to_string();
        refused.reply.send(call_result(Err(error)));
    }
}

// Run `install` on a thread of its own, or give it back when none starts. The
// thread waits for it, so `install` is never lost with a thread that failed to
// start.
fn on_a_thread(install: Install) -> Result<(), Install> {
    let (handoff, taken) = channel::<Install>();
    let spawned = std::thread::Builder::new()
        .name("vendor-fetch".to_string())
        .spawn(move || {
            if let Ok(install) = taken.recv() {
                install.run();
            }
        });
    match spawned {
        Ok(_) => handoff.send(install).map_err(|refused| refused.0),
        Err(_) => Err(install),
    }
}

// How many installs have yet to answer.
#[derive(Clone, Default)]
struct Pending(Arc<(Mutex<usize>, Condvar)>);

impl Pending {
    fn enter(&self) -> Entered {
        *self.count() += 1;
        Entered(self.clone())
    }

    fn wait(&self) {
        let (_, settled) = &*self.0;
        let mut count = self.count();
        while *count > 0 {
            count = settled.wait(count).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn count(&self) -> MutexGuard<'_, usize> {
        self.0.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

// One pending install, counted until it is dropped.
struct Entered(Pending);

impl Drop for Entered {
    fn drop(&mut self) {
        *self.0.count() -= 1;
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
        let (sender, replies) = channel();
        let Value::Object(arguments) = arguments else {
            panic!("arguments are an object");
        };
        let reply = Reply::new(move |result| sender.send(result).expect("the test waits"));
        vendor.call(find(name).expect(name), arguments, reply);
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
            _pending: pending.enter(),
        };
        start(install, Err);
        let result = replies
            .recv_timeout(Duration::from_secs(5))
            .expect("an answer");
        assert_eq!(result["isError"], true);
        pending.wait();
    }

    #[test]
    fn settling_waits_for_each_pending_install() {
        let pending = Pending::default();
        let answered = Arc::new(Mutex::new(false));
        let entered = pending.enter();
        let worker = {
            let answered = Arc::clone(&answered);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                *answered.lock().unwrap() = true;
                drop(entered);
            })
        };
        pending.wait();
        assert!(*answered.lock().unwrap());
        worker.join().unwrap();
        pending.wait();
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
