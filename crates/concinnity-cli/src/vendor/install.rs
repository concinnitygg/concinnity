//! Installing components for the server: one at a time on request, and the
//! shader tools a session needs before it compiles, each reporting its status
//! for people rather than printing.

use std::path::PathBuf;

use super::catalog::{self, Listed};
use super::component::Component;
use super::fetch::{self, Note};
use super::host::Host;
use super::sdks::SDKS;
use super::tools::{DXC, TINT};
use super::{COMPONENTS, runtime};
use crate::status::{DownloadLines, Reporter};

/// Where this process installs components, and for which host.
#[derive(Debug, Clone)]
pub(crate) struct Vendoring {
    /// The vendor directory, `None` when there is none.
    pub(crate) root: Option<PathBuf>,
    /// This machine, `None` when nothing is vendored for it.
    pub(crate) host: Option<Host>,
}

/// A component installed on request.
#[derive(Debug)]
pub(crate) struct Installed {
    /// Where it is installed.
    pub(crate) dir: PathBuf,
    /// For an SDK, whether its libraries were staged for the next start, or
    /// why not.
    pub(crate) staged: Option<Result<(), String>>,
}

/// A shader tool a session needs that this machine does not have.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MissingTool {
    /// The component that provides it.
    pub(crate) component: &'static str,
    /// Why it is missing, for people.
    pub(crate) reason: String,
}

/// A shader tool, and whether the shader compiler finds it now.
struct ShaderTool {
    component: &'static Component,
    resolves: fn() -> bool,
}

const SHADER_TOOLS: [ShaderTool; 2] = [
    ShaderTool {
        component: &DXC,
        resolves: concinnity_shader::dxc_available,
    },
    ShaderTool {
        component: &TINT,
        resolves: concinnity_shader::tint_available,
    },
];

impl Vendoring {
    /// The vendor directory this process works in, for the machine it runs on.
    pub(crate) fn here() -> Self {
        Self {
            root: super::command::vendor_root(),
            host: Host::current(),
        }
    }

    /// Every component this machine has a release for, and what of it is
    /// installed.
    pub(crate) fn list(&self) -> Vec<Listed> {
        match (&self.root, self.host) {
            (Some(root), Some(host)) => catalog::list(&COMPONENTS, root, host),
            _ => Vec::new(),
        }
    }

    /// Install `component`'s pinned release, unless it is installed, staging
    /// the runtime libraries again when it is an SDK, which applies on the
    /// next start. `accepted` says its terms were accepted, which a component
    /// whose terms are an agreement needs.
    ///
    /// # Errors
    ///
    /// When it has no release for this machine, its terms were not accepted,
    /// there is no vendor directory, or the fetch fails. A staging that fails
    /// is reported in what is returned.
    pub(crate) fn install(
        &self,
        component: &Component,
        accepted: bool,
        status: &Reporter,
    ) -> Result<Installed, String> {
        let installed = self.fetch(component, accepted, status);
        match &installed {
            Ok(installed) => finished(component, installed, status),
            Err(e) => status.failed(&format!("Could not install {}: {e}", component.name)),
        }
        installed
    }

    fn fetch(
        &self,
        component: &Component,
        accepted: bool,
        status: &Reporter,
    ) -> Result<Installed, String> {
        let host = component
            .host_for(self.host, true)
            .map_err(|e| e.to_string())?
            .ok_or("no release for this machine")?;
        if component.needs_acceptance() && !accepted {
            return Err(format!(
                "its terms are an agreement; read them and accept them to install {}",
                component.name
            ));
        }
        let root = self
            .root
            .as_deref()
            .ok_or("there is no vendor directory: not in a Cargo workspace, and no per-user one")?;
        let mut lines = FetchLines::new(component, status);
        let dir = fetch::fetch(component, host, root, false, &mut |note| lines.note(&note))
            .map_err(|e| e.to_string())?;
        let staged = (!component.runtime.is_empty()).then(|| {
            runtime::stage(&SDKS, root, host)
                .map(drop)
                .map_err(|e| e.to_string())
        });
        Ok(Installed { dir, staged })
    }

    /// Make sure the shader tools a session compiles with resolve: dxc, and
    /// Tint as well when it renders with `webgpu`. A missing one is installed
    /// when `install` allows.
    ///
    /// # Errors
    ///
    /// When a tool is missing and is not or cannot be installed.
    pub(crate) fn ensure_shader_tools(
        &self,
        webgpu: bool,
        install: bool,
        status: &Reporter,
    ) -> Result<(), MissingTool> {
        let needed = &SHADER_TOOLS[..if webgpu { 2 } else { 1 }];
        let tools: Vec<(&'static Component, &dyn Fn() -> bool)> = needed
            .iter()
            .map(|tool| (tool.component, &tool.resolves as &dyn Fn() -> bool))
            .collect();
        // The run goes on to open the session, so the install is a step of it
        // rather than its end.
        ensure(&tools, install, |component| {
            self.fetch(component, false, status)?;
            let line = format!("Installed {} {}", component.name, component.release);
            status.running(&line, None);
            Ok(())
        })
    }
}

// What became of an install, for people.
fn finished(component: &Component, installed: &Installed, status: &Reporter) {
    let name = format!("{} {}", component.name, component.release);
    match &installed.staged {
        None => status.done(&format!("Installed {name}")),
        Some(Ok(())) => status.done(&format!(
            "Installed {name}; it applies the next time the server starts"
        )),
        Some(Err(e)) => status.failed(&format!(
            "Installed {name}, but its libraries could not be staged: {e}"
        )),
    }
}

// Make sure each of `tools`, a component and whether it resolves, resolves,
// fetching each that does not with `fetch` when `install` allows.
fn ensure(
    tools: &[(&'static Component, &dyn Fn() -> bool)],
    install: bool,
    mut fetch: impl FnMut(&Component) -> Result<(), String>,
) -> Result<(), MissingTool> {
    for &(tool, resolves) in tools {
        if resolves() {
            continue;
        }
        let missing = |reason: String| MissingTool {
            component: tool.name,
            reason,
        };
        if !install {
            return Err(missing(format!("{} is not installed", tool.name)));
        }
        fetch(tool).map_err(|e| missing(format!("{} could not be installed: {e}", tool.name)))?;
        if !resolves() {
            return Err(missing(format!(
                "{} was installed but does not run on this machine",
                tool.name
            )));
        }
    }
    Ok(())
}

// A fetch's notes as status lines.
struct FetchLines<'a> {
    component: &'a Component,
    status: &'a Reporter,
    download: Option<DownloadLines<'a>>,
}

impl<'a> FetchLines<'a> {
    fn new(component: &'a Component, status: &'a Reporter) -> Self {
        Self {
            component,
            status,
            download: None,
        }
    }

    fn note(&mut self, note: &Note<'_>) {
        let name = self.component.name;
        match note {
            Note::Downloading { .. } => {
                let what = format!("{name} {}", self.component.release);
                self.download = Some(DownloadLines::start(what, self.status));
            }
            Note::Received(received) => {
                if let Some(download) = &mut self.download {
                    download.received(*received);
                }
            }
            Note::Unpacking { .. } => self.status.running(&format!("Unpacking {name}"), None),
            Note::Unstripped { library, why } => {
                tracing::warn!("{name}: {library} keeps its debug information: {why}");
            }
            Note::Present { .. } | Note::Installed { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::path::Path;

    use super::*;
    use crate::status::State;
    use crate::status::tests::kept;
    use crate::vendor::sdks::{STREAMLINE, XESS};

    #[test]
    fn a_tool_that_resolves_is_left_alone() {
        let fetched = RefCell::new(Vec::new());
        let ensured = ensure(&[(&DXC, &|| true), (&TINT, &|| true)], true, |c| {
            fetched.borrow_mut().push(c.name);
            Ok(())
        });
        assert_eq!(ensured, Ok(()));
        assert!(fetched.borrow().is_empty());
    }

    #[test]
    fn a_missing_tool_is_installed_when_allowed_and_named_when_not() {
        let present = RefCell::new(Vec::new());
        let dxc = || present.borrow().contains(&"dxc");
        let tint = || present.borrow().contains(&"tint");
        let install = |c: &Component| {
            present.borrow_mut().push(c.name);
            Ok(())
        };
        assert_eq!(ensure(&[(&DXC, &dxc)], true, install), Ok(()));
        assert_eq!(*present.borrow(), ["dxc"]);

        let refused = ensure(&[(&DXC, &dxc), (&TINT, &tint)], false, |_| Ok(()));
        assert_eq!(
            refused,
            Err(MissingTool {
                component: "tint",
                reason: "tint is not installed".to_string(),
            })
        );
    }

    #[test]
    fn a_tool_that_fails_to_install_or_to_run_is_named() {
        let absent = || false;
        let offline = ensure(&[(&DXC, &absent)], true, |_| Err("offline".to_string()));
        assert_eq!(
            offline.unwrap_err().reason,
            "dxc could not be installed: offline"
        );
        let broken = ensure(&[(&DXC, &absent)], true, |_| Ok(()));
        assert!(broken.unwrap_err().reason.contains("does not run"));
    }

    // An SDK applies on the next start, and one whose libraries could not be
    // staged says so apart from its download.
    #[test]
    fn an_install_says_when_it_applies() {
        let (status, lines) = kept();
        for staged in [None, Some(Ok(())), Some(Err("in use".to_string()))] {
            let installed = Installed {
                dir: PathBuf::from("/vendor/xess"),
                staged,
            };
            finished(&XESS, &installed, &status);
        }
        let release = format!("xess {}", XESS.release);
        let said: Vec<(String, State)> = lines
            .lock()
            .unwrap()
            .iter()
            .map(|(line, _, state)| (line.clone(), *state))
            .collect();
        assert_eq!(
            said,
            [
                (format!("Installed {release}"), State::Done),
                (
                    format!("Installed {release}; it applies the next time the server starts"),
                    State::Done
                ),
                (
                    format!("Installed {release}, but its libraries could not be staged: in use"),
                    State::Failed
                ),
            ]
        );
    }

    #[test]
    fn an_install_that_cannot_start_fails_with_its_reason() {
        let (status, lines) = kept();
        let nowhere = Vendoring {
            root: None,
            host: Some(Host::WindowsX64),
        };
        let refused = nowhere.install(&STREAMLINE, false, &status).unwrap_err();
        assert!(refused.contains("accept"), "{refused}");
        let refused = nowhere.install(&STREAMLINE, true, &status).unwrap_err();
        assert!(refused.contains("vendor directory"), "{refused}");
        let mac = Vendoring {
            root: Some(PathBuf::from("/absent")),
            host: Some(Host::MacosArm64),
        };
        let refused = mac.install(&XESS, true, &status).unwrap_err();
        assert!(refused.contains("no release"), "{refused}");
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 3);
        assert!(lines.iter().all(|(line, _, state)| {
            *state == State::Failed && line.starts_with("Could not install ")
        }));
    }

    #[test]
    fn nothing_is_listed_without_a_vendor_directory() {
        let none = Vendoring {
            root: None,
            host: Host::current(),
        };
        assert!(none.list().is_empty());
        let empty = Vendoring {
            root: Some(Path::new("/absent").to_path_buf()),
            host: Some(Host::LinuxX64),
        };
        assert!(empty.list().iter().any(|l| l.name == "dxc"));
    }
}
