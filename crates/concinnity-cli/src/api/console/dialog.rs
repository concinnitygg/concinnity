//! The operating system's own folder dialog, which `projects/pick` opens on
//! this machine: a browser never tells a page a folder's path, but the server
//! runs where the person sits. Each platform's own tool shows it, so no window
//! code is linked in: `osascript` on macOS, PowerShell on Windows, and `zenity`
//! or else `kdialog` on Linux. The tool is started as a session's child is, so
//! it never outlives the server: on macOS, where that guard is the child's
//! stdin, a shell around `osascript` ends it once its stdin closes. One dialog
//! is open at a time: opening another closes the one before, whose pick is then
//! answered as cancelled.

use std::io::{Read as _, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::api::host::{Exit, Process, start};

// The dialog's title, or its prompt where it has no title.
const PROMPT: &str = "Pick a folder for your apps";

/// What the person did with the dialog.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::api) enum Picked {
    Folder(PathBuf),
    Cancelled,
    /// No dialog could be opened on this machine, and why.
    Unavailable(String),
}

/// The dialog, open at most once at a time.
#[derive(Default)]
pub(in crate::api) struct Dialog {
    open: Mutex<Option<Open>>,
}

// The tool showing the dialog now, and its stdin, whose closing ends it where
// that is its guard.
struct Open {
    process: Arc<dyn Process>,
    input: Box<dyn Write + Send>,
    // Whether closing its stdin ends it. Such a tool is not killed: killing
    // the shell before it has started its watcher would leave the dialog's own
    // process behind.
    guarded: bool,
}

impl Open {
    fn close(self) {
        drop(self.input);
        if !self.guarded {
            self.process.kill();
        }
    }
}

impl Dialog {
    /// Show the dialog and wait for the person, closing any shown before.
    pub(in crate::api) fn pick(&self) -> Picked {
        if let Some(why) = no_desktop() {
            return Picked::Unavailable(why);
        }
        let mut missing = Vec::new();
        for tool in tools() {
            match self.run(&tool) {
                Ok(picked) => return picked,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => missing.push(tool.program),
                Err(e) => {
                    return Picked::Unavailable(format!("{} could not start: {e}", tool.program));
                }
            }
        }
        Picked::Unavailable(format!(
            "no folder dialog is installed (looked for {})",
            missing.join(" and ")
        ))
    }

    fn run(&self, tool: &Tool) -> std::io::Result<Picked> {
        let mut command = Command::new(tool.program);
        command.args(&tool.args);
        let spawned = start(command, |_| Ok(()))?;
        let process: Arc<dyn Process> = Arc::from(spawned.process);
        let mut errors = spawned.errors;
        let stderr = std::thread::Builder::new()
            .name("dialog-stderr".to_string())
            .spawn(move || {
                let mut text = String::new();
                drop(errors.read_to_string(&mut text));
                text
            });
        let open = Open {
            process: Arc::clone(&process),
            input: spawned.input,
            guarded: tool.guarded,
        };
        let stderr = match stderr {
            Ok(stderr) => stderr,
            Err(e) => {
                open.close();
                process.wait();
                return Err(e);
            }
        };
        if let Some(before) = self.lock().replace(open) {
            before.close();
        }
        let mut stdout = String::new();
        let mut output = spawned.output;
        let read = output.read_to_string(&mut stdout);
        let exit = process.wait();
        // Taken out of the slot, which also closes its stdin, unless a newer
        // pick closed it and took its place.
        let replaced = {
            let mut open = self.lock();
            let ours = open
                .as_ref()
                .is_some_and(|open| Arc::ptr_eq(&open.process, &process));
            if ours {
                drop(open.take());
            }
            !ours
        };
        let stderr = stderr.join().unwrap_or_default();
        if replaced {
            return Ok(Picked::Cancelled);
        }
        if read.is_err() {
            return Ok(Picked::Unavailable(
                "the folder dialog gave a path that is not text".to_string(),
            ));
        }
        Ok(answer(exit, &stdout, &stderr, tool.cancelled))
    }

    fn lock(&self) -> MutexGuard<'_, Option<Open>> {
        self.open.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

// A program that shows the dialog and prints the folder picked.
struct Tool {
    program: &'static str,
    args: Vec<String>,
    // The code it exits with when the person cancels, where it does not
    // print nothing and succeed.
    cancelled: Option<i32>,
    // Whether it runs under `STDIN_GUARD`, so closing its stdin ends it.
    guarded: bool,
}

// What the tool's exit and output say the person did.
fn answer(exit: Exit, stdout: &str, stderr: &str, cancelled: Option<i32>) -> Picked {
    match exit {
        // A byte order mark some tools write first is not part of the path.
        Exit::Code(0) => match stdout
            .trim_start_matches('\u{feff}')
            .trim_end_matches(['\r', '\n'])
        {
            "" => Picked::Cancelled,
            folder => Picked::Folder(PathBuf::from(folder)),
        },
        Exit::Code(code) if Some(code) == cancelled => Picked::Cancelled,
        exit => {
            let said = stderr.trim();
            let why = if said.is_empty() {
                exit.reason()
            } else {
                said.to_string()
            };
            Picked::Unavailable(format!("the folder dialog did not open: {why}"))
        }
    }
}

#[cfg(target_os = "macos")]
fn tools() -> Vec<Tool> {
    // Cancel is error -128, answered here with nothing. The dialog floats over
    // other windows without `activate`, which `osascript` only times out on
    // after two seconds.
    let script = [
        "try".to_string(),
        format!("return POSIX path of (choose folder with prompt \"{PROMPT}\")"),
        "on error number -128".to_string(),
        "return \"\"".to_string(),
        "end try".to_string(),
    ];
    let mut args = vec!["osascript".to_string()];
    args.extend(script.into_iter().flat_map(|line| ["-e".to_string(), line]));
    vec![Tool::guarded(args, None)]
}

// The shell that runs `command` and ends it once the shell's stdin closes, as
// it does however the server ends. The tool itself never reads its stdin.
#[cfg(all(unix, any(target_os = "macos", test)))]
const STDIN_GUARD: &str = "exec 3<&0
\"$@\" </dev/null &
tool=$!
(cat <&3 >/dev/null 2>&1; kill $tool 2>/dev/null) >/dev/null 2>&1 &
watcher=$!
exec 3<&-
wait $tool
status=$?
kill $watcher 2>/dev/null
exit $status";

#[cfg(all(unix, any(target_os = "macos", test)))]
impl Tool {
    // A `/bin/sh` that runs `command` under `STDIN_GUARD`, so closing its
    // stdin ends it.
    fn guarded(command: Vec<String>, cancelled: Option<i32>) -> Self {
        let mut args = vec!["-c".to_string(), STDIN_GUARD.to_string(), "sh".to_string()];
        args.extend(command);
        Self {
            program: "/bin/sh",
            args,
            cancelled,
            guarded: true,
        }
    }
}

#[cfg(windows)]
fn tools() -> Vec<Tool> {
    // The dialog's owner is a window kept over the others, so the dialog opens
    // in front of the browser. It prints the folder as UTF-8 with no byte order
    // mark, and nothing when the person cancels.
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; \
         [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false; \
         $owner = New-Object System.Windows.Forms.Form -Property @{{ TopMost = $true; ShowInTaskbar = $false }}; \
         $dialog = New-Object System.Windows.Forms.FolderBrowserDialog -Property @{{ Description = '{PROMPT}'; ShowNewFolderButton = $true }}; \
         if ($dialog.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) {{ $dialog.SelectedPath }}; \
         $owner.Dispose()"
    );
    let args = ["-NoProfile", "-NonInteractive", "-STA", "-Command", &script];
    vec![Tool {
        program: "powershell",
        args: args.iter().map(|arg| (*arg).to_string()).collect(),
        cancelled: None,
        guarded: false,
    }]
}

#[cfg(all(unix, not(target_os = "macos")))]
fn tools() -> Vec<Tool> {
    let title = format!("--title={PROMPT}");
    vec![
        Tool {
            program: "zenity",
            args: vec![
                "--file-selection".into(),
                "--directory".into(),
                title.clone(),
            ],
            cancelled: Some(1),
            guarded: false,
        },
        Tool {
            program: "kdialog",
            args: vec!["--getexistingdirectory".into(), ".".into(), title],
            cancelled: Some(1),
            guarded: false,
        },
    ]
}

// Why this machine has no desktop to show a dialog on, where it can tell.
// Without one, zenity and kdialog exit as they do when cancelled.
#[cfg(all(unix, not(target_os = "macos")))]
#[expect(
    clippy::disallowed_methods,
    reason = "the display servers a desktop session runs are published as environment variables"
)]
fn no_desktop() -> Option<String> {
    let shown = ["DISPLAY", "WAYLAND_DISPLAY"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()));
    (!shown).then(|| "this machine has no desktop to show a folder dialog on".to_string())
}

#[cfg(not(all(unix, not(target_os = "macos"))))]
fn no_desktop() -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    // A tool that prints `line` and then waits a minute unless its stdin closes.
    #[cfg(unix)]
    fn waiting(line: &str) -> Tool {
        let script = format!("echo {line}; exec sleep 60");
        Tool::guarded(vec!["sh".into(), "-c".into(), script], None)
    }

    // A pick a newer one closes is answered as cancelled, not as a dialog that
    // could not open, and the tool is gone at once.
    #[cfg(unix)]
    #[test]
    fn a_pick_a_newer_one_replaces_is_cancelled() {
        let dialog = Arc::new(Dialog::default());
        let first = {
            let dialog = Arc::clone(&dialog);
            std::thread::spawn(move || dialog.run(&waiting("/first")).unwrap())
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while dialog.lock().is_none() {
            assert!(
                std::time::Instant::now() < deadline,
                "the first pick never opened"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let started = std::time::Instant::now();
        let second = {
            let dialog = Arc::clone(&dialog);
            std::thread::spawn(move || dialog.run(&waiting("/second")).unwrap())
        };
        assert_eq!(first.join().unwrap(), Picked::Cancelled);
        assert!(started.elapsed() < std::time::Duration::from_secs(30));
        if let Some(second) = dialog.lock().take() {
            second.close();
        }
        second.join().unwrap();
        assert!(dialog.lock().is_none());
    }

    // The guard ends the tool once its stdin closes, so a tool that never reads
    // it still goes with the server.
    #[cfg(unix)]
    #[test]
    fn closing_its_stdin_ends_the_tool() {
        let tool = waiting("/apps");
        let mut command = Command::new(tool.program);
        command.args(&tool.args);
        let spawned = start(command, |_| Ok(())).unwrap();
        let started = std::time::Instant::now();
        drop(spawned.input);
        spawned.process.wait();
        assert!(started.elapsed() < std::time::Duration::from_secs(30));
    }

    #[test]
    fn the_folder_printed_is_the_pick() {
        let picked = answer(Exit::Code(0), "/work/apps/\n", "", None);
        assert_eq!(picked, Picked::Folder(PathBuf::from("/work/apps/")));
        let picked = answer(Exit::Code(0), "C:\\apps\r\n", "", None);
        assert_eq!(picked, Picked::Folder(PathBuf::from("C:\\apps")));
        let marked = answer(Exit::Code(0), "\u{feff}C:\\apps\r\n", "", None);
        assert_eq!(marked, Picked::Folder(PathBuf::from("C:\\apps")));
        assert_eq!(
            answer(Exit::Code(0), "\u{feff}\r\n", "", None),
            Picked::Cancelled
        );
    }

    #[test]
    fn nothing_printed_or_the_cancel_code_is_a_cancel() {
        assert_eq!(answer(Exit::Code(0), "\n", "", None), Picked::Cancelled);
        let warned = "Gtk-WARNING: no transient parent";
        assert_eq!(
            answer(Exit::Code(1), "", warned, Some(1)),
            Picked::Cancelled
        );
    }

    #[test]
    fn any_other_end_says_why_no_dialog_opened() {
        let Picked::Unavailable(why) = answer(
            Exit::Code(1),
            "",
            "No user interaction allowed. (-1713)\n",
            None,
        ) else {
            panic!("not unavailable");
        };
        assert!(
            why.ends_with("No user interaction allowed. (-1713)"),
            "{why}"
        );
        let Picked::Unavailable(why) = answer(Exit::Code(5), "", "", Some(1)) else {
            panic!("not unavailable");
        };
        assert!(why.ends_with("exited with code 5"), "{why}");
    }
}
