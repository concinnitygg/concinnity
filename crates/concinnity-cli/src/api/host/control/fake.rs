//! A session's child on a thread of this process, running a fake app over
//! pipes, for testing both sides of the protocol without starting a process.

use std::io::{self, BufReader, PipeWriter, Write, pipe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use super::super::child::exit::Exit;
use super::super::child::{Process, Spawned};
use super::super::wire;
use super::serve;
use super::watchdog::Watchdog;
use crate::session::{FakeApp, Session, SessionSpec};

/// The status line a fake child's open reports.
pub(in crate::api::host) const COOKING: &str = "Cooking";

// What a killed fake child exits with.
pub(in crate::api::host) const KILLED: Exit = Exit::Signal(9);

/// A child running `app` for `spec` on a thread, as a started process.
pub(in crate::api::host) fn spawn(spec: SessionSpec, app: FakeApp) -> io::Result<Spawned> {
    let (input, mut to_child) = pipe()?;
    writeln!(to_child, "{}", wire::START)?;
    let (from_child, output) = pipe()?;
    let (errors, _) = pipe()?;
    let cut = Arc::new(AtomicBool::new(false));
    let stdout = Arc::new(Mutex::new(Some(output)));
    let output = Arc::new(Mutex::new(Cut {
        inner: Arc::clone(&stdout),
        cut: Arc::clone(&cut),
    }));
    let watchdog = Watchdog::new(Duration::ZERO, || {});
    let killer = watchdog.clone();
    let lingers = app.lingers;
    let thread = std::thread::spawn(move || {
        serve(
            spec,
            move |_, status| {
                status.running(COOKING, Some(0.5));
                Ok(Session::fake(app))
            },
            BufReader::new(input),
            &output,
            &watchdog,
        );
        std::thread::sleep(lingers);
    });
    Ok(Spawned {
        pid: 1,
        input: Box::new(to_child),
        output: Box::new(from_child),
        errors: Box::new(errors),
        process: Box::new(Thread {
            joined: Mutex::new(Some(thread)),
            stdout,
            cut,
            killer,
        }),
    })
}

// The child's thread as its process. A kill silences it and shuts its app
// down, since a thread cannot be ended from outside. Its stdout closes once it
// has exited.
struct Thread {
    joined: Mutex<Option<JoinHandle<()>>>,
    stdout: Stdout,
    cut: Arc<AtomicBool>,
    killer: Watchdog,
}

impl Process for Thread {
    fn wait(&self) -> Exit {
        let thread = lock(&self.joined).take();
        let panicked = thread.is_some_and(|thread| thread.join().is_err());
        lock(&self.stdout).take();
        if self.cut.load(Ordering::SeqCst) {
            KILLED
        } else if panicked {
            Exit::Code(101)
        } else {
            Exit::Code(0)
        }
    }

    fn kill(&self) {
        self.cut.store(true, Ordering::SeqCst);
        let killer = self.killer.clone();
        std::thread::spawn(move || killer.expire());
    }
}

// The child's stdout, until it has exited.
type Stdout = Arc<Mutex<Option<PipeWriter>>>;

// The child's stdout, which says nothing more once it is killed.
struct Cut {
    inner: Stdout,
    cut: Arc<AtomicBool>,
}

impl Write for Cut {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match &mut *lock(&self.inner) {
            Some(inner) if !self.cut.load(Ordering::SeqCst) => inner.write(buf),
            _ => Ok(buf.len()),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        lock(&self.inner).as_mut().map_or(Ok(()), Write::flush)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
