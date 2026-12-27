//! What ends the commands an agent ran once the agent has ended, is stopped,
//! or the server is gone: a small `cn` that starts the agent itself, in a
//! session of its own, and stays its parent. Once the agent exits, the server
//! asks it to end (`SIGTERM`) or the server is gone, it holds still every
//! process that is the agent's, kills them all, and exits as the agent did.
//!
//! What is the agent's: on Linux, everything under the watcher, which takes in
//! every orphan of what it started (a child subreaper), however a command forks
//! or puts itself in the background. On macOS, which has no such thing, every
//! process still under the watcher, every one it has seen there, and every one
//! of a session such a process began, so a command that leaves something in
//! the background and exits is still known. It is told of each fork of a
//! process it knows and looks for the new one at once, and looks at every
//! process every 100 ms. A process is named by its id and when it started, so
//! one that ended is never taken for a later process
//! given the same id.
//!
//! On Windows the agent's job object holds all it starts and ends it with the
//! server, so there is no watcher there.

#[cfg(unix)]
pub(super) use unix::command;
#[cfg(unix)]
pub(crate) use unix::watch;

#[cfg(unix)]
mod unix {
    use std::ffi::OsString;
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::Command;
    use std::time::Duration;

    use super::table::{self, Known, Proc};

    // How many times it looks again for what it has not yet held still, and
    // how long it gives what it killed to be gone.
    const ROUNDS: usize = 16;
    const REAPED: Duration = Duration::from_millis(10);
    // How long it waits for what it signalled to stop, and how often it looks.
    const STOPPING: Duration = Duration::from_millis(100);
    const STOPPED: Duration = Duration::from_micros(100);

    // The signals it ignores, which the agent has as they were.
    const IGNORED: [i32; 3] = [libc::SIGINT, libc::SIGHUP, libc::SIGPIPE];

    /// The command that starts `program` with the watcher `cn` as its parent.
    pub(in crate::api::agent) fn command(cn: &Path, program: &Path) -> Command {
        let mut command = Command::new(cn);
        command.arg(super::super::WATCH).arg("--").arg(program);
        command
    }

    /// Start the agent `command` names, wait for it to exit, for the server's
    /// `SIGTERM` or for the server to be gone, then end all that is the
    /// agent's, and exit as it did.
    pub(crate) fn watch(command: &[OsString]) -> ! {
        let Some((program, args)) = command.split_first() else {
            std::process::exit(2)
        };
        for signal in IGNORED {
            // SAFETY: setting a signal's disposition touches no memory.
            unsafe {
                libc::signal(signal, libc::SIG_IGN);
            }
        }
        // SAFETY: `getppid` only reads the parent's id.
        let server = unsafe { libc::getppid() };
        let waited = blocked(&[libc::SIGTERM, libc::SIGUSR1, libc::SIGCHLD]);
        // A signal ignored by default is dropped on macOS, even while blocked,
        // unless it has a handler. It is never called, as the signal is waited
        // for, and the agent has none, as exec resets it.
        // SAFETY: `action` is plain data, filled in below.
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction = noted as *const () as libc::sighandler_t;
        // SAFETY: `noted` does nothing, so it is safe as a signal's handler,
        // and `action` outlives the call.
        unsafe { libc::sigaction(libc::SIGCHLD, &raw const action, std::ptr::null_mut()) };
        told_of_end(server);
        let mut agent = Command::new(program);
        agent.args(args);
        // SAFETY: the closure runs in the child between fork and exec, and
        // calls only async-signal-safe functions, and `last_os_error`, which
        // reads errno.
        unsafe {
            agent.pre_exec(agent_setup);
        }
        let pid = match agent.spawn() {
            Ok(child) => child.id(),
            Err(e) => {
                eprintln!("cn: {}: {e}", program.to_string_lossy());
                std::process::exit(127)
            }
        };
        // Its input and outputs are the agent's alone, so the server sees them
        // close with the agent.
        drop(detach());
        let me = std::process::id();
        let now = table::list();
        let (Some(&own), Some(&started)) = (
            now.iter().find(|p| p.pid == me),
            now.iter().find(|p| p.pid == pid),
        ) else {
            unknown(pid)
        };
        let known = Known::of(own, started);
        #[cfg(target_os = "macos")]
        let looked = look::start(known);
        let status = wait(&waited, pid);
        #[cfg(target_os = "macos")]
        let known = looked.now();
        end(status, known, own)
    }

    // The handler of `SIGCHLD`, which only has it come.
    extern "C" fn noted(_signal: i32) {}

    // What the agent starts with, between fork and exec: a session of its own,
    // the signals as the server left them, and on Linux the kernel's word to
    // kill it should the watcher be killed.
    fn agent_setup() -> io::Result<()> {
        // SAFETY: `none` is plain data the call fills in.
        let mut none: libc::sigset_t = unsafe { std::mem::zeroed() };
        // SAFETY: `none` is a valid set to empty.
        unsafe { libc::sigemptyset(&raw mut none) };
        // SAFETY: unblocking every signal reads `none` alone.
        unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &raw const none, std::ptr::null_mut()) };
        for signal in IGNORED {
            // SAFETY: setting a signal's disposition touches no memory.
            unsafe { libc::signal(signal, libc::SIG_DFL) };
        }
        // SAFETY: `setsid` takes nothing and the child leads no group yet.
        if unsafe { libc::setsid() } < 0 {
            return Err(io::Error::last_os_error());
        }
        #[cfg(target_os = "linux")]
        // SAFETY: `prctl` here takes only a signal number.
        unsafe {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
        }
        Ok(())
    }

    // Block `signals` in this thread and the threads it starts, to wait for
    // them, and return them as a set.
    fn blocked(signals: &[i32]) -> libc::sigset_t {
        // SAFETY: `set` is plain data the calls fill in.
        let mut set: libc::sigset_t = unsafe { std::mem::zeroed() };
        // SAFETY: `set` is a valid set to empty.
        unsafe { libc::sigemptyset(&raw mut set) };
        for &signal in signals {
            // SAFETY: `set` is a valid set, and `signal` a signal's number.
            unsafe { libc::sigaddset(&raw mut set, signal) };
        }
        // SAFETY: blocking the signals of `set` reads it alone.
        unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &raw const set, std::ptr::null_mut()) };
        set
    }

    // Send this process `SIGUSR1`, which it waits for.
    fn tell_end() {
        // SAFETY: `kill` takes two numbers; this process waits for the signal.
        unsafe {
            libc::kill(own(), libc::SIGUSR1);
        }
    }

    // This process's id.
    fn own() -> libc::pid_t {
        std::process::id().cast_signed()
    }

    // Have `SIGUSR1` come once the server, `server`, is gone; at once when it
    // already is. On Linux it also takes in every orphan of what it starts.
    #[cfg(target_os = "linux")]
    fn told_of_end(server: libc::pid_t) {
        // SAFETY: `prctl` takes numbers alone.
        unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1) };
        // SAFETY: as above. Until this, the kernel kills it with the server's
        // thread that started it, as the server set it to.
        unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGUSR1) };
        // SAFETY: `getppid` only reads the parent's id.
        if unsafe { libc::getppid() } != server {
            tell_end();
        }
    }

    #[cfg(target_os = "macos")]
    fn told_of_end(server: libc::pid_t) {
        let Ok(ident) = usize::try_from(server) else {
            return tell_end();
        };
        // SAFETY: `kqueue` makes a queue this process alone holds.
        let queue = unsafe { libc::kqueue() };
        let exit = look::event(ident, libc::NOTE_EXIT);
        // SAFETY: `exit` is one valid change, and no events are read.
        let added = unsafe {
            libc::kevent(
                queue,
                &raw const exit,
                1,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            )
        };
        // SAFETY: `getppid` only reads the parent's id.
        let gone = unsafe { libc::getppid() } != server;
        if queue < 0 || added < 0 || gone {
            return tell_end();
        }
        let waits = std::thread::Builder::new()
            .name("server".into())
            .spawn(move || {
                let mut out = look::event(0, 0);
                // SAFETY: `out` is room for one event, which the call fills in.
                unsafe {
                    libc::kevent(
                        queue,
                        std::ptr::null(),
                        0,
                        &raw mut out,
                        1,
                        std::ptr::null(),
                    );
                }
                tell_end();
            });
        if waits.is_err() {
            tell_end();
        }
    }

    // Put `/dev/null` in place of this process's input and outputs.
    fn detach() -> io::Result<()> {
        let null = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/null")?;
        for fd in 0..=2 {
            // SAFETY: `dup2` makes `fd` a copy of a descriptor held open here.
            unsafe {
                libc::dup2(null.as_raw_fd(), fd);
            }
        }
        Ok(())
    }

    // Wait for the agent `pid` to exit, reaping each other process that ends
    // under this one, or for the server to ask this to end or to be gone. The
    // agent's raw status, once it exited.
    fn wait(set: &libc::sigset_t, pid: u32) -> Option<i32> {
        loop {
            let mut signal = 0;
            // SAFETY: `set` holds signals blocked in every thread, and `signal`
            // is a number the call writes.
            if unsafe { libc::sigwait(set, &raw mut signal) } != 0 || signal != libc::SIGCHLD {
                return None;
            }
            if let Some(status) = reap(pid) {
                return Some(status);
            }
        }
    }

    // Reap all that has ended under this process, and return the status of
    // `pid` when it is among them.
    fn reap(pid: u32) -> Option<i32> {
        let mut found = None;
        for _ in 0..table::MOST {
            let mut status = 0;
            // SAFETY: `status` is a number the call writes.
            let ended = unsafe { libc::waitpid(-1, &raw mut status, libc::WNOHANG) };
            if ended <= 0 {
                break;
            }
            if ended.cast_unsigned() == pid {
                found = Some(status);
            }
        }
        found
    }

    // Hold still all that is the agent's, as `known` and what is under `own`
    // say, kill it, and exit as the agent did by `status`, or as killed.
    fn end(status: Option<i32>, mut known: Known, own: Proc) -> ! {
        // The agent first, so it starts nothing more while the rest is found.
        // A stop lands once a fork in hand is done, so each round looks again
        // only once all it held has stopped, for what they forked meanwhile;
        // and once all it held is killed, it looks again for what one forked
        // as it was.
        let agent = known.agent();
        table::signal(&agent, libc::SIGSTOP);
        let mut held: Vec<Proc> = vec![agent];
        let mut killed: Vec<Proc> = Vec::new();
        settle(&held);
        for _ in 0..ROUNDS {
            for _ in 0..ROUNDS {
                let now = table::list();
                known.learn(&now, u64::MAX);
                let fresh = unheld(&known, own, &now, &held, &killed);
                if fresh.is_empty() {
                    break;
                }
                hold(&mut held, fresh);
            }
            for proc in &held {
                table::signal(proc, libc::SIGKILL);
            }
            killed.append(&mut held);
            let late = unheld(&known, own, &table::list(), &held, &killed);
            if late.is_empty() {
                break;
            }
            hold(&mut held, late);
        }
        let mut status = status;
        for _ in 0..ROUNDS {
            status = status.or_else(|| reap(agent.pid));
            if status.is_some() {
                break;
            }
            std::thread::sleep(REAPED);
        }
        reap(0);
        exit_as(status)
    }

    // The agent's processes of `now`, but for the watcher `own` and those it
    // has held or killed.
    fn unheld(known: &Known, own: Proc, now: &[Proc], held: &[Proc], killed: &[Proc]) -> Vec<Proc> {
        let had = |p: &Proc| held.iter().chain(killed).any(|h| h.is(p));
        let found = known.members(&[own], now).into_iter();
        found.filter(|p| !p.is(&own) && !had(p)).collect()
    }

    // Stop `fresh` and hold it, once it has stopped, with `held`.
    fn hold(held: &mut Vec<Proc>, fresh: Vec<Proc>) {
        for proc in fresh {
            table::signal(&proc, libc::SIGSTOP);
            held.push(proc);
        }
        settle(held);
    }

    // Wait, for a moment at most, until each of `held` has stopped or ended.
    fn settle(held: &[Proc]) {
        let deadline = std::time::Instant::now() + STOPPING;
        while !held.iter().all(table::still) && std::time::Instant::now() < deadline {
            std::thread::sleep(STOPPED);
        }
    }

    // Kill the agent `pid`, which the process table did not show, and exit as
    // it did.
    fn unknown(pid: u32) -> ! {
        // SAFETY: `kill` takes two numbers; `pid` is an unreaped child's.
        unsafe {
            libc::kill(pid.cast_signed(), libc::SIGKILL);
        }
        let mut status = 0;
        // SAFETY: `status` is a number the call writes.
        let reaped = unsafe { libc::waitpid(pid.cast_signed(), &raw mut status, 0) };
        exit_as((reaped > 0).then_some(status))
    }

    // Exit as a process whose raw status is `status` did.
    fn exit_as(status: Option<i32>) -> ! {
        match status {
            Some(status) if libc::WIFEXITED(status) => {
                std::process::exit(libc::WEXITSTATUS(status))
            }
            Some(status) if libc::WIFSIGNALED(status) => {
                let signal = libc::WTERMSIG(status);
                // SAFETY: setting a signal's disposition touches no memory.
                unsafe { libc::signal(signal, libc::SIG_DFL) };
                let set = blocked(&[]);
                let mut only = set;
                // SAFETY: `only` is a valid set, and `signal` a signal's number.
                unsafe { libc::sigaddset(&raw mut only, signal) };
                // SAFETY: unblocking the signal reads `only` alone.
                unsafe {
                    libc::pthread_sigmask(libc::SIG_UNBLOCK, &raw const only, std::ptr::null_mut())
                };
                // SAFETY: `kill` takes two numbers; its own disposition ends this
                // process as the signal ended the agent.
                unsafe { libc::kill(own(), signal) };
                std::process::exit(128 + signal)
            }
            _ => std::process::exit(1),
        }
    }

    // On macOS, looking for what the agent starts, on two threads of its own:
    // one told of each fork of a process it knows, which looks for the new
    // process at once, and one that looks at every process every `LOOK`.
    #[cfg(target_os = "macos")]
    mod look {
        use std::sync::{Arc, Mutex, PoisonError};
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        use super::super::table::{self, Known, Proc};

        const LOOK: Duration = Duration::from_millis(100);

        // The most forks it is told of at once.
        const FORKS: usize = 64;

        /// What the looking threads know of the agent's.
        pub(super) struct Looked(Arc<Mutex<Known>>);

        impl Looked {
            /// What they know now.
            pub(super) fn now(&self) -> Known {
                self.0
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone()
            }
        }

        /// A change to watch the process `ident` for `fflags`, or room for one.
        pub(super) fn event(ident: usize, fflags: u32) -> libc::kevent {
            libc::kevent {
                ident,
                filter: libc::EVFILT_PROC,
                flags: libc::EV_ADD,
                fflags,
                data: 0,
                udata: std::ptr::null_mut(),
            }
        }

        /// Start looking, knowing `known`.
        pub(super) fn start(known: Known) -> Looked {
            let shared = Arc::new(Mutex::new(known));
            // SAFETY: `kqueue` makes a queue these threads alone use.
            let queue = unsafe { libc::kqueue() };
            if queue >= 0 {
                let forked = Arc::clone(&shared);
                let spawned = std::thread::Builder::new()
                    .name("forks".into())
                    .spawn(move || forks(queue, &forked));
                drop(spawned);
            }
            let looked = Arc::clone(&shared);
            let spawned = std::thread::Builder::new()
                .name("look".into())
                .spawn(move || looks(queue, &looked));
            drop(spawned);
            Looked(shared)
        }

        // Be told on `queue` of the forks of each of `procs`. A process already
        // followed is followed as it was, and one gone since has none.
        fn follow(queue: i32, procs: &[Proc]) {
            if queue < 0 {
                return;
            }
            for proc in procs {
                let Ok(ident) = usize::try_from(proc.pid) else {
                    continue;
                };
                let fork = event(ident, libc::NOTE_FORK);
                // SAFETY: `fork` is one valid change, and no events are read.
                unsafe {
                    libc::kevent(
                        queue,
                        &raw const fork,
                        1,
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null(),
                    )
                };
            }
        }

        // The time now, as a process's start is given: microseconds since 1970.
        fn micros() -> u64 {
            let since = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            u64::try_from(since.as_micros()).unwrap_or(u64::MAX)
        }

        // Look at every process every `LOOK`, and follow the forks of each of
        // the agent's.
        fn looks(queue: i32, known: &Mutex<Known>) -> ! {
            loop {
                let listed = micros();
                let now = table::list();
                let mut shared = known.lock().unwrap_or_else(PoisonError::into_inner);
                shared.learn(&now, listed);
                let seen = shared.seen().to_vec();
                drop(shared);
                follow(queue, &seen);
                std::thread::sleep(LOOK);
            }
        }

        // Wait on `queue` for forks, and know the new processes as the agent's
        // the moment one comes, and follow their forks too.
        fn forks(queue: i32, known: &Mutex<Known>) -> ! {
            loop {
                let mut out = [event(0, 0); FORKS];
                let most = i32::try_from(FORKS).unwrap_or(1);
                // SAFETY: `out` is room for `FORKS` events, which the call fills
                // in at most; with no time given, it waits for one.
                let got = unsafe {
                    libc::kevent(
                        queue,
                        std::ptr::null(),
                        0,
                        out.as_mut_ptr(),
                        most,
                        std::ptr::null(),
                    )
                };
                let got = usize::try_from(got).unwrap_or(0).min(FORKS);
                let forked = out[..got]
                    .iter()
                    .filter(|e| e.fflags & libc::NOTE_FORK != 0);
                let parents = forked.filter_map(|e| u32::try_from(e.ident).ok());
                let children: Vec<Proc> = parents.flat_map(table::children).collect();
                known
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .add(&children);
                follow(queue, &children);
                // What each forked before it was followed, and each as it is
                // now, which may have begun a session since.
                let again: Vec<Proc> = children
                    .iter()
                    .flat_map(|child| {
                        let now = table::info(child.pid.cast_signed()).filter(|p| p.is(child));
                        now.into_iter().chain(table::children(child.pid))
                    })
                    .collect();
                known
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .add(&again);
                follow(queue, &again);
            }
        }
    }
}

// The processes running on this system, and which of them are an agent's.
#[cfg(unix)]
mod table {
    /// The most processes it keeps track of, which no agent comes near.
    pub(super) const MOST: usize = 4096;

    /// A process: its id, its parent's, its session's, and when it started.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Proc {
        pub(super) pid: u32,
        pub(super) ppid: u32,
        pub(super) sid: u32,
        pub(super) start: u64,
    }

    impl Proc {
        /// Whether `other` is this process, whoever its parent now is.
        pub(super) fn is(&self, other: &Self) -> bool {
            self.pid == other.pid && self.start == other.start
        }
    }

    /// What a watcher knows is the agent's: the processes it has seen under
    /// it, and those whose sessions are the agent's should they begin one,
    /// the agent first. A process may begin a session after it was seen, and
    /// leave one behind before it is seen again.
    #[derive(Clone, Debug)]
    pub(super) struct Known {
        seen: Vec<Proc>,
        leaders: Vec<Proc>,
        // Leaders the last listing showed with nothing of their sessions left.
        emptied: Vec<Proc>,
    }

    impl Known {
        /// What the watcher `own` knows once it has started `agent`.
        pub(super) fn of(own: Proc, agent: Proc) -> Self {
            Self {
                seen: vec![own, agent],
                leaders: vec![agent],
                emptied: Vec::new(),
            }
        }

        /// The agent, which leads the first session.
        pub(super) fn agent(&self) -> Proc {
            self.leaders[0]
        }

        /// The processes it has seen that still run, as it last looked.
        #[cfg_attr(
            not(target_os = "macos"),
            expect(dead_code, reason = "only macOS looks")
        )]
        pub(super) fn seen(&self) -> &[Proc] {
            &self.seen
        }

        /// Know `procs` as the agent's, and the sessions they lead.
        #[cfg_attr(
            not(any(target_os = "macos", test)),
            expect(dead_code, reason = "only macOS looks")
        )]
        pub(super) fn add(&mut self, procs: &[Proc]) {
            for proc in procs {
                if self.seen.len() < MOST && !self.seen.iter().any(|s| s.is(proc)) {
                    self.seen.push(*proc);
                }
            }
            self.lead(procs);
        }

        // Take what sessions `procs` begin, or have, as the agent's.
        fn lead(&mut self, procs: &[Proc]) {
            for proc in procs {
                if self.leaders.len() < MOST && !self.leaders.iter().any(|l| l.is(proc)) {
                    self.leaders.push(*proc);
                }
            }
        }

        /// Learn which of `now`, listed from the time `listed`, are the
        /// agent's, and the sessions they lead. One it has seen that is not
        /// in `now` has ended, unless it started after `listed`. One that has
        /// ended with nothing of a session of its id left in two listings in
        /// a row, as one listing can miss a process, is forgotten, but for the
        /// agent, so a later process given its id, and what that starts, is
        /// never taken for the agent's.
        pub(super) fn learn(&mut self, now: &[Proc], listed: u64) {
            let mut members = self.members(&[], now);
            let agent = self.agent();
            let empty = |l: &Proc| {
                !l.is(&agent)
                    && l.start < listed
                    && !members.iter().any(|m| m.is(l) || m.sid == l.pid)
            };
            let emptied = self.leaders.iter().copied().filter(empty);
            let (twice, once): (Vec<Proc>, Vec<Proc>) =
                emptied.partition(|l| self.emptied.iter().any(|e| e.is(l)));
            self.leaders.retain(|l| !twice.iter().any(|t| t.is(l)));
            self.emptied = once;
            self.lead(&members);
            let later = self.seen.iter().filter(|s| s.start >= listed);
            let later: Vec<Proc> = later
                .filter(|s| !members.iter().any(|m| m.is(s)))
                .copied()
                .collect();
            members.extend(later);
            members.truncate(MOST);
            self.seen = members;
        }

        /// The processes of `now` that are the agent's: those it has seen and
        /// `roots`, each of a session one of its leaders began, while no other
        /// process has that leader's id, and all they started, however far down.
        pub(super) fn members(&self, roots: &[Proc], now: &[Proc]) -> Vec<Proc> {
            let reused = |leader: &Proc| now.iter().any(|p| p.pid == leader.pid && !p.is(leader));
            let sessions: Vec<&Proc> = self.leaders.iter().filter(|l| !reused(l)).collect();
            let mut found: Vec<Proc> = now
                .iter()
                .filter(|p| {
                    self.seen.iter().chain(roots).any(|s| s.is(p))
                        || sessions
                            .iter()
                            .any(|l| p.sid == l.pid && p.start >= l.start)
                })
                .copied()
                .collect();
            while found.len() < MOST {
                let more: Vec<Proc> = now
                    .iter()
                    .filter(|p| {
                        !found.iter().any(|f| f.is(p)) && found.iter().any(|f| f.pid == p.ppid)
                    })
                    .copied()
                    .collect();
                if more.is_empty() {
                    break;
                }
                found.extend(more);
            }
            found.truncate(MOST);
            found
        }
    }

    /// Send `proc` the signal `signal` when it is still the process it was.
    pub(super) fn signal(proc: &Proc, signal: i32) {
        let Ok(pid) = i32::try_from(proc.pid) else {
            return;
        };
        if !info(pid).is_some_and(|now| now.is(proc)) {
            return;
        }
        // SAFETY: `kill` takes two numbers and touches no memory. The process
        // was just seen with the start it was known by.
        unsafe {
            libc::kill(pid, signal);
        }
    }

    /// Every process this user can see.
    #[cfg(target_os = "macos")]
    pub(super) fn list() -> Vec<Proc> {
        // SAFETY: a null buffer asks only for the count.
        let count = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) };
        let Ok(count) = usize::try_from(count) else {
            return Vec::new();
        };
        // Room for more than are running, as the list may grow between calls.
        let mut pids: Vec<libc::pid_t> = vec![0; count + 64];
        let Ok(size) = i32::try_from(pids.len() * size_of::<libc::pid_t>()) else {
            return Vec::new();
        };
        // SAFETY: `pids` holds `size` bytes, which the call writes at most.
        let listed = unsafe { libc::proc_listallpids(pids.as_mut_ptr().cast(), size) };
        let Ok(listed) = usize::try_from(listed) else {
            return Vec::new();
        };
        pids.truncate(listed.min(pids.len()));
        pids.into_iter().filter_map(info).collect()
    }

    /// The processes the process `pid` started that still run.
    #[cfg(target_os = "macos")]
    pub(super) fn children(pid: u32) -> Vec<Proc> {
        let mut pids: [libc::pid_t; 256] = [0; 256];
        let Ok(size) = i32::try_from(size_of_val(&pids)) else {
            return Vec::new();
        };
        // SAFETY: `pids` holds `size` bytes, which the call writes at most.
        let listed =
            unsafe { libc::proc_listchildpids(pid.cast_signed(), pids.as_mut_ptr().cast(), size) };
        let listed = usize::try_from(listed).unwrap_or(0).min(pids.len());
        pids[..listed].iter().copied().filter_map(info).collect()
    }

    /// Whether `proc` has stopped, ended or is another process now: one that
    /// can start nothing more.
    #[cfg(target_os = "macos")]
    pub(super) fn still(proc: &Proc) -> bool {
        // The state `proc_bsdinfo` gives a stopped process.
        const SSTOP: u32 = 4;
        bsd(proc.pid.cast_signed()).is_none_or(|info| {
            let start = info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec;
            start != proc.start || info.pbi_status == SSTOP
        })
    }

    // What the system says of the process `pid`, if it runs.
    #[cfg(target_os = "macos")]
    fn bsd(pid: libc::pid_t) -> Option<libc::proc_bsdinfo> {
        // SAFETY: `proc_bsdinfo` is plain data the call fills in.
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let size = i32::try_from(size_of::<libc::proc_bsdinfo>()).ok()?;
        // SAFETY: `info` is `size` bytes, which the call writes at most.
        let got = unsafe {
            libc::proc_pidinfo(pid, libc::PROC_PIDTBSDINFO, 0, (&raw mut info).cast(), size)
        };
        (got == size).then_some(info)
    }

    /// The process `pid`, if it runs.
    #[cfg(target_os = "macos")]
    pub(super) fn info(pid: libc::pid_t) -> Option<Proc> {
        let info = bsd(pid)?;
        // SAFETY: `getsid` only reads the process's session.
        let sid = unsafe { libc::getsid(pid) };
        (sid >= 0).then(|| Proc {
            pid: info.pbi_pid,
            ppid: info.pbi_ppid,
            sid: sid.cast_unsigned(),
            start: info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec,
        })
    }

    /// Every process this user can see.
    #[cfg(not(target_os = "macos"))]
    pub(super) fn list() -> Vec<Proc> {
        let Ok(entries) = std::fs::read_dir("/proc") else {
            return Vec::new();
        };
        entries
            .flatten()
            .filter_map(|entry| {
                let pid: u32 = entry.file_name().to_str()?.parse().ok()?;
                let stat = std::fs::read_to_string(entry.path().join("stat")).ok()?;
                parse_stat(pid, &stat)
            })
            .collect()
    }

    /// Whether `proc` has stopped, ended or is another process now: one that
    /// can start nothing more.
    #[cfg(not(target_os = "macos"))]
    pub(super) fn still(proc: &Proc) -> bool {
        let pid = proc.pid;
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return true;
        };
        let state = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().next());
        parse_stat(pid, &stat).is_none_or(|now| !now.is(proc))
            || matches!(state, Some("T" | "t" | "Z" | "X"))
    }

    /// The process `pid`, if it runs.
    #[cfg(not(target_os = "macos"))]
    pub(super) fn info(pid: libc::pid_t) -> Option<Proc> {
        let pid = pid.cast_unsigned();
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        parse_stat(pid, &stat)
    }

    // A process's `/proc/<pid>/stat`: after its name, which may hold spaces and
    // brackets, its parent is the second field, its session the fourth and its
    // start the twentieth.
    #[cfg(not(target_os = "macos"))]
    fn parse_stat(pid: u32, stat: &str) -> Option<Proc> {
        let (_, rest) = stat.rsplit_once(')')?;
        let fields: Vec<&str> = rest.split_whitespace().collect();
        Some(Proc {
            pid,
            ppid: fields.get(1)?.parse().ok()?,
            sid: fields.get(3)?.parse().ok()?,
            start: fields.get(19)?.parse().ok()?,
        })
    }

    #[cfg(test)]
    mod tests {
        use std::process::Command;

        use super::*;

        fn proc(pid: u32, ppid: u32, sid: u32, start: u64) -> Proc {
            Proc {
                pid,
                ppid,
                sid,
                start,
            }
        }

        fn pids(found: &[Proc]) -> Vec<u32> {
            found.iter().map(|p| p.pid).collect()
        }

        #[test]
        fn what_an_agent_started_is_its_however_it_left() {
            let (own, agent) = (proc(9, 1, 1, 4), proc(10, 9, 10, 5));
            let mut known = Known::of(own, agent);
            let now = [
                own,
                agent,
                // A command, and what it put in the background before it ended.
                proc(11, 10, 10, 6),
                proc(12, 1, 10, 7),
                // A command in a session of its own, and what it left.
                proc(13, 10, 13, 8),
                proc(14, 1, 13, 9),
                // Others of this user's.
                proc(15, 1, 15, 3),
                proc(16, 15, 15, 8),
            ];
            known.learn(&now[..5], u64::MAX);
            assert_eq!(pids(&known.members(&[], &now)), [9, 10, 11, 12, 13, 14]);
            // The agent and the session's leader are gone: their sessions'
            // processes are still known.
            let left = [now[3], now[5], now[6], now[7]];
            assert_eq!(pids(&known.members(&[], &left)), [12, 14]);
            // Not once another process has a leader's id, nor one with an id
            // that was seen.
            let later = [proc(13, 1, 13, 99), proc(14, 1, 13, 9), proc(11, 1, 11, 99)];
            assert_eq!(pids(&known.members(&[], &later)), [] as [u32; 0]);
        }

        #[test]
        fn a_process_seen_before_it_began_a_session_has_what_it_left_there() {
            let (own, agent) = (proc(9, 1, 1, 4), proc(10, 9, 10, 5));
            let mut known = Known::of(own, agent);
            // Seen as it was forked, still in the agent's session.
            known.add(&[proc(13, 10, 10, 8)]);
            // It began a session, put a command in it and ended, unseen.
            let left = [own, agent, proc(14, 1, 13, 9)];
            known.learn(&left, u64::MAX);
            assert_eq!(pids(&known.members(&[], &left)), [9, 10, 14]);
        }

        #[test]
        fn a_session_one_listing_missed_is_still_the_agents() {
            let (own, agent) = (proc(9, 1, 1, 4), proc(10, 9, 10, 5));
            let mut known = Known::of(own, agent);
            let leader = proc(13, 10, 13, 8);
            known.learn(&[own, agent, leader], u64::MAX);
            // The leader ended; a busy listing misses what it left behind.
            known.learn(&[own, agent], u64::MAX);
            // The next shows it.
            let left = [own, agent, proc(14, 1, 13, 9)];
            known.learn(&left, u64::MAX);
            // Seen again, its count starts over: one more miss forgets nothing.
            known.learn(&[own, agent], u64::MAX);
            assert_eq!(pids(&known.members(&[], &left)), [9, 10, 14]);
        }

        #[test]
        fn a_session_that_emptied_is_forgotten_so_its_id_is_no_longer_the_agents() {
            let (own, agent) = (proc(9, 1, 1, 4), proc(10, 9, 10, 5));
            let mut known = Known::of(own, agent);
            // A command in a session of its own.
            let leader = proc(13, 10, 13, 8);
            known.learn(&[own, agent, leader], u64::MAX);
            // It ended, and two listings show nothing of its session left.
            known.learn(&[own, agent], u64::MAX);
            known.learn(&[own, agent], u64::MAX);
            // Another process is given its id, and leaves one in that session.
            let unrelated = [own, agent, proc(14, 1, 13, 99)];
            assert_eq!(pids(&known.members(&[], &unrelated)), [9, 10]);
        }

        #[test]
        fn the_table_lists_a_child_and_its_session_and_kills_it() {
            let mut sleeper = Command::new("sleep").arg("30").spawn().unwrap();
            let (pid, me) = (sleeper.id(), std::process::id());
            let now = list();
            let found = now.iter().find(|p| p.pid == pid).copied().unwrap();
            assert_eq!(found.ppid, me);
            let own = now.iter().find(|p| p.pid == me).map(|p| p.sid);
            assert_eq!(Some(found.sid), own);
            signal(&found, libc::SIGKILL);
            assert!(sleeper.wait().is_ok());
        }

        #[cfg(not(target_os = "macos"))]
        #[test]
        fn a_stat_line_names_the_parent_the_session_and_the_start() {
            let stat = "42 (a (b) c) S 7 42 41 0 -1 4194560 1 0 0 0 0 0 0 0 20 0 1 0 123456 0 0";
            assert_eq!(parse_stat(42, stat), Some(proc(42, 7, 41, 123_456)));
        }
    }
}
