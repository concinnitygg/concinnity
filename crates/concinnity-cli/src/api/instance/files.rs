//! How many files the server's process may have open at once. Each agent and
//! session holds pipes and each call a socket, and a terminal on macOS allows
//! 256 files, which a plan's agents running at once pass.

// Enough for every agent and session at once, and below what macOS allows a
// process whatever its hard limit says.
#[cfg(unix)]
const OPEN_FILES: libc::rlim_t = 4096;

/// Let this process, and those it starts, have `OPEN_FILES` files open, or as
/// many as it may ask for.
#[cfg(unix)]
pub(super) fn allow() {
    let raised = limit().and_then(|mut limit| {
        let wanted = OPEN_FILES.min(limit.rlim_max);
        if wanted < OPEN_FILES {
            tracing::warn!(
                "this system allows {wanted} open files, not {OPEN_FILES}; many agents at once \
                 may need more"
            );
        }
        if limit.rlim_cur >= wanted {
            return Ok(());
        }
        limit.rlim_cur = wanted;
        // SAFETY: `limit` is a valid `rlimit` that the call only reads.
        match unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &raw const limit) } {
            0 => Ok(()),
            _ => Err(std::io::Error::last_os_error()),
        }
    });
    if let Err(e) = raised {
        tracing::warn!("the limit on open files could not be raised: {e}");
    }
}

/// Windows has no such limit to raise.
#[cfg(not(unix))]
pub(super) fn allow() {}

#[cfg(unix)]
fn limit() -> std::io::Result<libc::rlimit> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid `rlimit` that the call fills in.
    match unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut limit) } {
        0 => Ok(limit),
        _ => Err(std::io::Error::last_os_error()),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn a_server_may_open_the_files_its_agents_need() {
        crate::test_support::own_process();
        allow();
        let limit = limit().unwrap();
        assert!(limit.rlim_cur >= OPEN_FILES.min(limit.rlim_max));
    }
}
