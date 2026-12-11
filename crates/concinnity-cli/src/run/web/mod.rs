//! `cn run --platform web`: the application's web build, served to a browser on
//! this machine.

mod server;

use std::io;
use std::path::Path;

use concinnity_engine::shutdown::ShutdownToken;
use concinnity_host::scratch::Scratch;

use crate::command::Target;
use crate::command::export::export_web_folder;

/// Serve the web export already in `from`, else export the application `target`
/// names into a temporary folder and serve that, until Ctrl+C.
///
/// # Errors
///
/// When there is no application to export and no `from`, the export fails, or
/// the folder cannot be served.
pub(crate) fn run_web(target: Target<'_>, from: Option<&Path>) -> io::Result<()> {
    if let Some(folder) = from {
        return serve(folder);
    }
    if target.find()?.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no application here to export for the web; --from <DIR> serves a web export \
             made earlier",
        ));
    }
    let scratch = Scratch::dir("web")?;
    let folder = export_web_folder(&target, scratch.path())?;
    serve(&folder)
}

// Returns on Ctrl+C rather than dying to it, so the temporary folder goes.
fn serve(folder: &Path) -> io::Result<()> {
    let shutdown = ShutdownToken::new();
    let _interrupts = concinnity_runtime::cancel_on_interrupt(shutdown.clone());
    server::serve(folder, &shutdown)
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_host::store::paths::StateTree;

    #[test]
    fn with_no_application_the_run_asks_for_a_folder() {
        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();
        crate::project::open(StateTree::at(dir.path()));
        let refused = run_web(Target::default(), None).unwrap_err();
        crate::test_support::isolate_state_dir();

        assert_eq!(refused.kind(), io::ErrorKind::NotFound);
        assert!(refused.to_string().contains("--from"), "{refused}");
    }

    #[test]
    fn a_folder_that_is_not_there_is_refused() {
        let dir = concinnity_testing::TempTree::new();
        let missing = dir.join("no-such-export");
        let refused = run_web(Target::default(), Some(&missing)).unwrap_err();
        assert!(refused.to_string().contains("no-such-export"), "{refused}");
    }
}
