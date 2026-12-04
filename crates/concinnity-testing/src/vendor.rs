//! The checkout's vendor directory, for a test that runs a built binary away
//! from the checkout.

use std::path::PathBuf;

use crate::source::workspace_root;

/// Where `concinnity vendor` puts the third-party tools and layers this
/// checkout develops with. A binary finds them from the workspace around its
/// working directory, so a test that starts one elsewhere hands it this path.
/// The binary loads what is here; the test reads no test data from it.
///
/// # Panics
///
/// Panics if no ancestor of this crate declares a workspace.
pub fn vendor_dir() -> PathBuf {
    workspace_root().join("vendor")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vendor_dir_sits_at_the_workspace_root() {
        let dir = vendor_dir();
        assert_eq!(dir.parent(), Some(workspace_root().as_path()));
        assert!(dir.ends_with("vendor"));
    }
}
