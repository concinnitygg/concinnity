// The argv mirrors of engine types. The value-enum derives live here so no
// layer below the command line carries a clap dependency.
use crate::command::export::BundleFormat;

// Where `run` runs an application other than this machine's own window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum RunPlatformArg {
    Web,
}

// The coding agent `install-skill` writes a skill for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum SkillTargetArg {
    Claude,
}

// The argv face of the export `BundleFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum BundleFormatArg {
    Zip,
    Dir,
}

impl From<BundleFormatArg> for BundleFormat {
    fn from(f: BundleFormatArg) -> Self {
        match f {
            BundleFormatArg::Zip => Self::Zip,
            BundleFormatArg::Dir => Self::Dir,
        }
    }
}
