//! Built-in shader hot reload as a backend tracks it: whether built-in shader
//! sources resolve disk-first, the flag a reload request raises, and the
//! template generation that keeps a pipeline built from older templates from
//! being installed after a reload, and lets a failed lazy build retry once a
//! reload offers new sources. [`ShaderReloadHost`] applies a request the same
//! way on every backend.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::render::backend::error::RenderResult;
use crate::render::probe::book::ProbeBook;
use crate::render::shader::pipeline_set::{PipelineSet, rebuild};

/// A backend's shader hot-reload state.
pub struct ShaderReload {
    /// True when built-in shader sources resolve from disk first.
    pub enabled: bool,
    /// Bumped by every engine-template reload, so a world Shader pipeline a
    /// worker built from the templates before it is never installed after it.
    pub generation: u64,
    pending: Option<Arc<AtomicBool>>,
}

impl ShaderReload {
    /// Reload state for a backend, with a request flag only when `enabled`.
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            generation: 0,
            pending: enabled.then(|| Arc::new(AtomicBool::new(false))),
        }
    }

    /// The flag a reload request sets, shared with whoever raises it. `None`
    /// when reload is off.
    pub fn flag(&self) -> Option<Arc<AtomicBool>> {
        self.pending.as_ref().map(Arc::clone)
    }

    /// True when a reload has been requested. Always false when reload is
    /// off, so a shipped build never enters the reload branch.
    pub fn requested(&self) -> bool {
        self.pending
            .as_ref()
            .is_some_and(|f| f.load(Ordering::SeqCst))
    }

    /// Lower the request flag, whatever the reload's outcome, so a failed
    /// rebuild does not retry every frame.
    pub fn clear(&self) {
        if let Some(flag) = &self.pending {
            flag.store(false, Ordering::SeqCst);
        }
    }
}

/// A backend that rebuilds its built-in pipelines when a shader reload is
/// requested.
pub trait ShaderReloadHost: Sized + 'static {
    /// Every set of built-in pipelines the backend rebuilds.
    const PIPELINE_SETS: &'static [&'static dyn PipelineSet<Self>];

    /// The backend's reload state.
    fn shader_reload(&mut self) -> &mut ShaderReload;

    /// Wait for the GPU work still using the old pipelines, where rebuilding
    /// them requires it.
    fn drain_for_reload(&mut self);

    /// The reflection probes, whose baked cubes the replaced shaders lit.
    fn probe_book(&mut self) -> &mut ProbeBook;

    /// Apply a requested reload: rebuild every pipeline set from the current
    /// sources under a new generation, then rebake the probes under them. The
    /// request clears either way, and a failed rebuild keeps the old pipelines
    /// and cubes.
    ///
    /// # Errors
    ///
    /// Returns only a device failure; any other rebuild error is logged.
    fn apply_shader_reload(&mut self) -> RenderResult<()> {
        if !self.shader_reload().requested() {
            return Ok(());
        }
        self.shader_reload().clear();
        self.drain_for_reload();
        self.shader_reload().generation += 1;
        match rebuild(self, Self::PIPELINE_SETS, true) {
            Ok(()) => {
                tracing::info!("hot-reload: shader pipelines rebuilt");
                self.probe_book().rebake();
            }
            Err(e) if e.is_device_failure() => return Err(e),
            Err(e) => tracing::error!("hot-reload: shader rebuild failed: {}", e),
        }
        Ok(())
    }
}

/// A lazily built pass's failed build, held so a broken build is reported once
/// rather than every frame, until the next shader reload.
#[derive(Debug, Default, Clone, Copy)]
pub struct FailedBuild(Option<u64>);

impl FailedBuild {
    /// True when a build already failed at reload `generation`, so it is not
    /// retried before the next reload.
    pub fn blocks(&self, generation: u64) -> bool {
        self.0 == Some(generation)
    }

    /// Record a build that failed at reload `generation`.
    pub fn fail(&mut self, generation: u64) {
        self.0 = Some(generation);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::backend::error::{DeviceLostReason, RenderError};
    use crate::render::probe::capture::ProbePlacement;
    use crate::render::shader::pipeline_set::Pipelines;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    // A backend with one probe baked and one pipeline set, which builds unless
    // `broken` names an error to fail with.
    struct Host {
        reload: ShaderReload,
        probes: ProbeBook,
        broken: Option<fn() -> RenderError>,
        pipeline: u64,
        calls: Vec<&'static str>,
    }

    const SET: Pipelines<Host, u64> = Pipelines {
        build: |h, _| Some(h.broken.map_or(Ok(h.reload.generation), |e| Err(e()))),
        install: |h, p| {
            h.calls.push("install");
            h.pipeline = p;
        },
    };

    impl ShaderReloadHost for Host {
        const PIPELINE_SETS: &'static [&'static dyn PipelineSet<Self>] = &[&SET];

        fn shader_reload(&mut self) -> &mut ShaderReload {
            &mut self.reload
        }

        fn drain_for_reload(&mut self) {
            self.calls.push("drain");
        }

        fn probe_book(&mut self) -> &mut ProbeBook {
            &mut self.probes
        }
    }

    fn host(broken: Option<fn() -> RenderError>) -> Host {
        let mut probes = ProbeBook::new();
        probes.reset(
            vec![ProbePlacement::from_center_extents([0.0; 3], [1.0; 3])],
            false,
        );
        let reload = ShaderReload::new(true);
        reload
            .flag()
            .expect("enabled")
            .store(true, Ordering::SeqCst);
        Host {
            reload,
            probes,
            broken,
            pipeline: 0,
            calls: Vec::new(),
        }
    }

    #[test]
    fn a_rebuilt_reload_installs_a_new_generation_and_rebakes_the_probes_once() {
        let mut h = host(None);
        h.apply_shader_reload().unwrap();
        assert_eq!(h.calls, ["drain", "install"]);
        assert_eq!((h.reload.generation, h.pipeline), (1, 1));
        assert_eq!(h.probes.take_request().map(|(p, _)| p.len()), Some(1));
        assert!(!h.reload.requested());
        h.apply_shader_reload().unwrap();
        assert_eq!(h.calls.len(), 2, "no request, no rebuild");
    }

    #[test]
    fn a_failed_rebuild_keeps_the_pipelines_and_probes_and_clears_the_request() {
        let mut h = host(Some(|| RenderError::Other(String::from("bad shader"))));
        h.apply_shader_reload().unwrap();
        assert_eq!(h.calls, ["drain"], "nothing installs");
        assert_eq!((h.reload.generation, h.pipeline), (1, 0));
        assert!(h.probes.take_request().is_none());
        assert!(!h.reload.requested());
    }

    #[test]
    fn only_a_device_failure_is_returned() {
        let mut h = host(Some(|| RenderError::DeviceLost {
            reason: DeviceLostReason::Removed,
            detail: String::new(),
        }));
        assert!(h.apply_shader_reload().is_err());
        assert!(h.probes.take_request().is_none());
        assert!(!h.reload.requested());
    }

    #[test]
    fn a_failed_build_blocks_until_the_next_reload() {
        let mut failed = FailedBuild::default();
        assert!(!failed.blocks(0));
        failed.fail(0);
        assert!(failed.blocks(0));
        assert!(!failed.blocks(1));
        failed.fail(1);
        assert!(failed.blocks(1));
    }

    #[test]
    fn a_disabled_reload_has_no_flag_and_never_fires() {
        let reload = ShaderReload::new(false);
        assert!(reload.flag().is_none());
        assert!(!reload.requested());
    }

    #[test]
    fn a_raised_flag_is_requested_until_cleared() {
        let reload = ShaderReload::new(true);
        reload
            .flag()
            .expect("enabled")
            .store(true, Ordering::SeqCst);
        assert!(reload.requested());
        reload.clear();
        assert!(!reload.requested());
    }
}
