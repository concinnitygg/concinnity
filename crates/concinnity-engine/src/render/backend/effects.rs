//! Particle emitters, added and removed while the world runs.
//!
//! They are a slot table the scene keeps: the caller hands over a record and
//! gets back the index it will remove by, and a backend answers only for the
//! passes that draw them.

use crate::render::backend::error::{RenderError, RenderResult};

/// The GPU side of the particle passes: the pipelines every emitter runs
/// through and each emitter's own pool. The emitter table itself is the
/// scene's [`ParticleSystem`](crate::render::particles::ParticleSystem).
///
/// Defaulted for a backend without the passes: it has no pipelines to make
/// ready, so a runtime emitter is refused with [`RenderError::Unsupported`]
/// rather than silently accepted and never drawn.
pub trait EmitterPass {
    /// Make the particle passes ready to run an emitter, building their
    /// pipelines on first use, so a world that never had an emitter pays
    /// nothing until the first add.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::Unsupported`] on a backend without the passes,
    /// or an error if their pipelines cannot be built.
    fn ensure_emitter_pass(&mut self) -> RenderResult<()> {
        Err(RenderError::Unsupported { op: "add_emitter" })
    }

    /// Allocate emitter `id`'s GPU pool and spawn counter for `record`, and
    /// bind its albedo, so the simulation can tick it from the next frame.
    ///
    /// # Errors
    ///
    /// Returns an error if the pool cannot be allocated.
    fn create_emitter(
        &mut self,
        id: usize,
        record: &crate::render::particles::ParticleEmitterRecord,
    ) -> RenderResult<()> {
        let _ = (id, record);
        Ok(())
    }

    /// Release emitter `id`'s GPU pool once it is removed, keeping it alive
    /// for whatever frame in flight still reads it.
    fn destroy_emitter(&mut self, id: usize) {
        let _ = id;
    }
}
