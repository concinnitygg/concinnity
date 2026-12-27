//! How a world's shader buckets change while it runs, the same way on every
//! backend: installed as their scene pins, evicted as it unpins, and rebuilt
//! when a Shader's files or the engine's templates change. A backend says what
//! it builds a bucket from and how it lets go of a displaced one
//! ([`BucketHost`]).
//!
//! A Shader's grass variants follow its own bucket through all of it. Every
//! pipeline a change needs is built before any is installed, so a failed build
//! keeps the live ones whole.

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::components::ShaderPrograms;
use crate::render::backend::error::RenderResult;
use crate::render::backend::{PipelineBuilder, PipelineSwap, PreparedPipelines, WorldShaders};
use crate::render::shader::programs::surface::SurfaceVariant;
use crate::render::shader::world_pipelines::{WorldPipelines, check_rebuild, replace_bucket};

/// One shader bucket's pipelines: the main pass's, and the G-buffer pre-pass's
/// when it has one.
pub trait BucketPair {
    /// Whether the pair has its pre-pass half.
    fn has_prepass(&self) -> bool;

    /// Which of its Shader's main fragments the pair draws with.
    fn variant(&self) -> SurfaceVariant;
}

/// A backend that draws a world's shader buckets, which gives it
/// [`WorldShaders`].
pub trait BucketHost {
    /// What the backend builds for one bucket.
    type Pair: BucketPair;

    /// The buckets past the default.
    fn buckets(&self) -> &WorldPipelines<Self::Pair>;

    /// The buckets past the default, to change.
    fn buckets_mut(&mut self) -> &mut WorldPipelines<Self::Pair>;

    /// The pair in `prepared`, when it was built against the targets the
    /// backend draws into now.
    fn prepared_pair(&self, prepared: PreparedPipelines) -> Option<Self::Pair>;

    /// Build `bucket`'s pair from `programs`, its main fragment the `variant`
    /// one.
    ///
    /// # Errors
    ///
    /// Returns an error if the main pass's pipeline fails to build, or the
    /// backend has no main pass to build it for.
    fn build_pair(
        &self,
        bucket: usize,
        programs: &ShaderPrograms,
        variant: SurfaceVariant,
    ) -> RenderResult<Self::Pair>;

    /// Replace the default bucket's pair, which the main pass keeps as its own,
    /// with `prepared` or one built from `programs`.
    ///
    /// # Errors
    ///
    /// Returns an error, keeping the live pair, if the replacement fails to
    /// build.
    fn replace_default(
        &mut self,
        programs: &ShaderPrograms,
        prepared: Option<Self::Pair>,
    ) -> RenderResult<()>;

    /// Let go of a pair the table no longer holds, which frames in flight may
    /// still draw with.
    fn retire_pair(&self, displaced: Self::Pair);

    /// A builder of world Shader and volume pipelines against what the backend
    /// draws into now, for a streaming or hot-reload worker.
    fn worker_builder(&self) -> Arc<dyn PipelineBuilder>;
}

impl<H: BucketHost> WorldShaders for H {
    fn install_world_shader(
        &mut self,
        bucket: u32,
        programs: &ShaderPrograms,
        prepared: Option<PreparedPipelines>,
    ) -> RenderResult<()> {
        install_shader(self, bucket, programs, prepared)
    }

    fn evict_world_shader(&mut self, bucket: u32) {
        evict_shader(self, bucket);
    }

    fn update_world_shader(
        &mut self,
        bucket: u32,
        programs: &ShaderPrograms,
        prepared: Option<PreparedPipelines>,
    ) -> RenderResult<PipelineSwap> {
        update_shader(self, bucket, programs, prepared)
    }

    fn pipeline_builder(&self) -> Option<Arc<dyn PipelineBuilder>> {
        Some(self.worker_builder())
    }
}

// Install Shader `shader`'s bucket and its grass variants, replacing whatever
// they hold. The Shader's own pair is `prepared` when the backend can still
// draw with it.
fn install_shader<H: BucketHost>(
    host: &mut H,
    shader: u32,
    programs: &ShaderPrograms,
    prepared: Option<PreparedPipelines>,
) -> RenderResult<()> {
    let pair = pair_for(host, shader, programs, prepared, false)?;
    let family = build_family(host, shader, programs, true)?;
    install_pair(host, shader, pair)?;
    install_family(host, family)
}

// Empty Shader `shader`'s bucket and its grass variants'.
fn evict_shader<H: BucketHost>(host: &mut H, shader: u32) {
    let family = host.buckets().family(shader);
    for bucket in family.chain([shader]) {
        if let Some(displaced) = host.buckets_mut().evict(bucket) {
            host.retire_pair(displaced);
        }
    }
}

// Replace Shader `shader`'s installed pairs with ones from fresh `programs`,
// its own with `prepared` when the backend can still draw with it. A bucket
// that holds nothing stays empty.
fn update_shader<H: BucketHost>(
    host: &mut H,
    shader: u32,
    programs: &ShaderPrograms,
    prepared: Option<PreparedPipelines>,
) -> RenderResult<PipelineSwap> {
    if shader == 0 {
        let prepared = prepared.and_then(|p| host.prepared_pair(p));
        let family = build_family(host, 0, programs, false)?;
        host.replace_default(programs, prepared)?;
        install_family(host, family)?;
        return Ok(PipelineSwap::Swapped);
    }
    host.buckets().slot(shader)?;
    let Some(live) = host.buckets().get(shader as usize) else {
        return Ok(PipelineSwap::NotResident);
    };
    let pair = pair_for(host, shader, programs, prepared, live.has_prepass())?;
    let family = build_family(host, shader, programs, false)?;
    install_pair(host, shader, pair)?;
    install_family(host, family)?;
    Ok(PipelineSwap::Swapped)
}

/// A pair from `build` for every installed bucket past the default, given the
/// bucket and its live pair.
///
/// # Errors
///
/// Returns an error if any pair fails to build or would drop a live pre-pass,
/// so the caller keeps every live one.
pub fn rebuild_installed<P: BucketPair>(
    buckets: &WorldPipelines<P>,
    mut build: impl FnMut(usize, &P) -> RenderResult<P>,
) -> RenderResult<Vec<(usize, P)>> {
    let mut rebuilt = Vec::new();
    for bucket in buckets.resident_buckets() {
        let Some(live) = buckets.get(bucket) else {
            continue;
        };
        let fresh = build(bucket, live)?;
        check_rebuild(bucket, live.has_prepass(), fresh.has_prepass())?;
        rebuilt.push((bucket, fresh));
    }
    Ok(rebuilt)
}

/// Swap in the pairs [`rebuild_installed`] built. One whose bucket was evicted
/// since is dropped.
pub fn swap_rebuilt<H: BucketHost>(host: &mut H, rebuilt: Vec<(usize, H::Pair)>) {
    for (bucket, fresh) in rebuilt {
        let live = host.buckets_mut().get_mut(bucket);
        if let Some(displaced) = live.map(|live| core::mem::replace(live, fresh)) {
            host.retire_pair(displaced);
        }
    }
}

// The pair to put in `bucket`, which has a pre-pass to keep when
// `live_prepass`: `prepared` when it draws what the bucket does and keeps that,
// else one built here.
fn pair_for<H: BucketHost>(
    host: &H,
    bucket: u32,
    programs: &ShaderPrograms,
    prepared: Option<PreparedPipelines>,
    live_prepass: bool,
) -> RenderResult<H::Pair> {
    host.buckets().slot(bucket)?;
    let index = bucket as usize;
    let variant = host.buckets().variant(index);
    replace_bucket(
        index,
        live_prepass,
        prepared
            .and_then(|p| host.prepared_pair(p))
            .filter(|p| p.variant() == variant),
        H::Pair::has_prepass,
        || host.build_pair(index, programs, variant),
    )
}

// Shader `shader`'s grass variants built from `programs`: all of them to
// `install` the Shader, else only those already installed.
fn build_family<H: BucketHost>(
    host: &H,
    shader: u32,
    programs: &ShaderPrograms,
    install: bool,
) -> RenderResult<Vec<(u32, H::Pair)>> {
    let mut built = Vec::new();
    for bucket in host.buckets().family(shader) {
        let live = host.buckets().get(bucket as usize);
        if !install && live.is_none() {
            continue;
        }
        let live_prepass = live.is_some_and(H::Pair::has_prepass);
        built.push((
            bucket,
            pair_for(host, bucket, programs, None, live_prepass)?,
        ));
    }
    Ok(built)
}

fn install_family<H: BucketHost>(host: &mut H, built: Vec<(u32, H::Pair)>) -> RenderResult<()> {
    for (bucket, pair) in built {
        install_pair(host, bucket, pair)?;
    }
    Ok(())
}

fn install_pair<H: BucketHost>(host: &mut H, bucket: u32, pair: H::Pair) -> RenderResult<()> {
    if let Some(displaced) = host.buckets_mut().install(bucket, pair)? {
        host.retire_pair(displaced);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
