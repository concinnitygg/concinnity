//! The decal records on Metal: the ones each of the frame's views picked,
//! ringed over the frames in flight. The light cull bins them into the cluster
//! grid and the main pass reads them while it shades.

use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::uniforms::GpuDecal;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice};

use super::context::bytes_of_slice;
use super::frame_rings::TransientRing;

pub(crate) struct DecalState {
    ring: TransientRing,
    // This frame's records. `None` before the first frame uploads any.
    pub records_buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

impl DecalState {
    pub(super) fn new(frames_in_flight: usize) -> Self {
        Self {
            ring: TransientRing::new(frames_in_flight.max(1)),
            records_buf: None,
        }
    }

    // Copy the frame's `rows` into `slot`'s buffer and point `records_buf` at it.
    pub(super) fn upload(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        rows: &[GpuDecal],
        slot: usize,
    ) -> RenderResult<()> {
        self.records_buf = Some(self.ring.write(device, slot, bytes_of_slice(rows))?);
        Ok(())
    }
}
