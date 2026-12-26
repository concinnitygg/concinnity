//! The decal records on Metal: the scene's table ringed over the frames in
//! flight, each slot's copy rewritten only when it is fresh or behind a change.
//! The light cull bins the records into the cluster grid and the main pass
//! reads them while it shades.

use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::decal::DecalSet;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice};

use super::context::{bytes_of_slice, write_buffer_region};
use super::frame_rings::TransientRing;

pub(crate) struct DecalState {
    ring: TransientRing,
    // This frame's copy of the table. `None` before the first frame builds one.
    pub records_buf: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

impl DecalState {
    pub(super) fn new(frames_in_flight: usize) -> Self {
        Self {
            ring: TransientRing::new(frames_in_flight.max(1)),
            records_buf: None,
        }
    }

    // Point `records_buf` at `slot`'s copy of `decals`, written first when it
    // is new or out of date.
    pub(super) fn refresh(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        decals: &mut DecalSet,
        slot: usize,
        texture_count: u32,
    ) -> RenderResult<()> {
        let (buf, fresh) = self.ring.slot_fresh(device, slot, decals.byte_len())?;
        let behind = decals.take_upload(slot, texture_count).is_some();
        if fresh || behind {
            write_buffer_region(&buf, 0, bytes_of_slice(decals.records()))?;
        }
        self.records_buf = Some(buf);
        Ok(())
    }
}
