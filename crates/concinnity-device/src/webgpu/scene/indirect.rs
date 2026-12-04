//! A pass's indirect draws from the cull's lists. WebGPU draws no list by a
//! count, so a stream takes one indexed indirect draw per slot of its capacity,
//! the slots the cull kept nothing for drawing no instances. The same calls go
//! to a render pass or into a render bundle replayed every frame, so the two
//! paths cannot draw differently.

use concinnity_engine::gfx::render_types::StreamSlots;
use wgpu::util::RenderEncoder;

use super::cull::COMMAND_BYTES;

/// Issue every slot of a stream at `slots` from `lists` on `encoder`, which has
/// the stream's pipeline and buffers set.
pub(in crate::webgpu) fn draw_slots<'a>(
    encoder: &mut impl RenderEncoder<'a>,
    lists: &'a wgpu::Buffer,
    slots: StreamSlots,
) {
    for offset in slot_offsets(slots) {
        encoder.draw_indexed_indirect(lists, offset);
    }
}

// The byte offset in the lists of each slot of a stream at `slots`.
fn slot_offsets(slots: StreamSlots) -> impl Iterator<Item = u64> {
    let first = u64::from(slots.region) + u64::from(slots.first);
    (first..first + u64::from(slots.capacity)).map(|slot| slot * COMMAND_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A stream's slots start at its region's place plus its own first slot.
    #[test]
    fn each_slot_is_one_command_past_the_last() {
        let slots = StreamSlots {
            region: 4,
            first: 2,
            capacity: 3,
        };
        let offsets: Vec<u64> = slot_offsets(slots).collect();
        assert_eq!(offsets, [6, 7, 8].map(|slot| slot * COMMAND_BYTES));
        let empty = StreamSlots {
            capacity: 0,
            ..slots
        };
        assert_eq!(slot_offsets(empty).count(), 0);
    }
}
