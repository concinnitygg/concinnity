//! Textures added to a running world. A texture's handle is its slot in the
//! renderer's texture pool, so one added live lands past the loaded ones, in a
//! slot the pool reserved for it at init. The caller sends its image to that
//! slot; the world's `TextureTable` then grows by its record, so a material
//! added after it resolves the handle.

use alloc::vec::Vec;
use core::fmt;

use crate::bake::texture::TextureImage;
use crate::ecs::{TextureHandle, World};
use crate::gfx::render_types::{FALLBACK_TEXTURE_COUNT, TextureSlot};
use crate::render::uniforms::BINDLESS_POOL_SIZE;
use crate::resource::{ResourceEntry, TextureRecord, TextureRole, TextureTable};

/// The texture pool slots a world that takes live edits reserves past its own
/// textures, one for each texture an edit adds. Fewer when the pool would
/// otherwise outgrow what a bindless pass binds.
pub const TEXTURE_SLOTS: usize = 64;

/// How many slots the renderer's texture pool holds, published by graphics
/// init for a world that takes live edits, so a texture added live knows
/// whether a slot is left for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TexturePoolSlots(pub usize);

/// Grow the texture pool's `images` by up to [`TEXTURE_SLOTS`] placeholders,
/// for a world that takes live edits. The pool stays within what a bindless
/// pass binds beside the fallbacks every backend appends.
pub fn reserve_texture_slots(images: &mut Vec<TextureImage>) {
    let cap = BINDLESS_POOL_SIZE - FALLBACK_TEXTURE_COUNT;
    let len = (images.len() + TEXTURE_SLOTS).min(cap).max(images.len());
    images.resize_with(len, || TextureImage::rgba8(1, 1, alloc::vec![0, 0, 0, 255]));
}

/// Why a texture cannot be added live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddError {
    /// The texture pool has no slot left for it.
    NoSlot,
    /// The scene does not sample it: it is drawn only as a flat image, or read
    /// only by the cook.
    NotSampled,
    /// Its record does not decode.
    Malformed,
}

impl fmt::Display for AddError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoSlot => "no texture slot is left for it",
            Self::NotSampled => "the scene does not sample it",
            Self::Malformed => "its record does not decode",
        })
    }
}

/// The pool slot the texture whose resource record carries `data_bytes` takes
/// when added to the running world: the one past every loaded texture's. Its
/// image goes there before [`admit`] adds its record, so a refused upload
/// leaves the world untouched.
///
/// # Errors
///
/// Returns why the texture cannot be added live.
pub fn slot_for(world: &World, data_bytes: &[u8]) -> Result<TextureSlot, AddError> {
    let index = world
        .resource::<TextureTable>()
        .map_or(0, TextureTable::len);
    if world
        .resource::<TexturePoolSlots>()
        .is_none_or(|slots| index >= slots.0)
    {
        return Err(AddError::NoSlot);
    }
    let record = TextureRecord::from_bytes(data_bytes).map_err(|_| AddError::Malformed)?;
    if record.role != TextureRole::Scene {
        return Err(AddError::NotSampled);
    }
    Ok(TextureSlot::from_usize(index))
}

/// Add the record of a texture whose image went to the slot [`slot_for`] gave
/// it, so the handle that slot names resolves. Returns that handle.
pub fn admit(world: &mut World, data_bytes: Vec<u8>) -> TextureHandle {
    if world.resource::<TextureTable>().is_none() {
        world.insert_resource(TextureTable::default());
    }
    let index = world.resource_mut::<TextureTable>().map_or(0, |table| {
        table.append(ResourceEntry {
            data_bytes,
            ..Default::default()
        })
    });
    TextureHandle::new(index)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn record(role: TextureRole) -> Vec<u8> {
        TextureRecord { role, mean: None }.to_bytes()
    }

    fn world(loaded: usize, slots: Option<usize>) -> World {
        let mut world = World::new();
        world.insert_resource(TextureTable(vec![ResourceEntry::default(); loaded]));
        if let Some(slots) = slots {
            world.insert_resource(TexturePoolSlots(slots));
        }
        world
    }

    fn table_len(world: &World) -> usize {
        world
            .resource::<TextureTable>()
            .map_or(0, TextureTable::len)
    }

    #[test]
    fn an_added_texture_takes_the_slot_past_the_loaded_ones() {
        let mut world = world(2, Some(4));
        let bytes = record(TextureRole::Scene);
        assert_eq!(slot_for(&world, &bytes), Ok(TextureSlot::from_usize(2)));
        assert_eq!(admit(&mut world, bytes), TextureHandle::new(2));
        assert_eq!(table_len(&world), 3);
        assert_eq!(
            slot_for(&world, &record(TextureRole::Scene)),
            Ok(TextureSlot::from_usize(3))
        );
    }

    #[test]
    fn a_texture_with_no_slot_or_sampler_is_refused() {
        let scene = record(TextureRole::Scene);
        assert_eq!(
            slot_for(&world(2, None), &scene),
            Err(AddError::NoSlot),
            "a world that reserved no slots"
        );
        assert_eq!(
            slot_for(&world(2, Some(2)), &scene),
            Err(AddError::NoSlot),
            "every slot holds a loaded texture"
        );
        assert_eq!(
            slot_for(&world(2, Some(4)), &record(TextureRole::Flat)),
            Err(AddError::NotSampled)
        );
        assert_eq!(
            slot_for(&world(2, Some(4)), &[0xFF; 3]),
            Err(AddError::Malformed)
        );
    }

    #[test]
    fn the_reserve_stays_within_the_bindless_pool() {
        let placeholder = || TextureImage::rgba8(1, 1, vec![0; 4]);
        let mut images = vec![placeholder(); 3];
        reserve_texture_slots(&mut images);
        assert_eq!(images.len(), 3 + TEXTURE_SLOTS);

        let cap = BINDLESS_POOL_SIZE - FALLBACK_TEXTURE_COUNT;
        let mut images = vec![placeholder(); cap - 10];
        reserve_texture_slots(&mut images);
        assert_eq!(images.len(), cap);

        let mut images = vec![placeholder(); cap + 5];
        reserve_texture_slots(&mut images);
        assert_eq!(images.len(), cap + 5, "a pool past the cap keeps its own");
    }
}
