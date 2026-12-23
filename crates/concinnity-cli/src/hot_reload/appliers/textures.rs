//! A `Texture`. An added one is decoded from the save and sent to the texture
//! pool slot its handle names, which the pool reserved at startup, so a
//! material added beside it samples it. Its name then resolves to that slot for
//! the render verbs, and a file-backed one reloads when its file changes.

use concinnity_engine::bake::texture;
use concinnity_engine::render::live_preview::texture as live;
use concinnity_engine::render::world_load::source_maps::TextureNameSlots;
use concinnity_engine::resource::{TextureSources, TextureTable};

use super::Addition;

pub(super) fn add(add: &mut Addition<'_>) -> Result<(), String> {
    // The saved world's catalog lists each texture at its handle, by the id the
    // save compiled it to.
    let (handle, source) = add
        .built
        .resource::<TextureSources>()
        .and_then(|sources| {
            sources
                .0
                .iter()
                .enumerate()
                .find(|(_, s)| s.name_id == add.built_id.0)
        })
        .map(|(handle, source)| (handle, source.clone()))
        .ok_or("the saved world did not load it")?;
    let running = add
        .world
        .resource::<TextureTable>()
        .map_or(0, TextureTable::len);
    if running != handle {
        return Err("the running world holds its handle".to_string());
    }
    let record = add
        .built
        .resource::<TextureTable>()
        .and_then(|table| table.0.get(handle))
        .ok_or("the saved world did not load it")?;
    let locator = record.payload.clone().ok_or("its image was not compiled")?;
    let data_bytes = record.data_bytes.clone();
    // Asked before the image is decoded and sent, so a refusal leaves the pool
    // as it was.
    let slot = live::slot_for(add.world, &data_bytes).map_err(|e| e.to_string())?;
    let image = {
        let mut built = add.built.context();
        let bytes = built
            .read_payload(&locator)
            .map_err(|e| format!("its image does not read: {e}"))?;
        texture::deserialize(bytes).map_err(|e| format!("its image does not decode: {e}"))?
    };
    crate::api::handoff::render_handoff(add.world)
        .backend
        .ok_or("no renderer to take its image")?
        .update_texture_slot(slot, &image)
        .map_err(|e| format!("the renderer refused its image: {e}"))?;
    live::admit(add.world, data_bytes);

    if let Some(names) = add.world.resource_mut::<TextureNameSlots>() {
        names.0.insert(add.live_id, slot.index());
    }
    if !source.source.is_empty()
        && let Some(sources) = add.sources.as_mut()
    {
        sources.track_texture(
            &source.source,
            source.image_index,
            source.srgb,
            slot.index(),
        );
    }
    Ok(())
}
