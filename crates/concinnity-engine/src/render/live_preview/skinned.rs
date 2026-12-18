//! Skinned meshes added to a running world. The shared skinned buffers are
//! uploaded whole, so a mesh added live is appended to a copy of what they
//! hold and the set goes up again, with every running pose kept. The renderer's
//! cull buffers are sized at init, which reserves room for a few slots more.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use hashbrown::HashMap;

use super::{frame_moved, has_queue};
use crate::ecs::World;
use crate::gfx::mesh_payload::PayloadMorphs;
use crate::render::backend::error::{RenderError, RenderResult};
use crate::render::backend::{RenderBackend, SceneHost};
use crate::render::frame::queues::ActiveRenderQueues;
use crate::render::live_preview::draw;
use crate::render::world_load::skinned::{
    SkinnedAssembly, SkinnedGeometry, assemble_skinned, spawn_skinned_templates,
};
use crate::simulation::animation::skinned_mesh_map::{
    SkinnedMeshMorphNames, SkinnedMeshNameIndex, SkinnedMeshSkinIndex,
};

/// The skinned slots a world that takes live edits reserves past its own: one
/// for each mesh an edit adds, and one for each copy its `max_instances` asks.
pub const SKINNED_HEADROOM: usize = 16;

type Morphs = Option<Arc<PayloadMorphs>>;

/// The skinned slots the renderer has room for and the morph targets of the
/// ones in use, published by graphics init for a world that takes live edits.
#[derive(Debug)]
pub struct SkinnedRoom {
    slots: usize,
    // One per slot in use. An upload replaces every slot's morph targets, so
    // adding a mesh needs the running ones too.
    morphs: Vec<Morphs>,
}

impl SkinnedRoom {
    /// Room for [`SKINNED_HEADROOM`] slots past the ones `morphs` covers.
    pub fn reserving(morphs: Vec<Morphs>) -> Self {
        Self {
            slots: morphs.len() + SKINNED_HEADROOM,
            morphs,
        }
    }

    // How many slots are left.
    fn left(&self) -> usize {
        self.slots.saturating_sub(self.morphs.len())
    }
}

/// Why a skinned mesh cannot be added live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AddError {
    /// The world has no renderer that takes live edits.
    NoRenderer,
    /// The renderer has too few skinned slots left for it and its copies.
    NoRoom,
    /// The world moved to another simulated frame, so the mesh's authored
    /// position is not where the running world would put it.
    FrameMoved,
    /// The running world loaded another mesh at its handle.
    HandleTaken,
    /// It has no vertices or no indices.
    Empty,
    /// It has a capsule, and the physics makes character bodies only as the
    /// world starts.
    Capsule,
    /// Its material does not load.
    Material(String),
}

impl fmt::Display for AddError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoRenderer => "no renderer to draw it",
            Self::NoRoom => "the renderer has too few skinned slots left for it",
            Self::FrameMoved => "the running world's frame has moved since it started",
            Self::HandleTaken => "the running world holds its handle",
            Self::Empty => "it has no geometry",
            Self::Capsule => "the physics makes its capsule's body only as the world starts",
            Self::Material(e) => e,
        })
    }
}

/// A skinned mesh the running world has room for, ready to append.
pub struct Prepared {
    assembly: SkinnedAssembly,
    // One per slot, the running ones first.
    morphs: Vec<Morphs>,
}

impl Prepared {
    /// The mesh's slots, which [`append`](Self::append) moves past the running
    /// ones.
    pub fn assembly(&self) -> &SkinnedAssembly {
        &self.assembly
    }

    /// Append the mesh to the skinned set `backend` draws.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend draws no skinned meshes, its set is not
    /// the running world's, or the buffers cannot be read back or uploaded.
    pub fn append(&mut self, backend: &mut dyn RenderBackend) -> RenderResult<()> {
        let added = self.assembly.draw_objects.len();
        let running = self.morphs.len() - added;
        let scene = scene_of(backend)?;
        let mut objects = scene.skinned.draw_objects.clone();
        let palettes = scene.skinned.joint_matrices.clone();
        let weights = scene.skinned.morph_weights.clone();
        if objects.len() != running {
            return Err(RenderError::Other(
                "add a skinned mesh: the renderer draws another skinned set".into(),
            ));
        }
        let (mut vertices, mut indices) = if objects.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            backend.read_skinned_geometry()?
        };
        self.assembly.rebase(running, vertices.len(), indices.len());
        vertices.extend_from_slice(&self.assembly.vertices);
        indices.extend_from_slice(&self.assembly.indices);
        objects.extend_from_slice(&self.assembly.draw_objects);
        // A reload that resized a mesh left its morph targets behind.
        let morphs: Vec<Morphs> = self
            .morphs
            .iter()
            .zip(&objects)
            .map(|(m, obj)| m.clone().filter(|m| m.vertex_count() == obj.vertex_count))
            .collect();
        backend.upload_skinned(&vertices, &indices, objects)?;
        if morphs.iter().any(Option::is_some) {
            backend.upload_skinned_morphs(&morphs)?;
        }
        if let Some(scene) = backend.scene_mut() {
            scene.skinned.restore_poses(&palettes, &weights);
            scene.probes.rebake();
        }
        Ok(())
    }

    /// Add the appended mesh to `world`: its name, skin and morph names, its
    /// posed entity, and its copies in the spawn pool.
    pub fn admit(self, world: &mut World, geometry: &SkinnedGeometry) {
        let Self { assembly, morphs } = self;
        if let Some(room) = world.resource_mut::<SkinnedRoom>() {
            room.morphs = morphs;
        }
        if let Some(names) = world.resource_mut::<SkinnedMeshNameIndex>() {
            names.0.insert(geometry.name_id, geometry.handle);
        }
        if let Some(skins) = world.resource_mut::<SkinnedMeshSkinIndex>() {
            skins.0.push(geometry.mesh.skin_index);
        }
        if let Some(names) = world.resource_mut::<SkinnedMeshMorphNames>() {
            names.0.push(geometry.morphs.names.clone());
        }
        let mut ctx = world.context();
        ActiveRenderQueues::with(ctx.resources, |queues| {
            for &(template, copy) in &assembly.pool_reservations {
                queues.slots.reserve_skinned(template, copy);
            }
        });
        // Like a prop added live, it is not listed for viewport picking.
        spawn_skinned_templates(&mut ctx, assembly.templates, &mut Vec::new());
    }
}

fn scene_of(backend: &dyn RenderBackend) -> RenderResult<&crate::render::scene_state::SceneState> {
    SceneHost::scene(backend).ok_or(RenderError::Unsupported {
        op: "add a skinned mesh",
    })
}

/// Lay out `geometry` for the running world, which is left untouched.
///
/// # Errors
///
/// Returns why the mesh cannot be added live.
pub fn prepare(world: &World, geometry: &SkinnedGeometry) -> Result<Prepared, AddError> {
    let (Some(room), Some(skins), true) = (
        world.resource::<SkinnedRoom>(),
        world.resource::<SkinnedMeshSkinIndex>(),
        has_queue(world),
    ) else {
        return Err(AddError::NoRenderer);
    };
    if frame_moved(world) {
        return Err(AddError::FrameMoved);
    }
    if skins.0.len() != geometry.handle.index() {
        return Err(AddError::HandleTaken);
    }
    if geometry.vertices.is_empty() || geometry.indices.is_empty() {
        return Err(AddError::Empty);
    }
    if geometry.mesh.capsule.is_some() {
        return Err(AddError::Capsule);
    }
    if geometry.mesh.max_instances as usize >= room.left() {
        return Err(AddError::NoRoom);
    }
    let materials: HashMap<_, _> = geometry
        .mesh
        .material
        .and_then(|handle| Some((handle, draw::material_of(world, Some(handle))?.entry())))
        .into_iter()
        .collect();
    let assembly = assemble_skinned(core::slice::from_ref(geometry), &materials)
        .map_err(AddError::Material)?;
    let mut morphs = room.morphs.clone();
    morphs.extend_from_slice(&assembly.morphs);
    Ok(Prepared { assembly, morphs })
}

#[cfg(test)]
mod tests;
