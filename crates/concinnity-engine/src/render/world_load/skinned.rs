//! A world's skinned meshes at load: each mesh's decoded geometry, the shared
//! skinned buffers and per-slot draw records built from it (each mesh followed
//! by its hidden pre-reserved instance copies), and the posed template entity
//! per mesh that animation drives and a runtime spawn clones.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;
use hashbrown::HashMap;

use crate::components::{
    CharacterCapsule, CharacterRig, GlobalTransform, SkeletonJoint, SkinnedMesh, Transform,
};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{MaterialHandle, PipelineContext, SkinnedMeshHandle};
use crate::geometry::payload_joints_to_defs;
use crate::gfx::mesh_payload::{self, PayloadMorphs, SkinnedVertex};
use crate::gfx::render_types::{MAX_JOINTS, SkinnedDrawObject, SkinnedIndex};
use crate::protocol::PickIndex;
use crate::render::draw_list::append_lod_slices;
use crate::render::frame::extract::PickCandidate;
use crate::render::material_entry::{MaterialEntry, resolve_material_slots};
use crate::resource::{ResourceEntry, SkinnedMeshTable};
use crate::simulation::animation::character_shape;
use crate::simulation::animation::skeleton::{Skeleton, blend_skin_matrices};
use crate::simulation::animation::skinned_mesh_map::{
    SkinnedMeshMorphNames, SkinnedMeshNameIndex, SkinnedMeshSkinIndex,
};
use crate::transform::mat4_transform_point;

/// One skinned mesh's decoded geometry, in the order the cook assigned handles
/// (the table index is the `SkinnedMeshHandle` keying the animation
/// correlation web).
pub struct SkinnedGeometry {
    /// The mesh's handle.
    pub handle: SkinnedMeshHandle,
    /// The mesh's interned name.
    pub name_id: AssetId,
    /// The baked mesh: placement, material, capsule and spawn reserve.
    pub mesh: SkinnedMesh,
    /// Its vertices.
    pub vertices: Vec<SkinnedVertex>,
    /// Its LOD0 indices.
    pub indices: Vec<u16>,
    /// Its bind-pose joints.
    pub joint_defs: Vec<SkeletonJoint>,
    /// Its morph targets.
    pub morphs: PayloadMorphs,
    /// Its LOD alternates: switch distance and indices.
    pub lod_alternates: Vec<(f32, Vec<u16>)>,
}

/// Decode every `SkinnedMesh` in the world's table, with the blob each payload
/// came from, and publish the name, skin and morph-name indices animation reads
/// at init. The first mesh that fails to decode fails the load.
///
/// # Errors
///
/// Returns an error naming the first mesh whose record or payload fails to
/// decode.
pub fn decode_skinned(
    ctx: &mut PipelineContext<'_>,
) -> Result<(Vec<SkinnedGeometry>, Vec<u32>), String> {
    let table = ctx
        .resource::<SkinnedMeshTable>()
        .cloned()
        .unwrap_or_default();
    let mut geometry = Vec::with_capacity(table.0.len());
    let mut blob_indices = Vec::with_capacity(table.0.len());
    let mut name_index: HashMap<AssetId, SkinnedMeshHandle> = HashMap::new();
    for (index, entry) in table.0.iter().enumerate() {
        let (decoded, blob_index) = decode_entry(ctx, index, entry)?;
        name_index.insert(decoded.name_id, decoded.handle);
        blob_indices.push(blob_index);
        geometry.push(decoded);
    }
    ctx.insert_resource(SkinnedMeshNameIndex(name_index));
    ctx.insert_resource(SkinnedMeshSkinIndex(
        geometry.iter().map(|g| g.mesh.skin_index).collect(),
    ));
    ctx.insert_resource(SkinnedMeshMorphNames(
        geometry.iter().map(|g| g.morphs.names.clone()).collect(),
    ));
    Ok((geometry, blob_indices))
}

/// Decode the skinned mesh at `handle` alone, publishing nothing.
///
/// # Errors
///
/// Returns an error if the world has no such mesh, or its record or payload
/// fails to decode.
pub fn decode_skinned_mesh(
    ctx: &mut PipelineContext<'_>,
    handle: SkinnedMeshHandle,
) -> Result<SkinnedGeometry, String> {
    let index = handle.index();
    let entry = ctx
        .resource::<SkinnedMeshTable>()
        .and_then(|table| table.0.get(index))
        .cloned()
        .ok_or_else(|| format!("no SkinnedMesh at handle {index}"))?;
    decode_entry(ctx, index, &entry).map(|(geometry, _)| geometry)
}

// The geometry of the table's `entry` at `index`, and the blob its payload
// came from.
fn decode_entry(
    ctx: &mut PipelineContext<'_>,
    index: usize,
    entry: &ResourceEntry,
) -> Result<(SkinnedGeometry, u32), String> {
    let (name_id, mesh): (u32, SkinnedMesh) = postcard::from_bytes(&entry.data_bytes)
        .map_err(|e| format!("SkinnedMesh handle {index} baked data failed to decode: {e}"))?;
    let locator = entry
        .payload
        .clone()
        .ok_or_else(|| format!("SkinnedMesh handle {index} has no compiled payload"))?;
    let bytes = ctx
        .read_payload(&locator)
        .map_err(|e| format!("failed to read SkinnedMesh handle {index} payload: {e}"))?;
    let payload = mesh_payload::deserialize_skinned_with_lods(bytes)
        .map_err(|e| format!("malformed SkinnedMesh payload: {e}"))?;
    let geometry = SkinnedGeometry {
        handle: SkinnedMeshHandle::new(u32::saturating_from(index)),
        name_id: AssetId(name_id),
        mesh,
        vertices: payload.vertices,
        indices: payload.indices,
        joint_defs: payload_joints_to_defs(payload.joints),
        morphs: payload.morphs,
        lod_alternates: payload.lods,
    };
    Ok((geometry, locator.blob_index))
}

/// One skinned mesh's template: what its posed entity and rig are built from.
/// `template_index` is recorded rather than inferred from position because the
/// pre-reserved instance copies interleave the draw records (template, copies,
/// template, ...).
pub struct SkinnedTemplate {
    /// The mesh's handle.
    pub handle: SkinnedMeshHandle,
    /// The mesh's interned name.
    pub name_id: AssetId,
    /// The skinned slot of its visible draw record.
    pub template_index: SkinnedIndex,
    /// Its bind-pose skeleton.
    pub skeleton: Skeleton,
    /// Its morph target names.
    pub morph_names: Vec<String>,
    /// Its model matrix.
    pub model: [[f32; 4]; 4],
    /// Its character capsule, when it bakes one.
    pub capsule: Option<CharacterCapsule>,
    /// Its authored placement.
    pub transform: Transform,
    /// Its bind-pose bounds, minimum and maximum corner.
    pub local_bounds: ([f32; 3], [f32; 3]),
}

/// The shared skinned buffers, the per-slot draw records and morph targets,
/// the templates, and the `(template, copy)` pairs seeding the skinned
/// instance pool.
pub struct SkinnedAssembly {
    /// The shared skinned vertex buffer.
    pub vertices: Vec<SkinnedVertex>,
    /// Absolute indices into `vertices`, so u32 rather than the per-mesh u16
    /// the payload carries.
    pub indices: Vec<u32>,
    /// One draw record per skinned slot.
    pub draw_objects: Vec<SkinnedDrawObject>,
    /// Per-slot morph targets; copies share their template's.
    pub morphs: Vec<Option<Arc<PayloadMorphs>>>,
    /// One template per mesh.
    pub templates: Vec<SkinnedTemplate>,
    /// Each hidden copy beside the template it copies.
    pub pool_reservations: Vec<(SkinnedIndex, SkinnedIndex)>,
    // The slot its first draw object holds.
    first_slot: usize,
}

// Object-space bounds of `vertices` as `skeleton` draws them at rest; zero for
// an empty mesh.
fn bind_pose_bounds(vertices: &[SkinnedVertex], skeleton: &Skeleton) -> ([f32; 3], [f32; 3]) {
    if vertices.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    // Only a joint with its own inverse bind matrix moves a vertex at rest.
    let authored = skeleton.joints().iter().any(|j| j.inverse_bind.is_some());
    let skin = if authored {
        skeleton.bind_skinning_matrices()
    } else {
        Vec::new()
    };
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in vertices {
        let pos = blend_skin_matrices(&skin, v.joints.map(usize::from), v.weights)
            .map_or(v.pos, |m| mat4_transform_point(&m, v.pos));
        for a in 0..3 {
            lo[a] = lo[a].min(pos[a]);
            hi[a] = hi[a].max(pos[a]);
        }
    }
    (lo, hi)
}

impl SkinnedAssembly {
    /// Move the assembly past `slots` slots, `vertices` vertices and `indices`
    /// indices already in the shared buffers, so it can be appended to them.
    pub fn rebase(&mut self, slots: usize, vertices: usize, indices: usize) {
        let vertex_base = u32::saturating_from(vertices);
        let moved = |slot: SkinnedIndex| SkinnedIndex::from_usize(slot.index() + slots);
        for index in &mut self.indices {
            *index = index.saturating_add(vertex_base);
        }
        for obj in &mut self.draw_objects {
            obj.vertex_base = obj.vertex_base.saturating_add(vertex_base);
            obj.index_offset += indices;
            for lod in &mut obj.lod_alternates {
                lod.index_offset += indices;
            }
        }
        for template in &mut self.templates {
            template.template_index = moved(template.template_index);
        }
        for (template, copy) in &mut self.pool_reservations {
            *template = moved(*template);
            *copy = moved(*copy);
        }
        self.first_slot += slots;
    }

    /// The draw record the assembly made for `slot`.
    pub fn draw_object(&self, slot: SkinnedIndex) -> Option<&SkinnedDrawObject> {
        self.draw_objects
            .get(slot.index().checked_sub(self.first_slot)?)
    }

    // Append one slot's region of `g`'s geometry, visible or a hidden copy.
    fn push_slot(
        &mut self,
        g: &SkinnedGeometry,
        entry: &MaterialEntry,
        joint_count: usize,
        bounds: ([f32; 3], [f32; 3]),
        morphs: Option<&Arc<PayloadMorphs>>,
        visible: bool,
    ) -> SkinnedIndex {
        let base = u32::saturating_from(self.vertices.len());
        let index_offset = self.indices.len();
        self.vertices.extend_from_slice(&g.vertices);
        self.indices
            .extend(g.indices.iter().map(|i| u32::from(*i) + base));
        // LOD alternates share this slot's vertex region, rebased onto the
        // same `base` as LOD0.
        let lod_alternates = append_lod_slices(&mut self.indices, &g.lod_alternates, base);
        let slot = SkinnedIndex::from_usize(self.draw_objects.len());
        self.morphs.push(morphs.cloned());
        self.draw_objects.push(SkinnedDrawObject {
            vertex_base: base,
            vertex_count: g.vertices.len(),
            index_offset,
            index_count: g.indices.len(),
            model: g.mesh.model_matrix(),
            texture_slot: entry.albedo_slot,
            normal_map_slot: entry.normal_map_slot,
            material: entry.uniforms,
            visible,
            joint_count,
            local_bb_min: bounds.0,
            local_bb_max: bounds.1,
            lod_alternates,
        });
        slot
    }
}

/// Build the shared skinned buffers and draw records from `geometry`, each
/// mesh followed by `max_instances` hidden bind-pose copies for runtime
/// spawns. Each copy owns its own vertex region: the GPU skin fold writes the
/// deformed buffer by global vertex index, so two live instances sharing one
/// would clobber each other's pose. A mesh naming an unknown material fails
/// the load.
///
/// # Errors
///
/// Returns an error naming a mesh that references an unknown material.
pub fn assemble_skinned(
    geometry: &[SkinnedGeometry],
    material_map: &HashMap<MaterialHandle, MaterialEntry>,
) -> Result<SkinnedAssembly, String> {
    let mut out = SkinnedAssembly {
        vertices: Vec::new(),
        indices: Vec::new(),
        draw_objects: Vec::new(),
        morphs: Vec::new(),
        templates: Vec::with_capacity(geometry.len()),
        pool_reservations: Vec::new(),
        first_slot: 0,
    };
    for g in geometry {
        let entry = resolve_material_slots(g.mesh.material, material_map).map_err(|mat| {
            format!(
                "SkinnedMesh '{}' references unknown material {}",
                g.name_id,
                mat.index()
            )
        })?;
        let skeleton = Skeleton::from_joint_defs(&g.joint_defs);
        let joint_count = skeleton.len().min(MAX_JOINTS);
        let bounds = bind_pose_bounds(&g.vertices, &skeleton);
        let morphs = (!g.morphs.is_empty()).then(|| Arc::new(g.morphs.clone()));
        let template = out.push_slot(g, &entry, joint_count, bounds, morphs.as_ref(), true);
        for _ in 0..g.mesh.max_instances {
            let copy = out.push_slot(g, &entry, joint_count, bounds, morphs.as_ref(), false);
            out.pool_reservations.push((template, copy));
        }
        out.templates.push(SkinnedTemplate {
            handle: g.handle,
            name_id: g.name_id,
            template_index: template,
            skeleton,
            morph_names: g.morphs.names.clone(),
            model: g.mesh.model_matrix(),
            capsule: g.mesh.capsule.clone(),
            transform: Transform {
                position: g.mesh.position,
                rotation_deg: g.mesh.rotation_deg,
                scale: g.mesh.scale,
            },
            local_bounds: bounds,
        });
    }
    Ok(out)
}

/// Spawn one posed template entity per skinned mesh, identified by its mesh's
/// id so a runtime `SpawnRequest` can clone it. One that declares a capsule
/// carries a character rig, which places it as it moves; any other is placed by
/// a Transform. With a `PickIndex` published, every template has a Transform and
/// joins `picks`.
pub fn spawn_skinned_templates(
    ctx: &mut PipelineContext<'_>,
    templates: Vec<SkinnedTemplate>,
    picks: &mut Vec<PickCandidate>,
) {
    let shapes = character_shape::collect(ctx);
    let want_pick = ctx.resource::<PickIndex>().is_some();
    for SkinnedTemplate {
        handle,
        name_id,
        template_index,
        skeleton,
        morph_names,
        model,
        capsule,
        transform,
        local_bounds,
    } in templates
    {
        let layers = shapes
            .get(&handle)
            .map(|shape| character_shape::resolve(shape, &skeleton, &morph_names));
        let capsule = capsule.map(|c| match &layers {
            Some(l) => character_shape::proportioned_capsule(&c, &skeleton, &l.proportions),
            None => (c.half_height, c.radius),
        });
        let entity = ctx.components.spawn();
        ctx.insert(
            entity,
            character_shape::seed_pose(handle, template_index, skeleton, layers),
        );
        if want_pick || capsule.is_none() {
            ctx.insert(entity, transform);
        }
        if want_pick {
            ctx.insert(entity, GlobalTransform(model));
            picks.push(PickCandidate {
                asset_id: name_id,
                entity,
                local_min: local_bounds.0,
                local_max: local_bounds.1,
            });
        }
        ctx.identify(entity, name_id);
        // The physics creates the kinematic capsule from the rig, and the
        // render transform follows it.
        if let Some((half_height, radius)) = capsule {
            ctx.insert(
                entity,
                CharacterRig::new(
                    handle,
                    template_index,
                    model,
                    half_height.max(0.05),
                    radius.max(0.05),
                )
                .with_base_yaw(transform.rotation_deg[1].to_radians()),
            );
        }
    }
}

#[cfg(test)]
mod tests;
