// Synthesized morph targets: pure generators over a source mesh's bind-pose
// geometry, skin weights, and bone frames, one per file. Each returns a
// position delta per vertex; `finish` turns that into dense `MorphDelta`s
// with normals recomputed from the displaced mesh, so at runtime a
// synthesized target is indistinguishable from a sculpted one.

pub(crate) mod blend_mask;
pub(crate) mod bulge;
pub(crate) mod girth;
pub(crate) mod landmark;
pub(crate) mod mirror;
pub(crate) mod surface_offset;
pub(crate) mod taper;

use std::collections::HashMap;

use concinnity_core::math::{SaturatingFrom, vec3};
use concinnity_engine::bake::mesh::vertex_normals;
use concinnity_engine::components::{MorphDelta, SkinnedVertexData};

use super::frame::BoneFrame;
use crate::authoring::registry::build_only::{KeyPolarity, SynthParams};

// What every generator reads.
pub(crate) struct SynthInput<'a> {
    pub vertices: &'a [SkinnedVertexData],
    pub indices: &'a [u16],
    // Bind-pose normals derived from the triangles, one per vertex.
    pub normals: &'a [[f32; 3]],
    // The mesh's `seam_twins`.
    pub twins: &'a [u16],
    pub frames: &'a [BoneFrame],
    // Per-joint membership in the target's region.
    pub members: &'a [bool],
    // The region's first listed joint: the bone `surface_offset` windows on.
    pub primary: usize,
    // The target's landmark in model space; the origin when it names none.
    pub landmark: [f32; 3],
    pub params: &'a SynthParams,
}

impl SynthInput<'_> {
    // Each influence (joint, normalized weight) of `v` that is in the region.
    pub(crate) fn region_influences(&self, v: &SkinnedVertexData) -> Vec<(usize, f32)> {
        let sum: f32 = v.weights.iter().sum();
        if sum <= 1e-6 {
            return Vec::new();
        }
        (0..4)
            .map(|k| (v.joints[k] as usize, v.weights[k] / sum))
            .filter(|(j, w)| *w > 0.0 && self.members.get(*j).copied().unwrap_or(false))
            .collect()
    }
}

// For each vertex, the first vertex it is a twin of (itself when it has none).
// A texture seam splits one surface point into twins: copies at one position
// with one authored normal and one binding. A hard edge also doubles a
// position, but its copies carry different normals, so they stay apart.
pub(crate) fn seam_twins(vertices: &[SkinnedVertexData]) -> Vec<u16> {
    let mut first = HashMap::with_capacity(vertices.len());
    vertices
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let own = u16::saturating_from(i);
            let Some(normal) = v.normal else {
                return own;
            };
            let key = (
                v.pos.map(f32::to_bits),
                normal.map(f32::to_bits),
                v.joints,
                v.weights.map(f32::to_bits),
            );
            *first.entry(key).or_insert(own)
        })
        .collect()
}

// Smooth vertex normals derived from the triangles alone. Seam twins share
// one normal, taken from the faces on both sides of the seam; otherwise each
// would follow its own side and the seam would crease wherever a target
// moves it. The base and the displaced mesh are both derived this way, so a
// zero displacement gives a zero normal delta.
pub(crate) fn derived_normals(
    positions: impl Iterator<Item = [f32; 3]>,
    indices: &[u16],
    twins: &[u16],
) -> Result<Vec<[f32; 3]>, String> {
    let unshaded: Vec<_> = positions.map(|p| (p, None)).collect();
    let twin = |i: u16| twins.get(usize::from(i)).copied().unwrap_or(i);
    let welded: Vec<u16> = indices.iter().map(|&i| twin(i)).collect();
    let normals = vertex_normals(&unshaded, &welded)?;
    Ok((0..normals.len())
        .map(|i| normals[usize::from(twin(u16::saturating_from(i)))])
        .collect())
}

// Dense deltas for a displacement: the positions as given, the normals as
// the difference between the displaced mesh's normals and `base_normals`.
pub(crate) fn finish(
    input: &SynthInput<'_>,
    displacement: &[[f32; 3]],
) -> Result<Vec<MorphDelta>, String> {
    let moved = input
        .vertices
        .iter()
        .zip(displacement)
        .map(|(v, d)| vec3::add(v.pos, *d));
    let normals = derived_normals(moved, input.indices, input.twins)?;
    Ok(displacement
        .iter()
        .zip(normals.iter().zip(input.normals))
        .map(|(d, (n, b))| MorphDelta {
            position: *d,
            normal: vec3::sub(*n, *b),
        })
        .collect())
}

// The targets a displacement yields under a polarity: the displacement
// itself as `name` (or `name+`), and its negation as `name-`.
pub(crate) fn polarized(
    name: &str,
    polarity: KeyPolarity,
    input: &SynthInput<'_>,
    displacement: &[[f32; 3]],
) -> Result<Vec<(String, Vec<MorphDelta>)>, String> {
    let plus = finish(input, displacement)?;
    Ok(match polarity {
        KeyPolarity::Unipolar => vec![(name.to_string(), plus)],
        KeyPolarity::Bipolar => {
            let negated: Vec<[f32; 3]> =
                displacement.iter().map(|d| vec3::scale(*d, -1.0)).collect();
            let minus = finish(input, &negated)?;
            vec![(format!("{name}+"), plus), (format!("{name}-"), minus)]
        }
    })
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::compile::character::frame::bone_frames;
    use concinnity_core::math::SaturatingFrom;
    use concinnity_engine::components::SkeletonJoint;

    pub(crate) fn joint(name: &str, parent: i32, translation: [f32; 3]) -> SkeletonJoint {
        SkeletonJoint {
            name: name.to_string(),
            parent,
            translation,
            ..Default::default()
        }
    }

    pub(crate) fn vertex(pos: [f32; 3], joint: u32) -> SkinnedVertexData {
        SkinnedVertexData {
            pos,
            color: [1.0; 3],
            uv: [0.0; 2],
            normal: None,
            joints: [joint, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

    // A closed cylinder of `radius` along +Y from 0 to `height`, `rings + 1`
    // rings of `segs` vertices plus two pole vertices, bound to joint 0.
    pub(crate) fn cylinder(
        segs: usize,
        rings: usize,
        radius: f32,
        height: f32,
    ) -> (Vec<SkinnedVertexData>, Vec<u16>, Vec<SkeletonJoint>) {
        let mut verts = Vec::new();
        for r in 0..=rings {
            let y = height * r as f32 / rings as f32;
            for s in 0..segs {
                let a = std::f32::consts::TAU * s as f32 / segs as f32;
                verts.push(vertex([radius * a.cos(), y, radius * a.sin()], 0));
            }
        }
        let bottom = u16::saturating_from(verts.len());
        verts.push(vertex([0.0, 0.0, 0.0], 0));
        let top = u16::saturating_from(verts.len());
        verts.push(vertex([0.0, height, 0.0], 0));
        let mut idx = Vec::new();
        for r in 0..rings {
            for s in 0..segs {
                let a = u16::saturating_from(r * segs + s);
                let b = u16::saturating_from(r * segs + (s + 1) % segs);
                let c = u16::saturating_from((r + 1) * segs + (s + 1) % segs);
                let d = u16::saturating_from((r + 1) * segs + s);
                idx.extend_from_slice(&[a, c, b, a, d, c]);
            }
        }
        for s in 0..segs {
            let a = u16::saturating_from(s);
            let b = u16::saturating_from((s + 1) % segs);
            idx.extend_from_slice(&[bottom, a, b]);
            let a = u16::saturating_from(rings * segs + s);
            let b = u16::saturating_from(rings * segs + (s + 1) % segs);
            idx.extend_from_slice(&[top, b, a]);
        }
        let skeleton = vec![joint("bone", -1, [0.0, 0.0, 0.0])];
        (verts, idx, skeleton)
    }

    // A unit UV sphere centered at the origin bound to joint 0.
    pub(crate) fn sphere(segs: usize, rings: usize) -> (Vec<SkinnedVertexData>, Vec<u16>) {
        let mut verts = Vec::new();
        for r in 0..=rings {
            let phi = std::f32::consts::PI * r as f32 / rings as f32;
            for s in 0..segs {
                let th = std::f32::consts::TAU * s as f32 / segs as f32;
                verts.push(vertex(
                    [phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin()],
                    0,
                ));
            }
        }
        let mut idx = Vec::new();
        for r in 0..rings {
            for s in 0..segs {
                let a = u16::saturating_from(r * segs + s);
                let b = u16::saturating_from(r * segs + (s + 1) % segs);
                let c = u16::saturating_from((r + 1) * segs + (s + 1) % segs);
                let d = u16::saturating_from((r + 1) * segs + s);
                idx.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        (verts, idx)
    }

    // Owned frame + normal data so a test can build a `SynthInput`.
    pub(crate) struct Fixture {
        pub vertices: Vec<SkinnedVertexData>,
        pub indices: Vec<u16>,
        pub normals: Vec<[f32; 3]>,
        pub twins: Vec<u16>,
        pub frames: Vec<BoneFrame>,
        pub members: Vec<bool>,
        pub landmark: [f32; 3],
        pub params: SynthParams,
    }

    impl Fixture {
        pub(crate) fn new(
            vertices: Vec<SkinnedVertexData>,
            indices: Vec<u16>,
            skeleton: &[SkeletonJoint],
        ) -> Self {
            let twins = seam_twins(&vertices);
            let normals =
                derived_normals(vertices.iter().map(|v| v.pos), &indices, &twins).unwrap();
            let frames = bone_frames(skeleton, &vertices);
            Self {
                vertices,
                indices,
                normals,
                twins,
                frames,
                members: vec![true; skeleton.len()],
                landmark: [0.0; 3],
                params: SynthParams::default(),
            }
        }

        pub(crate) fn input(&self) -> SynthInput<'_> {
            SynthInput {
                vertices: &self.vertices,
                indices: &self.indices,
                normals: &self.normals,
                twins: &self.twins,
                frames: &self.frames,
                members: &self.members,
                primary: self.members.iter().position(|m| *m).unwrap_or(0),
                landmark: self.landmark,
                params: &self.params,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    #[test]
    fn seam_twins_share_one_normal_and_a_hard_edge_keeps_two() {
        // Two triangles folded along the edge 0-1, with that edge's vertices
        // doubled.
        let fold = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let indices = [0, 1, 2, 3, 5, 4];
        let derive = |verts: &[SkinnedVertexData]| {
            derived_normals(verts.iter().map(|v| v.pos), &indices, &seam_twins(verts)).unwrap()
        };
        // A texture seam: both copies carry the one smooth normal.
        let mut verts: Vec<_> = fold.into_iter().map(|p| vertex(p, 0)).collect();
        for edge in [0, 1, 3, 4] {
            verts[edge].normal = Some([0.7, 0.0, 0.7]);
        }
        assert_eq!(seam_twins(&verts), [0, 1, 2, 0, 1, 5]);
        let normals = derive(&verts);
        assert_eq!(normals[0], normals[3]);
        assert!(normals[0][0].abs() > 0.5 && normals[0][2].abs() > 0.5);
        // A hard edge: each copy carries its own face's normal and keeps it.
        for (edge, normal) in [(0, [0.0, 0.0, 1.0]), (3, [1.0, 0.0, 0.0])] {
            verts[edge].normal = Some(normal);
        }
        assert_eq!(seam_twins(&verts)[3], 3);
        let normals = derive(&verts);
        assert_ne!(normals[0], normals[3]);
    }

    #[test]
    fn a_zero_displacement_leaves_normals_alone() {
        let (verts, idx, sk) = cylinder(8, 2, 1.0, 2.0);
        let fx = Fixture::new(verts, idx, &sk);
        let zero = vec![[0.0; 3]; fx.vertices.len()];
        let out = finish(&fx.input(), &zero).unwrap();
        assert!(
            out.iter()
                .all(|d| d.position == [0.0; 3] && d.normal == [0.0; 3])
        );
        // Normals point out: radially on the middle ring, down at the base.
        let side = fx.normals[8 + 1];
        assert!((side[1]).abs() < 1e-3 && side[0] > 0.0, "{side:?}");
        let bottom = fx.normals[fx.vertices.len() - 2];
        assert!(bottom[1] < -0.99, "{bottom:?}");
    }

    #[test]
    fn bipolar_targets_negate_the_displacement_and_recompute_normals() {
        let (verts, idx, sk) = cylinder(8, 2, 1.0, 2.0);
        let fx = Fixture::new(verts, idx, &sk);
        // Flatten the top pole downward.
        let mut disp = vec![[0.0; 3]; fx.vertices.len()];
        let top = fx.vertices.len() - 1;
        disp[top] = [0.0, -0.5, 0.0];
        let out = polarized("cap", KeyPolarity::Bipolar, &fx.input(), &disp).unwrap();
        assert_eq!(out[0].0, "cap+");
        assert_eq!(out[1].0, "cap-");
        assert_eq!(out[0].1[top].position, [0.0, -0.5, 0.0]);
        assert_eq!(out[1].1[top].position, [0.0, 0.5, 0.0]);
        // Pushing the pole in tilts the top ring's normals inward; pulling
        // it out tilts them outward: the two normal deltas have opposite
        // radial sign rather than being mirror copies.
        let ring = 2 * 8;
        let n_plus = out[0].1[ring].normal;
        let n_minus = out[1].1[ring].normal;
        assert!(n_plus[0] < 0.0, "{n_plus:?}");
        assert!(n_minus[0] > 0.0, "{n_minus:?}");
        let uni = polarized("cap", KeyPolarity::Unipolar, &fx.input(), &disp).unwrap();
        assert_eq!(uni.len(), 1);
        assert_eq!(uni[0].0, "cap");
    }
}
