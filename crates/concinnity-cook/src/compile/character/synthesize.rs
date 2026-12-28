// Runs a schema's synthesized-target list over one imported source, appending
// the generated targets to its morph set. Targets run in schema order, so a
// `mirror` or `blend_mask` may name a target synthesized just before it.

use concinnity_engine::components::{MorphDelta, SkeletonJoint, SkinnedVertexData};

use concinnity_core::math::vec3;

use super::frame::{BoneFrame, bone_frames, region_joints};
use super::synth::{self, SynthInput};
use crate::authoring::registry::build_only::{CharacterSchema, KeyPolarity, SynthesizedTarget};

// A source's morph set: names and dense target-major deltas.
pub(crate) struct MorphSet {
    pub names: Vec<String>,
    pub deltas: Vec<MorphDelta>,
}

impl MorphSet {
    pub(crate) fn target(&self, name: &str, vertex_count: usize) -> Option<&[MorphDelta]> {
        let t = self.names.iter().position(|n| n == name)?;
        Some(&self.deltas[t * vertex_count..(t + 1) * vertex_count])
    }

    fn push(&mut self, name: String, deltas: Vec<MorphDelta>) {
        self.names.push(name);
        self.deltas.extend(deltas);
    }
}

// The source targets a generator with `source` reads under a polarity: the
// bare name, or the `+` / `-` pair.
fn source_names(source: &str, polarity: KeyPolarity) -> Vec<String> {
    match polarity {
        KeyPolarity::Unipolar => vec![source.to_string()],
        KeyPolarity::Bipolar => vec![format!("{source}+"), format!("{source}-")],
    }
}

fn output_names(name: &str, polarity: KeyPolarity) -> Vec<String> {
    source_names(name, polarity)
}

// Where a `landmark` target's landmark sits in the bind pose.
fn landmark_position(
    schema: &CharacterSchema,
    skeleton: &[SkeletonJoint],
    frames: &[BoneFrame],
    target: &SynthesizedTarget,
) -> Result<[f32; 3], String> {
    let name = &target.params.landmark;
    let landmark = schema
        .landmark(name)
        .ok_or_else(|| format!("synthesized '{}': unknown landmark '{name}'", target.name))?;
    let joint = skeleton
        .iter()
        .position(|j| j.name == landmark.joint)
        .ok_or_else(|| {
            format!(
                "synthesized '{}': landmark '{name}' is placed from joint '{}', which the skeleton lacks",
                target.name, landmark.joint
            )
        })?;
    Ok(vec3::add(frames[joint].origin, landmark.offset))
}

pub(crate) fn synthesize(
    schema: &CharacterSchema,
    skeleton: &[SkeletonJoint],
    vertices: &[SkinnedVertexData],
    indices: &[u16],
    morphs: &mut MorphSet,
) -> Result<(), String> {
    if schema.synthesized.is_empty() {
        return Ok(());
    }
    let twins = synth::seam_twins(vertices);
    let normals = synth::derived_normals(vertices.iter().map(|v| v.pos), indices, &twins)?;
    let frames = bone_frames(skeleton, vertices);
    for target in &schema.synthesized {
        let region = schema.region(&target.region).ok_or_else(|| {
            format!(
                "synthesized '{}': unknown region '{}'",
                target.name, target.region
            )
        })?;
        let members = region_joints(skeleton, &region.joints);
        let primary = region
            .joints
            .iter()
            .find_map(|n| skeleton.iter().position(|j| j.name == *n))
            .ok_or_else(|| {
                format!(
                    "synthesized '{}': region '{}' has no joint in the skeleton",
                    target.name, target.region
                )
            })?;
        let landmark = if target.generator == "landmark" {
            landmark_position(schema, skeleton, &frames, target)?
        } else {
            [0.0; 3]
        };
        let input = SynthInput {
            vertices,
            indices,
            normals: &normals,
            twins: &twins,
            frames: &frames,
            members: &members,
            primary,
            landmark,
            params: &target.params,
        };
        let outputs = match target.generator.as_str() {
            "girth" => synth::polarized(
                &target.name,
                target.polarity,
                &input,
                &synth::girth::displace(&input),
            )?,
            "taper" => synth::polarized(
                &target.name,
                target.polarity,
                &input,
                &synth::taper::displace(&input),
            )?,
            "bulge" => synth::polarized(
                &target.name,
                target.polarity,
                &input,
                &synth::bulge::displace(&input),
            )?,
            "surface_offset" => synth::polarized(
                &target.name,
                target.polarity,
                &input,
                &synth::surface_offset::displace(&input),
            )?,
            "landmark" => synth::landmark::targets(&target.name, target.polarity, &input)?,
            "mirror" | "blend_mask" => {
                let mut out = Vec::new();
                for (src, dst) in source_names(&target.params.source, target.polarity)
                    .into_iter()
                    .zip(output_names(&target.name, target.polarity))
                {
                    let source = morphs
                        .target(&src, vertices.len())
                        .map(<[MorphDelta]>::to_vec)
                        .ok_or_else(|| {
                            format!(
                                "synthesized '{}': source target '{}' is not on the mesh",
                                target.name, src
                            )
                        })?;
                    let displacement = if target.generator == "mirror" {
                        synth::mirror::displace(&input, &source)
                    } else {
                        synth::blend_mask::displace(&input, &source)
                    };
                    out.push((dst, synth::finish(&input, &displacement)?));
                }
                out
            }
            other => {
                return Err(format!(
                    "synthesized '{}': unknown generator '{}'",
                    target.name, other
                ));
            }
        };
        for (name, deltas) in outputs {
            if morphs.names.contains(&name) {
                return Err(format!(
                    "synthesized '{}': target '{}' is already on the mesh",
                    target.name, name
                ));
            }
            morphs.push(name, deltas);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::synth::test_support::cylinder;
    use super::*;
    use crate::authoring::registry::build_only::{SchemaLandmark, SchemaRegion, SynthParams};

    fn target(
        name: &str,
        generator: &str,
        polarity: KeyPolarity,
        params: SynthParams,
    ) -> SynthesizedTarget {
        SynthesizedTarget {
            name: name.into(),
            generator: generator.into(),
            region: "all".into(),
            polarity,
            params,
            ..Default::default()
        }
    }

    fn schema(targets: Vec<SynthesizedTarget>) -> CharacterSchema {
        CharacterSchema {
            regions: vec![SchemaRegion {
                name: "all".into(),
                joints: vec!["bone".into()],
            }],
            synthesized: targets,
            ..Default::default()
        }
    }

    #[test]
    fn targets_append_in_order_and_may_chain() {
        let (verts, idx, sk) = cylinder(8, 2, 0.5, 1.0);
        let mut morphs = MorphSet {
            names: vec!["authored".into()],
            deltas: vec![MorphDelta::default(); verts.len()],
        };
        let s = schema(vec![
            target(
                "girth",
                "girth",
                KeyPolarity::Bipolar,
                SynthParams::default(),
            ),
            target(
                "girth_masked",
                "blend_mask",
                KeyPolarity::Bipolar,
                SynthParams {
                    source: "girth".into(),
                    ..Default::default()
                },
            ),
            target(
                "girth_mirror",
                "mirror",
                KeyPolarity::Unipolar,
                SynthParams {
                    source: "girth+".into(),
                    ..Default::default()
                },
            ),
            target(
                "peak",
                "bulge",
                KeyPolarity::Unipolar,
                SynthParams::default(),
            ),
            target(
                "ramp",
                "taper",
                KeyPolarity::Unipolar,
                SynthParams::default(),
            ),
            target(
                "skin",
                "surface_offset",
                KeyPolarity::Unipolar,
                SynthParams::default(),
            ),
        ]);
        synthesize(&s, &sk, &verts, &idx, &mut morphs).expect("synthesize");
        assert_eq!(
            morphs.names,
            [
                "authored",
                "girth+",
                "girth-",
                "girth_masked+",
                "girth_masked-",
                "girth_mirror",
                "peak",
                "ramp",
                "skin"
            ]
        );
        assert_eq!(morphs.deltas.len(), 9 * verts.len());
        let plus = morphs.target("girth+", verts.len()).unwrap();
        let masked = morphs.target("girth_masked+", verts.len()).unwrap();
        assert_eq!(
            plus[1].position, masked[1].position,
            "full region weight keeps the source"
        );
        let mirrored = morphs.target("girth_mirror", verts.len()).unwrap();
        assert!(
            (mirrored[1].position[0] - plus[1].position[0]).abs() < 1e-6,
            "a symmetric push mirrors onto itself"
        );
    }

    #[test]
    fn errors_name_the_target_and_the_problem() {
        let (verts, idx, sk) = cylinder(4, 1, 0.5, 1.0);
        let run = |t: SynthesizedTarget| {
            let mut morphs = MorphSet {
                names: vec![],
                deltas: vec![],
            };
            synthesize(&schema(vec![t]), &sk, &verts, &idx, &mut morphs).unwrap_err()
        };
        let err = run(target(
            "x",
            "warp",
            KeyPolarity::Unipolar,
            SynthParams::default(),
        ));
        assert!(err.contains("unknown generator 'warp'"), "{err}");
        let err = run(target(
            "x",
            "mirror",
            KeyPolarity::Unipolar,
            SynthParams {
                source: "nope".into(),
                ..Default::default()
            },
        ));
        assert!(
            err.contains("source target 'nope' is not on the mesh"),
            "{err}"
        );
        let mut t = target("x", "girth", KeyPolarity::Unipolar, SynthParams::default());
        t.region = "wings".into();
        let err = run(t);
        assert!(err.contains("unknown region 'wings'"), "{err}");
        let mut morphs = MorphSet {
            names: vec!["x".into()],
            deltas: vec![MorphDelta::default(); verts.len()],
        };
        let err = synthesize(
            &schema(vec![target(
                "x",
                "girth",
                KeyPolarity::Unipolar,
                SynthParams::default(),
            )]),
            &sk,
            &verts,
            &idx,
            &mut morphs,
        )
        .unwrap_err();
        assert!(err.contains("already on the mesh"), "{err}");
    }

    #[test]
    fn a_landmark_is_placed_from_its_joint() {
        let (verts, idx, sk) = cylinder(8, 2, 0.5, 1.0);
        let mut s = schema(vec![target(
            "tip",
            "landmark",
            KeyPolarity::Bipolar,
            SynthParams {
                landmark: "top".into(),
                translate: [0.0, 0.01, 0.0],
                radius: 0.2,
                range: [-1.0, 3.0],
                ..Default::default()
            },
        )]);
        s.landmarks.push(SchemaLandmark {
            name: "top".into(),
            joint: "bone".into(),
            offset: [0.0, 1.0, 0.0],
        });
        let mut morphs = MorphSet {
            names: Vec::new(),
            deltas: Vec::new(),
        };
        synthesize(&s, &sk, &verts, &idx, &mut morphs).unwrap();
        assert_eq!(morphs.names, ["tip+", "tip-"]);
        // The top pole is the landmark; the bottom pole is out of reach.
        let top = verts.len() - 1;
        let plus = morphs.target("tip+", verts.len()).unwrap();
        assert!((plus[top].position[1] - 0.03).abs() < 1e-6);
        assert_eq!(plus[top - 1].position, [0.0; 3]);
        let minus = morphs.target("tip-", verts.len()).unwrap();
        assert!((minus[top].position[1] + 0.01).abs() < 1e-6);

        s.landmarks[0].joint = "tail".into();
        let err = synthesize(&s, &sk, &verts, &idx, &mut morphs).unwrap_err();
        assert!(
            err.contains("joint 'tail', which the skeleton lacks"),
            "{err}"
        );
    }
}
