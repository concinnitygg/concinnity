use concinnity_core::math::vec3::{cross, dot, sub};
use concinnity_engine::components::{MeshRepeat, MirrorAxis, ProceduralMesh};
use concinnity_engine::geometry::join_pieces;

use super::*;

fn cube(half: f32) -> MeshShape {
    MeshShape {
        generator: "box".into(),
        half_extents: Some([half; 3]),
        ..Default::default()
    }
}

fn drill(radius: f32) -> MeshShape {
    MeshShape {
        generator: "cylinder".into(),
        radius: Some(radius),
        height: Some(10.0),
        segments: Some(32),
        ..Default::default()
    }
}

fn cut(shape: &MeshShape, cuts: &[MeshShape]) -> Result<Piece, String> {
    join_pieces(subtract(&build_shape(shape)?, cuts)?)
}

// Goes by the normals: some generators wind some of their faces inward.
fn volume((vertices, indices): &Piece) -> f32 {
    indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| vertices[usize::from(i)]))
        .map(|[a, b, c]| {
            let face = cross(sub(b.0, a.0), sub(c.0, a.0));
            let outward = dot(face, a.1).signum();
            outward * dot(a.0, cross(b.0, c.0)) / 6.0
        })
        .sum()
}

// The volume of a unit-height prism on a regular polygon.
fn polygon(radius: f32, sides: f32) -> f32 {
    0.5 * sides * radius * radius * (std::f32::consts::TAU / sides).sin()
}

#[test]
fn a_hole_removes_its_volume_and_shades_its_wall_inward() {
    let holed = cut(&cube(1.0), &[drill(0.5)]).unwrap();
    assert!((volume(&holed) - (8.0 - 2.0 * polygon(0.5, 32.0))).abs() < 1e-3);
    let mut wall = 0;
    for t in holed.1.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| holed.0[usize::from(i)]);
        let face = cross(sub(b.0, a.0), sub(c.0, a.0));
        for (pos, normal, ..) in [a, b, c] {
            assert!(dot(face, normal) >= 0.0, "{normal:?} faces away");
            // The wall keeps the drill's round shading, turned to the axis.
            if normal[1].abs() < 0.5 && pos[0].hypot(pos[2]) < 0.6 {
                assert!((pos[0] * normal[0] + pos[2] * normal[2] + 0.5).abs() < 1e-3);
                wall += 1;
            }
        }
    }
    assert!(wall >= 32 * 6, "the hole has a wall");
}

#[test]
fn an_untouched_face_keeps_its_texture_coordinates() {
    let holed = cut(&cube(1.0), &[drill(0.5)]).unwrap();
    // The top of a box runs its texture from -X to +X and -Z to +Z, a unit a
    // meter.
    for (pos, normal, _, uv) in holed.0 {
        if normal[1] > 0.99 {
            assert!((uv[0] - (pos[0] + 1.0)).abs() < 1e-4);
            assert!((uv[1] - (1.0 + pos[2])).abs() < 1e-4);
        }
    }
}

#[test]
fn a_repeated_and_mirrored_cut_reaches_every_copy() {
    let mut slab = cube(1.0);
    slab.scale = [4.0, 1.0, 1.0];
    let mut holes = drill(0.25);
    holes.position = [1.0, 0.0, 0.0];
    holes.repeat = vec![MeshRepeat {
        count: 3,
        step: [1.0, 0.0, 0.0],
        ..Default::default()
    }];
    holes.mirror = vec![MirrorAxis::X];
    let holed = cut(&slab, &[holes]).unwrap();
    assert!((volume(&holed) - (32.0 - 12.0 * polygon(0.25, 32.0))).abs() < 1e-2);
}

#[test]
fn every_solid_generator_can_be_cut_and_can_cut() {
    let profile = Some(vec![[0.1, -0.6], [0.6, -0.6], [0.6, 0.6], [0.1, 0.6]]);
    let mut shapes = vec![cube(0.5), drill(0.5)];
    for generator in ["sphere", "extrude", "lathe", "loft", "sweep"] {
        shapes.push(MeshShape {
            generator: generator.into(),
            profile: profile.clone(),
            sections: [-0.6, 0.6]
                .map(|z| concinnity_engine::components::LoftSection {
                    z,
                    ..Default::default()
                })
                .to_vec(),
            path: vec![[0.0, 0.0, -0.6], [0.0, 0.0, 0.6]],
            ..Default::default()
        });
    }
    for shape in &shapes {
        let whole = join_pieces(build_shape(shape).unwrap()).unwrap();
        let mut corner = cube(0.5);
        corner.position = [0.55, 0.45, 0.4];
        let less = cut(shape, &[corner.clone()])
            .unwrap_or_else(|e| panic!("cutting {}: {e}", shape.generator));
        assert!(volume(&less) < volume(&whole), "{}", shape.generator);
        let less = cut(&corner, std::slice::from_ref(shape))
            .unwrap_or_else(|e| panic!("cutting with {}: {e}", shape.generator));
        assert!(volume(&less) < 1.0, "{}", shape.generator);
    }
}

#[test]
fn a_mesh_with_rounded_edges_can_be_cut() {
    let block = MeshShape {
        generator: "extrude".into(),
        profile: Some(vec![[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]),
        ..Default::default()
    };
    for mut shape in [cube(0.5), drill(0.5), block] {
        shape.height = Some(1.0);
        shape.edge_radius = 0.05;
        let whole = join_pieces(build_shape(&shape).unwrap()).unwrap();
        // One hole through the flat faces, one notch across the rounded edge.
        let mut notch = cube(0.1);
        notch.position = [0.0, 0.5, 0.5];
        for (cutter, removed) in [(drill(0.2), polygon(0.2, 32.0)), (notch, 0.002)] {
            let left = volume(&cut(&shape, &[cutter]).unwrap());
            assert!((volume(&whole) - left - removed).abs() < 5e-4, "{left}");
        }
    }
}

#[test]
fn a_cut_that_cannot_be_made_says_which_and_why() {
    let mut away = cube(0.5);
    away.position = [9.0, 0.0, 0.0];
    // Both inside the bounds of what they cut, or at them: one in the hole of a
    // ring, one flush against a side.
    let ring = MeshShape {
        generator: "lathe".into(),
        profile: Some(vec![[0.4, -0.1], [0.5, -0.1], [0.5, 0.1], [0.4, 0.1]]),
        ..Default::default()
    };
    let mut beside = cube(0.5);
    beside.position = [1.5, 0.0, 0.0];
    let sheet = MeshShape {
        generator: "plane".into(),
        ..Default::default()
    };
    let mut soft = cube(0.5);
    soft.edge_radius = 0.1;
    for (shape, cuts, needle) in [
        (
            cube(1.0),
            vec![soft],
            "`cuts[0]` (`box`): a cut can't have an `edge_radius`",
        ),
        (
            cube(1.0),
            vec![drill(0.5), away],
            "`cuts[1]` (`box`): it does not reach",
        ),
        (
            ring,
            vec![drill(0.1)],
            "`cuts[0]` (`cylinder`): it does not reach",
        ),
        (
            cube(1.0),
            vec![beside],
            "`cuts[0]` (`box`): it does not reach",
        ),
        (
            cube(1.0),
            vec![cube(2.0)],
            "`cuts[0]` (`box`): it removes the whole mesh",
        ),
        (
            cube(1.0),
            vec![sheet.clone()],
            "`cuts[0]` (`plane`): the shape is not a closed solid",
        ),
        (
            sheet,
            vec![drill(0.5)],
            "it can't be cut: the shape is not a closed solid",
        ),
    ] {
        let err = cut(&shape, &cuts).unwrap_err();
        assert!(err.contains(needle), "{err}");
    }
}

#[test]
fn an_authored_mesh_reads_its_shape_and_cuts() {
    let args = serde_json::json!({
        "generator": "box", "half_extents": [1, 1, 1], "lod_levels": 2,
        "cuts": [{"generator": "cylinder", "radius": 0.5, "height": 4, "mirror": ["z"]}],
    });
    super::super::compile_procedural_mesh_payload(&args).expect("the mesh compiles");
    let mesh: ProceduralMesh = serde_json::from_value(args).unwrap();
    assert_eq!(mesh.shape.half_extents, Some([1.0; 3]));
    assert_eq!(mesh.cuts[0].mirror, [MirrorAxis::Z]);
    let bytes = postcard::to_allocvec(&mesh).unwrap();
    assert_eq!(
        postcard::from_bytes::<ProceduralMesh>(&bytes).unwrap(),
        mesh
    );
}
