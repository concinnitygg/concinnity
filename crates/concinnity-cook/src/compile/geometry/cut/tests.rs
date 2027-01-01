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
    join_pieces(subtract(&build_shape(shape)?, cuts)?.0)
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

// A cut that rounds its rims, in three faces.
fn rounded(mut shape: MeshShape, radius: f32) -> MeshShape {
    shape.edge_radius = radius;
    shape
}

fn slab() -> MeshShape {
    MeshShape {
        half_extents: Some([1.0, 0.1, 1.0]),
        ..cube(1.0)
    }
}

// Every edge has a face on both sides, and none shows its back.
fn check_closed((vertices, indices): &Piece) {
    let mut edges = std::collections::BTreeMap::new();
    for t in indices.as_chunks::<3>().0 {
        let corners = t.map(|i| vertices[usize::from(i)]);
        let at = corners.map(|c| c.0.map(|v| (v + 0.0).to_bits()));
        for k in 0..3 {
            let (a, b) = (at[k], at[(k + 1) % 3]);
            *edges.entry((a, b)).or_insert(0) += 1;
            *edges.entry((b, a)).or_insert(0) -= 1;
        }
        let [a, b, c] = corners;
        let face = cross(sub(b.0, a.0), sub(c.0, a.0));
        let shaded = add(add(a.1, b.1), c.1);
        assert!(dot(face, shaded) > -1e-7, "a face shows its back at {a:?}");
    }
    assert!(edges.values().all(|&n| n == 0), "the mesh is open");
}

// What a round takes off a square rim, for each unit along it.
fn taken_off(radius: f32, steps: f32) -> f32 {
    let step = std::f32::consts::FRAC_PI_2 / steps;
    radius * radius * (1.0 - 0.5 * steps * step.sin())
}

#[test]
fn a_rounded_rim_is_closed_and_meets_both_surfaces() {
    for steps in [1, 3] {
        let mut hole = rounded(drill(0.5), 0.05);
        hole.edge_segments = steps;
        let sharp = cut(&slab(), &[drill(0.5)]).unwrap();
        let round = cut(&slab(), &[hole]).unwrap();
        check_closed(&round);
        let size = |piece: &Piece| bounds(piece.0.iter().map(|v| v.0));
        assert_eq!(size(&round), size(&sharp));
        let rims = 2.0 * std::f32::consts::TAU * 0.5;
        let less = volume(&sharp) - volume(&round);
        let expected = rims * taken_off(0.05, steps as f32);
        assert!((less / expected - 1.0).abs() < 0.1, "{less} {expected}");
        for (pos, normal, ..) in &round.0 {
            let out = pos[0].hypot(pos[2]);
            // The top is flat up to the round, and the wall straight.
            if pos[1] > 0.0999 {
                assert!(normal[1] > 0.999 || out > 0.9, "{pos:?} {normal:?}");
                assert!(out > 0.549);
            } else if pos[1].abs() < 0.05 && out < 0.6 {
                assert!(normal[1].abs() < 1e-3, "{pos:?} {normal:?}");
            }
        }
        // The top's texture runs on into the round the way it lay.
        for t in round.1.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| round.0[usize::from(i)]);
            if ![a, b, c].iter().all(|v| v.1[1] > 0.5) {
                continue;
            }
            let turned = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
                (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            };
            let flat = |v: Vert| [v.0[0], v.0[2]];
            let (seen, laid) = (turned(flat(a), flat(b), flat(c)), turned(a.3, b.3, c.3));
            assert!(seen * laid >= 0.0 || seen.abs() < 1e-6, "the texture flips");
        }
    }
}

// The volume the rounds of `cuts` take off, and the warnings.
fn less_rounded(shape: &MeshShape, cuts: &[MeshShape]) -> (f32, Vec<String>) {
    let (pieces, warnings) = subtract(&build_shape(shape).unwrap(), cuts).unwrap();
    let round = join_pieces(pieces).unwrap();
    check_closed(&round);
    let sharp: Vec<MeshShape> = cuts.iter().map(|c| rounded(c.clone(), 0.0)).collect();
    (
        volume(&cut(shape, &sharp).unwrap()) - volume(&round),
        warnings,
    )
}

#[test]
fn flat_faces_give_every_rim_the_full_round() {
    let mut holes = drill(0.1);
    holes.position = [0.2, 0.0, 0.3];
    holes.mirror = vec![MirrorAxis::X, MirrorAxis::Z];
    let around = std::f32::consts::TAU;
    let arch = doorway(0.3, 0.0);
    for (cuts, rims) in [
        (vec![holes], 8.0 * around * 0.1),
        // An arch, whose round side joins its straight one smoothly.
        (arch.to_vec(), 2.0 * (1.8 + 0.5 * around * 0.3)),
        // A door, open at the edge of the slab.
        (doorway(0.3, 0.6).to_vec(), 2.0 * (0.8 + 0.5 * around * 0.3)),
    ] {
        let cuts: Vec<MeshShape> = cuts.into_iter().map(|c| rounded(c, 0.03)).collect();
        let (less, warnings) = less_rounded(&slab(), &cuts);
        assert!(warnings.is_empty(), "{warnings:?}");
        let expected = rims * taken_off(0.03, 3.0);
        assert!((less / expected - 1.0).abs() < 0.15, "{less} {expected}");
    }
}

// A box with a round end toward -Z.
fn doorway(half: f32, z: f32) -> [MeshShape; 2] {
    let mut side = cube(half);
    side.position = [0.0, 0.0, half + z];
    let mut arch = drill(half);
    arch.segments = Some(64);
    arch.position = [0.0, 0.0, z];
    [side, arch]
}

#[test]
fn a_round_without_the_room_gets_smaller_and_warns() {
    for radius in [0.05, 1000.0] {
        let mut hole = rounded(drill(0.3), radius);
        hole.position = [0.66, 0.0, 0.0];
        let (less, warnings) = less_rounded(&slab(), &[hole]);
        // It takes nine tenths of the 0.04 up to the slab's edge, all around.
        let expected = 2.0 * std::f32::consts::TAU * 0.3 * taken_off(0.036, 3.0);
        assert!((less / expected - 1.0).abs() < 0.1, "{less} {expected}");
        let found = "the round on 2 of its 2 rims is only 0.0359 instead of";
        assert!(warnings[0].contains(found), "{warnings:?}");
    }
}

#[test]
fn a_rim_that_cannot_be_rounded_stays_sharp_and_says_why() {
    let mut across = drill(0.2);
    across.rotation_deg = [90.0, 0.0, 0.0];
    let mut notch = drill(0.2);
    notch.position = [0.0, 0.0, 1.0];
    let mut beside = drill(0.2);
    beside.position = [0.3, 0.0, 0.0];
    let mut slanted = drill(0.05);
    slanted.rotation_deg = [0.0, 0.0, 75.0];
    // A blind hole in the floor of a wider one, which leaves it no rim.
    let mut blind = drill(0.1);
    blind.position = [0.0, 4.95, 0.0];
    let mut bore = drill(0.4);
    bore.position = [0.0, 5.0, 0.0];
    for (shape, cuts, why) in [
        (drill(1.0), vec![across], "is curved there"),
        (slab(), vec![notch], "crosses an edge"),
        (
            slab(),
            vec![drill(0.2), beside],
            "or a copy of this one, meets it",
        ),
        (slab(), vec![slanted], "too flat an angle"),
        (slab(), vec![blind, bore], "where it meets another cut"),
        (slab(), vec![drill(0.1), drill(0.2)], "no rim of its own"),
    ] {
        let mut soft = cuts.clone();
        soft[0].edge_radius = 0.02;
        let (pieces, warnings) = subtract(&build_shape(&shape).unwrap(), &soft).unwrap();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].starts_with("`cuts[0]` (`cylinder`): "));
        assert!(warnings[0].contains(why), "{warnings:?}");
        assert_eq!(join_pieces(pieces).unwrap(), cut(&shape, &cuts).unwrap());
    }
}

#[test]
fn only_the_cuts_that_ask_for_a_round_get_one() {
    let holes = |radii: [f32; 3]| {
        let mut x = -0.9;
        radii.map(|radius| {
            x += 0.45;
            let mut hole = rounded(drill(0.1), radius);
            hole.position = [x, 0.0, 0.0];
            hole
        })
    };
    let (less, warnings) = less_rounded(&slab(), &holes([0.04, 0.0, 0.02]));
    assert!(warnings.is_empty(), "{warnings:?}");
    let rims = 2.0 * std::f32::consts::TAU * 0.1;
    let expected = rims * (taken_off(0.04, 3.0) + taken_off(0.02, 3.0));
    assert!((less / expected - 1.0).abs() < 0.15, "{less} {expected}");

    // The rim at the top belongs to the shallow cut and to the deeper one below it.
    let (mut shallow, mut deep) = (cube(0.3), rounded(cube(0.3), 0.02));
    shallow.position = [0.0, 0.3, 0.0];
    deep.half_extents = Some([0.3, 1.0, 0.3]);
    let (_, warnings) = less_rounded(&slab(), &[shallow, deep]);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].starts_with("`cuts[1]` (`box`): 1 of its 2 rims stays sharp"));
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
    let mut hollow = cube(0.5);
    hollow.edge_radius = -0.1;
    for (shape, cuts, needle) in [
        (
            cube(1.0),
            vec![hollow],
            "`cuts[0]` (`box`): `edge_radius` must be non-negative",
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
