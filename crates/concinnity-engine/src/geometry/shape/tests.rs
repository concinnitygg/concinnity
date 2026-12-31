use alloc::collections::BTreeMap;
use alloc::{format, vec};

use concinnity_core::math::vec3::{cross, dot, length, sub};

use super::*;

fn shape(generator: &str) -> MeshShape {
    MeshShape {
        generator: generator.into(),
        ..Default::default()
    }
}

fn square(half: f32) -> Vec<[f32; 2]> {
    alloc::vec![[-half, -half], [half, -half], [half, half], [-half, half]]
}

fn built(shape: &MeshShape) -> Piece {
    let pieces = build_shape(shape).unwrap_or_else(|e| panic!("{}: {e}", shape.generator));
    join_pieces(pieces).expect("the pieces join")
}

fn refused(shape: &MeshShape) -> String {
    build_shape(shape).expect_err("the shape is refused")
}

fn triangles(piece: &Piece) -> impl Iterator<Item = [Vert; 3]> {
    piece
        .1
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| piece.0[usize::from(i)]))
}

fn volume(piece: &Piece) -> f32 {
    triangles(piece)
        .map(|[a, b, c]| dot(a.0, cross(b.0, c.0)) / 6.0)
        .sum()
}

fn bounds(piece: &Piece) -> ([f32; 3], [f32; 3]) {
    let axis = |k: usize| piece.0.iter().map(move |v| v.0[k]);
    (
        core::array::from_fn(|k| axis(k).fold(f32::INFINITY, f32::min)),
        core::array::from_fn(|k| axis(k).fold(f32::NEG_INFINITY, f32::max)),
    )
}

// Every edge is shared by exactly two faces running it opposite ways, and
// every corner's normal leans the way its face looks.
fn assert_closed(piece: &Piece) {
    let mut edges: BTreeMap<[[u32; 3]; 2], i32> = BTreeMap::new();
    for [a, b, c] in triangles(piece) {
        let face = cross(sub(b.0, a.0), sub(c.0, a.0));
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let [from_at, to_at] = [from.0, to.0].map(|p| p.map(f32::to_bits));
            *edges.entry([from_at, to_at]).or_default() += 1;
            *edges.entry([to_at, from_at]).or_default() -= 1;
            assert!(
                dot(face, from.1) > 0.0,
                "{:?} faces away from {face:?}",
                from.1
            );
            assert!((length(from.1) - 1.0).abs() < 1e-4);
        }
    }
    assert!(!edges.is_empty());
    assert!(edges.values().all(|&n| n == 0), "an edge has one face");
}

fn slab() -> MeshShape {
    MeshShape {
        half_extents: Some([0.5, 0.2, 0.3]),
        ..shape("box")
    }
}

fn drum() -> MeshShape {
    MeshShape {
        radius: Some(0.3),
        height: Some(0.8),
        ..shape("cylinder")
    }
}

// An L, whose inner corner is concave.
fn bracket() -> MeshShape {
    MeshShape {
        profile: Some(vec![
            [0.0, 0.0],
            [0.8, 0.0],
            [0.8, 0.3],
            [0.3, 0.3],
            [0.3, 0.6],
            [0.0, 0.6],
        ]),
        height: Some(0.4),
        ..shape("extrude")
    }
}

// The volume by the way the faces look: the sharp cylinder winds some inward.
fn volume_by_normals(piece: &Piece) -> f32 {
    triangles(piece)
        .map(|[a, b, c]| {
            let face = cross(sub(b.0, a.0), sub(c.0, a.0));
            dot(face, a.1).signum() * dot(a.0, cross(b.0, c.0)) / 6.0
        })
        .sum()
}

#[test]
fn rounded_edges_take_a_little_away_inside_the_same_bounds() {
    let mut soft = bracket();
    soft.corner_radius = Some(0.1);
    for sharp in [slab(), drum(), bracket(), soft] {
        let name = &sharp.generator;
        let whole = built(&sharp);
        let mut last = 0.0;
        // Zero steps count as one, and nine as eight.
        for edge_segments in [0, 1, 2, 3, 8, 9] {
            let piece = built(&MeshShape {
                edge_radius: 0.05,
                edge_segments,
                ..sharp.clone()
            });
            assert_closed(&piece);
            assert_eq!(bounds(&piece), bounds(&whole), "{name}");
            let share = volume(&piece) / volume_by_normals(&whole);
            assert!(share > 0.9 && share < 1.0, "{name}: {share}");
            // More steps cut less off.
            assert!(share >= last, "{name}: {share} after {last}");
            last = share;
            if name == "box" {
                let n = edge_segments.clamp(1, 8) as usize;
                assert_eq!(piece.1.len() / 3, 12 + 24 * n + 8 * n * n);
            }
        }
    }
}

#[test]
fn a_rounded_shape_keeps_its_flat_faces_flat() {
    let rounded = |sharp: MeshShape| {
        built(&MeshShape {
            edge_radius: 0.05,
            ..sharp
        })
    };
    let half = [0.5, 0.2, 0.3];
    let piece = rounded(slab());
    for (pos, normal, ..) in &piece.0 {
        let on = (0..3).filter(|&k| pos[k].abs() == half[k]);
        for k in on {
            let face = core::array::from_fn(|i| if i == k { pos[k].signum() } else { 0.0 });
            assert_eq!(*normal, face, "{pos:?}");
        }
    }
    // The top shows the same texture as a sharp one's.
    for (pos, _, _, uv) in piece.0.iter().filter(|v| v.1[1] == 1.0) {
        let sharp = [pos[0] + half[0], pos[2] + half[2]];
        assert!((0..2).all(|k| (uv[k] - sharp[k]).abs() < 1e-6), "{uv:?}");
    }
    for (pos, normal, ..) in &rounded(drum()).0 {
        if pos[1].abs() == 0.4 {
            assert_eq!(*normal, [0.0, pos[1].signum(), 0.0]);
        } else if pos[1].abs() < 0.3501 {
            assert_eq!(normal[1], 0.0);
        }
    }
    for (pos, normal, _, uv) in &rounded(bracket()).0 {
        if pos[1].abs() == 0.2 {
            let up = pos[1].signum();
            assert_eq!(*normal, [0.0, up, 0.0]);
            assert_eq!(*uv, [pos[0], pos[2] * up]);
        } else if pos[1].abs() < 0.1501 {
            assert!(normal.iter().any(|n| n.abs() == 1.0), "{normal:?}");
        }
    }
}

// The texture runs one unit a meter along the curve, so a triangle covers about
// as much of it as it does of the surface.
#[test]
fn a_texture_is_not_stretched_over_a_rounded_edge() {
    for (sharp, edge_segments) in [
        (slab(), 2),
        (slab(), 3),
        (slab(), 8),
        (drum(), 1),
        (drum(), 3),
        (bracket(), 1),
        (bracket(), 3),
    ] {
        let (least, most) = stretch(&built(&MeshShape {
            edge_radius: 0.05,
            edge_segments,
            ..sharp
        }));
        assert!(least > 0.85 && most < 1.35, "{least} to {most}");
    }
}

// The least and the most of the texture a triangle's edge covers, for its
// length.
fn stretch(piece: &Piece) -> (f32, f32) {
    let edges = triangles(piece).flat_map(|[a, b, c]| [(a, b), (b, c), (c, a)]);
    edges.fold((f32::INFINITY, 0.0), |(least, most), (from, to)| {
        let [du, dv] = [0, 1].map(|k| to.3[k] - from.3[k]);
        let drawn = concinnity_core::math::sqrt(du * du + dv * dv) / length(sub(to.0, from.0));
        (least.min(drawn), most.max(drawn))
    })
}

#[test]
fn an_edge_radius_too_large_is_cut_to_fit() {
    let mut cube = slab();
    cube.half_extents = Some([0.5; 3]);
    let mut puck = drum();
    puck.height = Some(0.2);
    let mut ball = drum();
    ball.height = Some(0.6);
    // Low enough for the whole height to be one round.
    let mut flat = bracket();
    flat.height = Some(0.2);
    for sharp in [slab(), cube, drum(), puck, ball, bracket(), flat] {
        for edge_segments in [1, 2, 3] {
            let piece = built(&MeshShape {
                edge_radius: 9.0,
                edge_segments,
                ..sharp.clone()
            });
            assert_closed(&piece);
            assert_eq!(bounds(&piece), bounds(&built(&sharp)));
        }
    }
}

#[test]
fn an_edge_radius_is_halved_while_parts_of_the_outline_would_touch() {
    // Two squares joined by a neck 0.1 wide.
    let (wide, narrow) = (0.4, 0.05);
    let dumbbell = MeshShape {
        profile: Some(vec![
            [-1.0, -wide],
            [-0.3, -wide],
            [-0.3, -narrow],
            [0.3, -narrow],
            [0.3, -wide],
            [1.0, -wide],
            [1.0, wide],
            [0.3, wide],
            [0.3, narrow],
            [-0.3, narrow],
            [-0.3, wide],
            [-1.0, wide],
        ]),
        height: Some(2.0),
        ..shape("extrude")
    };
    let rounded = |edge_radius| {
        built(&MeshShape {
            edge_radius,
            ..dumbbell.clone()
        })
    };
    // At 0.05 the sides of the neck meet, and past that they change places
    // without crossing.
    for too_large in [0.16, 0.08] {
        assert_eq!(rounded(too_large), rounded(0.04));
    }
    assert_eq!(rounded(0.05), rounded(0.025));
    let piece = rounded(0.04);
    assert_closed(&piece);
    assert_eq!(bounds(&piece), bounds(&built(&dumbbell)));
}

#[test]
fn an_edge_radius_equal_to_the_corner_radius_keeps_its_size() {
    for radius in [0.01, 0.05] {
        for corner_segments in [2, 4, 8] {
            let piece = built(&MeshShape {
                corner_radius: Some(radius),
                corner_segments: Some(corner_segments),
                edge_radius: radius,
                ..bracket()
            });
            assert_closed(&piece);
            let flat = (piece.0.iter())
                .filter(|v| v.0[1] == 0.2)
                .fold(0.0, |far: f32, v| far.max(v.0[0]));
            let rim = (0.8 - flat) / radius;
            assert!(rim > 0.9 && rim <= 1.001, "{rim}");
        }
    }
}

#[test]
fn a_lathe_rounds_the_corners_of_its_outline_off_the_axis() {
    let mut can = shape("lathe");
    can.segments = Some(64);
    can.profile = Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    let sharp = built(&can);
    can.corner_radius = Some(0.0);
    assert_eq!(built(&can), sharp);
    can.corner_radius = Some(0.2);
    let round = built(&can);
    assert_closed(&round);
    assert_eq!(bounds(&round), bounds(&sharp));
    assert!(volume(&round) < volume(&sharp) && volume(&round) > 0.9 * volume(&sharp));
    // The ends still reach the axis.
    for y in [0.0, 1.0] {
        assert!(round.0.iter().any(|v| v.0 == [0.0, y, 0.0]), "{y}");
    }
}

#[test]
fn an_edge_radius_the_shape_cannot_use_is_refused() {
    let mut bad = drum();
    bad.edge_radius = 0.01;
    bad.segments = Some(u32::MAX);
    assert!(refused(&bad).contains("u16 limit"));
    for radius in [-0.1, f32::NAN] {
        bad = slab();
        bad.edge_radius = radius;
        assert!(refused(&bad).contains("`edge_radius` must be non-negative"));
    }
    bad = bracket();
    bad.edge_radius = 0.01;
    bad.corner_radius = Some(0.1);
    bad.corner_segments = Some(2000);
    assert!(refused(&bad).contains("u16 limit"));
    // A hole joined to the outside, which can't be filled with sharp rims either.
    let mut ring = square(1.0);
    ring.push([-1.0, -1.0]);
    ring.extend([
        [-0.5, -0.5],
        [-0.5, 0.5],
        [0.5, 0.5],
        [0.5, -0.5],
        [-0.5, -0.5],
    ]);
    bad = bracket();
    bad.profile = Some(ring);
    bad.edge_radius = 0.05;
    assert!(refused(&bad).contains("touches itself"));
    bad = shape("sphere");
    bad.edge_radius = 0.1;
    assert!(refused(&bad).contains("`box`, `cylinder` and `extrude` do"));
}

#[test]
fn a_lathe_turns_its_outline_into_a_closed_solid() {
    let mut can = shape("lathe");
    can.segments = Some(64);
    // The outline runs clockwise and touches the axis at both ends.
    can.profile = Some(alloc::vec![[0.0, 2.0], [1.0, 2.0], [1.0, 0.0], [0.0, 0.0]]);
    let piece = built(&can);
    assert_closed(&piece);
    let full = core::f32::consts::TAU;
    assert!((volume(&piece) - full).abs() < 0.02 * full);
}

#[test]
fn a_lathe_off_the_axis_leaves_a_hole() {
    let mut ring = shape("lathe");
    ring.segments = Some(64);
    ring.profile = Some(alloc::vec![[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]]);
    let piece = built(&ring);
    assert_closed(&piece);
    let full = 3.0 * core::f32::consts::PI;
    assert!((volume(&piece) - full).abs() < 0.02 * full);

    ring.profile = Some(alloc::vec![[-1.0, 0.0], [2.0, 0.0], [2.0, 1.0]]);
    assert!(refused(&ring).contains("negative radius"));
}

#[test]
fn the_smooth_angle_decides_which_edges_are_shared() {
    let mut can = shape("lathe");
    can.segments = Some(16);
    can.profile = Some(alloc::vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    // Round the side, hard at the rims: a side normal stays level.
    for (pos, normal, ..) in built(&can).0 {
        assert!(
            normal[1].abs() < 1e-3 || normal[1].abs() > 0.999,
            "{normal:?}"
        );
        if normal[1].abs() < 1e-3 {
            assert!(dot(pos, normal) > 0.999, "the side is round");
        }
    }
    can.smooth_angle = 0.0;
    let flat = built(&can);
    for [a, b, c] in triangles(&flat) {
        assert!(dot(a.1, b.1) > 0.999 && dot(b.1, c.1) > 0.999);
    }
}

#[test]
fn a_lathe_lays_a_texture_flat_on_its_ends() {
    let (verts, _) = built(&MeshShape {
        profile: Some(vec![[0.0, 0.0], [0.35, 0.0], [0.35, 1.0], [0.0, 1.0]]),
        ..shape("lathe")
    });
    let mut repeats = 0.0_f32;
    for (pos, normal, _, uv) in verts {
        if normal[1].abs() > 0.9 {
            assert_eq!(uv, [pos[0], pos[2] * normal[1].signum()]);
        } else {
            repeats = repeats.max(uv[0]);
        }
    }
    // 2.2 m around, drawn as two whole repeats.
    assert!((repeats - 2.0).abs() < 1e-4, "{repeats}");
}

// A normal map's green points against v, along the bitangent the shaders derive
// as the normal crossed with the tangent.
#[test]
fn every_generator_reads_a_normal_map_the_same_way_up() {
    let sections = [0.0, 1.0].map(|z| LoftSection {
        z,
        ..Default::default()
    });
    let profile = Some(vec![[0.0, 0.0], [0.5, 0.0], [0.4, 1.0], [0.0, 1.2]]);
    for generator in [
        "box",
        "cylinder",
        "sphere",
        "plane",
        "room",
        "water_grid",
        "extrude",
        "lathe",
        "loft",
        "sweep",
    ] {
        let plain = MeshShape {
            profile: profile.clone(),
            sections: sections.to_vec(),
            path: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [2.0, 1.0, 4.0]],
            ..shape(generator)
        };
        let backward = MeshShape {
            profile: profile.clone().map(|p| p.into_iter().rev().collect()),
            ..plain.clone()
        };
        let reflected = MeshShape {
            scale: [-1.0, 1.0, 1.0],
            position: [3.0, 0.0, 0.0],
            mirror: vec![MirrorAxis::X],
            ..plain.clone()
        };
        let rounded = MeshShape {
            edge_radius: 0.2,
            ..plain.clone()
        };
        let mut shapes = vec![plain, backward, reflected];
        if ["box", "cylinder", "extrude"].contains(&generator) {
            shapes.push(rounded);
        }
        for shape in shapes {
            assert_upright(generator, &built(&shape));
        }
    }
}

#[test]
fn a_texture_is_not_mirrored_beside_a_narrow_slot() {
    for (width, edge_segments) in [(0.05, 1), (0.002, 1), (0.002, 3)] {
        let slotted = MeshShape {
            profile: Some(vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.5 + width, 1.0],
                [0.5 + width, 0.5],
                [0.5, 0.5],
                [0.5, 1.0],
                [0.0, 1.0],
            ]),
            edge_radius: 0.05,
            edge_segments,
            ..shape("extrude")
        };
        let name = format!("a {width} slot at {edge_segments}");
        assert_upright(&name, &built(&slotted));
    }
}

fn assert_upright(name: &str, piece: &Piece) {
    let mut seen = 0;
    for [a, b, c] in triangles(piece) {
        let (e, f) = (sub(b.0, a.0), sub(c.0, a.0));
        let [du, dv] = [b, c].map(|p| [p.3[0] - a.3[0], p.3[1] - a.3[1]]);
        let area = du[0] * dv[1] - dv[0] * du[1];
        if area.abs() < 1e-7 {
            continue;
        }
        let along =
            |s: f32, t: f32| -> [f32; 3] { core::array::from_fn(|k| (e[k] * s + f[k] * t) / area) };
        let (tangent, down) = (along(dv[1], -du[1]), along(-dv[0], du[0]));
        assert!(
            dot(cross(a.1, tangent), down) < 0.0,
            "{name}: {a:?} {b:?} {c:?}"
        );
        seen += 1;
    }
    assert!(seen > 0, "{name} has no textured face");
}

#[test]
fn a_loft_skins_its_sections_and_caps_the_ends() {
    let mut hull = shape("loft");
    hull.profile = Some(square(1.0));
    let section = |z: f32, size: f32| LoftSection {
        z,
        scale: [size, size],
        ..Default::default()
    };
    hull.sections = alloc::vec![section(0.0, 1.0), section(3.0, 0.0)];
    let pyramid = built(&hull);
    assert_closed(&pyramid);
    assert!((volume(&pyramid) - 4.0).abs() < 1e-3);

    // A concave outline whose last point repeats its first.
    let l_shape = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
        [0.0, 0.0],
    ];
    hull.profile = Some(l_shape.to_vec());
    let spire = built(&hull);
    assert_closed(&spire);
    assert!((volume(&spire) - 3.0).abs() < 1e-3);
    hull.profile = Some(square(1.0));

    // A curved run passes through every section and never beyond them.
    hull.sections = alloc::vec![section(0.0, 1.0), section(1.0, 2.0), section(4.0, 2.0)];
    hull.subdivisions = Some(8);
    let bell = built(&hull);
    assert_closed(&bell);
    assert_eq!(bounds(&bell), ([-2.0, -2.0, 0.0], [2.0, 2.0, 4.0]));
}

#[test]
fn a_loft_names_the_section_it_cannot_use() {
    let mut hull = shape("loft");
    assert!(refused(&hull).contains("at least 2 `sections`"));
    let section = |z: f32, points: Vec<[f32; 2]>| LoftSection {
        z,
        points,
        ..Default::default()
    };
    hull.sections = alloc::vec![section(0.0, square(1.0)), section(1.0, Vec::new())];
    assert!(refused(&hull).contains("`sections[1]` has no `points`"));
    hull.sections[1].points = square(1.0)[..3].to_vec();
    assert!(refused(&hull).contains("`sections[1]` has 3 points"));
    hull.sections[1] = section(0.0, square(1.0));
    assert!(refused(&hull).contains("`sections[1].z`"));
}

#[test]
fn a_sweep_keeps_its_width_around_a_corner() {
    let mut pipe = shape("sweep");
    pipe.profile = Some(square(0.5));
    pipe.path = alloc::vec![[0.0; 3], [0.0, 0.0, 4.0], [4.0, 0.0, 4.0]];
    let elbow = built(&pipe);
    assert_closed(&elbow);
    // Two runs four long, sharing the mitered corner.
    assert!((volume(&elbow) - 8.0).abs() < 1e-3);
    assert_eq!(bounds(&elbow), ([-0.5, -0.5, 0.0], [4.0, 0.5, 4.5]));
}

#[test]
fn a_sweep_that_returns_to_its_start_closes() {
    let mut frame = shape("sweep");
    frame.profile = Some(square(0.5));
    frame.path = alloc::vec![
        [0.0; 3],
        [4.0, 0.0, 0.0],
        [4.0, 0.0, 4.0],
        [0.0, 0.0, 4.0],
        [0.0; 3]
    ];
    let loop_ = built(&frame);
    assert_closed(&loop_);
    assert!((volume(&loop_) - 16.0).abs() < 1e-3);

    // A loop that leaves its plane turns the outline on the way round, and
    // still meets itself.
    frame.path[1][1] = 2.0;
    frame.path[3][1] = -1.0;
    frame.subdivisions = Some(6);
    assert_closed(&built(&frame));
}

#[test]
fn a_sweep_refuses_a_path_it_cannot_follow() {
    let mut pipe = shape("sweep");
    pipe.profile = Some(square(0.5));
    pipe.path = alloc::vec![[0.0; 3]];
    assert!(refused(&pipe).contains("at least 2 points"));
    pipe.path = alloc::vec![[0.0; 3], [0.0; 3], [1.0, 0.0, 0.0]];
    assert!(refused(&pipe).contains("at the same place"));
    pipe.path = alloc::vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0; 3]];
    assert!(refused(&pipe).contains("doubles back"));
}

#[test]
fn placing_a_shape_scales_then_turns_then_moves_it() {
    let mut slab = shape("box");
    slab.half_extents = Some([1.0; 3]);
    slab.scale = [2.0, 1.0, -1.0];
    slab.rotation_deg = [0.0, 90.0, 0.0];
    slab.position = [10.0, 0.0, 0.0];
    let piece = built(&slab);
    let (min, max) = bounds(&piece);
    for (got, want) in min
        .iter()
        .chain(&max)
        .zip([9.0, -1.0, -2.0, 11.0, 1.0, 2.0])
    {
        assert!((got - want).abs() < 1e-4, "{min:?} {max:?}");
    }
    // The negative scale turned the faces, so they still look outward.
    assert!((volume(&piece) - 16.0).abs() < 1e-2);
    slab.scale = [1.0, 0.0, 1.0];
    assert!(refused(&slab).contains("`scale`"));
}

#[test]
fn repeats_make_rings_and_grids() {
    let mut post = shape("box");
    post.position = [3.0, 0.0, 0.0];
    post.repeat = alloc::vec![MeshRepeat {
        count: 4,
        turn_deg: [0.0, 90.0, 0.0],
        ..Default::default()
    }];
    let ring = build_shape(&post).unwrap();
    assert_eq!(ring.len(), 4);
    let (min, max) = bounds(&join_pieces(ring).unwrap());
    assert!((min[2] + 3.5).abs() < 1e-4 && (max[2] - 3.5).abs() < 1e-4);

    let row = |step: [f32; 3]| MeshRepeat {
        count: 3,
        step,
        ..Default::default()
    };
    post.repeat = alloc::vec![row([2.0, 0.0, 0.0]), row([0.0, 0.0, 5.0])];
    let grid = build_shape(&post).unwrap();
    assert_eq!(grid.len(), 9);
    assert_eq!(bounds(&grid[8]), ([6.5, -0.5, 9.5], [7.5, 0.5, 10.5]));

    post.repeat[0].count = 0;
    assert!(refused(&post).contains("`count`"));
    post.repeat[0].count = u32::MAX;
    assert!(refused(&post).contains("u16 limit"));
}

#[test]
fn a_half_shape_joins_its_mirror_image_without_a_seam() {
    // Half a sixteen-sided drum, flat where it meets the mirror plane.
    let mut half = shape("loft");
    half.profile = Some(
        (0..=8)
            .map(|i| {
                let angle = core::f32::consts::PI * i as f32 / 8.0;
                [
                    concinnity_core::math::sin(angle),
                    concinnity_core::math::cos(angle),
                ]
            })
            .collect(),
    );
    half.sections = alloc::vec![
        LoftSection::default(),
        LoftSection {
            z: 1.0,
            ..Default::default()
        }
    ];
    half.mirror = alloc::vec![MirrorAxis::X];
    let pieces = build_shape(&half).unwrap();
    assert_eq!(pieces.len(), 1, "the halves are one solid");
    let drum = &pieces[0];
    assert_closed(drum);
    for (pos, normal, ..) in &drum.0 {
        if pos[0] == 0.0 && normal[2].abs() < 0.5 {
            assert!(normal[0].abs() < 1e-6, "the seam is smooth: {normal:?}");
        }
    }
}

// Shapes with a flat side on a mirror plane, each with the whole it is part of.
fn parts_and_wholes() -> Vec<(&'static str, MeshShape, MeshShape)> {
    let tee = |left: f32| MeshShape {
        profile: Some(vec![
            [left, 0.0],
            [0.1, 0.0],
            [0.1, 0.4],
            [0.3, 0.4],
            [0.3, 0.6],
            [left, 0.6],
        ]),
        ..bracket()
    };
    let mut whole_tee = tee(-0.1);
    whole_tee.profile = Some(vec![
        [-0.1, 0.0],
        [0.1, 0.0],
        [0.1, 0.4],
        [0.3, 0.4],
        [0.3, 0.6],
        [-0.3, 0.6],
        [-0.3, 0.4],
        [-0.1, 0.4],
    ]);
    let soft = |shape: MeshShape| MeshShape {
        corner_radius: Some(0.06),
        ..shape
    };
    let can = |bottom: f32| MeshShape {
        profile: Some(vec![[0.1, bottom], [0.6, bottom], [0.6, 0.3], [0.1, 0.3]]),
        // More than half the height of the part, but not of the whole.
        corner_radius: Some(0.2),
        ..shape("lathe")
    };
    let part = |half: [f32; 3], position: [f32; 3], mirror: Vec<MirrorAxis>| MeshShape {
        half_extents: Some(half),
        position,
        mirror,
        ..shape("box")
    };
    let x = || vec![MirrorAxis::X];
    let mut turned = part([0.3, 0.2, 0.25], [-0.25, 0.0, 0.0], x());
    turned.rotation_deg = [0.0, 90.0, 0.0];
    let mut scaled = part([0.125, 0.2, 0.3], [-0.25, 0.0, 0.0], x());
    scaled.scale = [-2.0, 1.0, 1.0];
    let mut whole_scaled = slab();
    whole_scaled.half_extents = Some([0.25, 0.2, 0.3]);
    whole_scaled.scale = [2.0, 1.0, 1.0];
    let lifted = |shape: MeshShape, height: f32| MeshShape {
        height: Some(height),
        position: [0.0, height / 2.0, 0.0],
        mirror: vec![MirrorAxis::Y],
        ..shape
    };
    let on_x = |shape: MeshShape| MeshShape {
        mirror: x(),
        ..shape
    };
    let on_y = |shape: MeshShape| MeshShape {
        mirror: vec![MirrorAxis::Y],
        ..shape
    };
    let every = vec![MirrorAxis::X, MirrorAxis::Y, MirrorAxis::Z];
    vec![
        (
            "half a box",
            part([0.25, 0.2, 0.3], [0.25, 0.0, 0.0], x()),
            slab(),
        ),
        (
            "an eighth",
            part([0.25, 0.1, 0.15], [0.25, -0.1, 0.15], every),
            slab(),
        ),
        ("a turned box", turned, slab()),
        ("a scaled box", scaled, whole_scaled),
        ("a cylinder", lifted(drum(), 0.4), drum()),
        ("an extrude on its cap", lifted(bracket(), 0.2), bracket()),
        ("an extrude on a wall", on_x(tee(0.0)), whole_tee.clone()),
        ("one with corners", on_x(soft(tee(0.0))), soft(whole_tee)),
        ("a lathe", on_y(can(0.0)), can(-0.3)),
    ]
}

#[test]
fn a_part_with_rounded_edges_mirrors_into_the_whole() {
    for (name, part, whole) in parts_and_wholes() {
        let radii: &[f32] = if name == "a lathe" {
            &[0.0]
        } else {
            &[0.05, 9.0]
        };
        for &edge_radius in radii {
            for edge_segments in [1, 3] {
                let rounded = |shape: &MeshShape| MeshShape {
                    edge_radius,
                    edge_segments,
                    ..shape.clone()
                };
                let pieces = build_shape(&rounded(&part)).unwrap();
                assert_eq!(pieces.len(), 1, "{name} is one solid");
                let (joined, whole) = (&pieces[0], built(&rounded(&whole)));
                assert_closed(joined);
                assert_upright(name, joined);
                let (got, want) = (stretch(joined), stretch(&whole));
                assert!(
                    got.0 > want.0 - 1e-3 && got.1 < want.1 + 1e-3,
                    "{name}: {got:?}, not {want:?}"
                );
                let (got, want) = (volume(joined), volume(&whole));
                assert!((got / want - 1.0).abs() < 1e-3, "{name}: {got}, not {want}");
                let (got, want) = (bounds(joined), bounds(&whole));
                for k in 0..3 {
                    assert!((got.0[k] - want.0[k]).abs() < 1e-5, "{name}: {got:?}");
                    assert!((got.1[k] - want.1[k]).abs() < 1e-5, "{name}: {got:?}");
                }
            }
        }
    }
}

#[test]
fn only_the_copy_on_the_mirror_plane_keeps_sharp_edges() {
    let block = MeshShape {
        half_extents: Some([0.25; 3]),
        edge_radius: 0.05,
        ..shape("box")
    };
    let alone = volume(&built(&block));
    let mut double = block.clone();
    double.half_extents = Some([0.5, 0.25, 0.25]);
    let double = volume(&built(&double));
    // The copy on the plane is the first, or the last.
    for (start, step) in [(0.25, 1.0), (2.25, -1.0)] {
        let row = MeshShape {
            position: [start, 0.0, 0.0],
            repeat: vec![MeshRepeat {
                count: 3,
                step: [step, 0.0, 0.0],
                ..Default::default()
            }],
            mirror: vec![MirrorAxis::X],
            ..block.clone()
        };
        let pieces = build_shape(&row).unwrap();
        assert_eq!(pieces.len(), 5);
        for piece in &pieces {
            assert_closed(piece);
            let joined = bounds(piece).0[0] < 0.0 && bounds(piece).1[0] > 0.0;
            let want = if joined { double } else { alone };
            assert!((volume(piece) - want).abs() < 1e-5, "{}", volume(piece));
        }
    }
    // An edge on the plane is not a face.
    let mut touching = MeshShape {
        rotation_deg: [0.0, 45.0, 0.0],
        position: [0.25 * core::f32::consts::SQRT_2, 0.0, 0.0],
        ..block
    };
    let plain = built(&touching);
    touching.mirror = vec![MirrorAxis::X];
    assert_eq!(build_shape(&touching).unwrap()[0], plain);
}

#[test]
fn a_shape_clear_of_the_mirror_plane_gains_a_separate_image() {
    let mut lamp = shape("box");
    lamp.position = [2.0, 0.0, 3.0];
    lamp.mirror = alloc::vec![MirrorAxis::X, MirrorAxis::Z];
    let pieces = build_shape(&lamp).unwrap();
    assert_eq!(pieces.len(), 4);
    assert!(pieces.iter().all(|p| (volume(p) - 1.0).abs() < 1e-4));
    let (min, max) = bounds(&join_pieces(pieces).unwrap());
    assert_eq!((min, max), ([-2.5, -0.5, -3.5], [2.5, 0.5, 3.5]));
}

#[test]
fn an_outline_the_generators_cannot_skin_is_refused() {
    for generator in ["extrude", "lathe", "sweep"] {
        let mut bad = shape(generator);
        assert!(refused(&bad).contains("needs a `profile`"), "{generator}");
        bad.profile = Some(square(1.0)[..2].to_vec());
        assert!(refused(&bad).contains("at least 3 points"), "{generator}");
    }
    let mut flat = shape("lathe");
    flat.profile = Some(alloc::vec![[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]);
    assert!(refused(&flat).contains("encloses nothing"));
    flat.profile = Some(square(1.0));
    flat.segments = Some(u32::MAX);
    flat.profile = Some(alloc::vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]);
    assert!(refused(&flat).contains("u16 limit"));
}

#[test]
fn a_crossed_outline_is_refused_wherever_it_is_given() {
    let crossed = alloc::vec![[1.0, -1.0], [3.0, 1.0], [3.0, -1.0], [1.0, 1.0]];
    for generator in ["extrude", "lathe", "sweep", "loft"] {
        let mut bad = shape(generator);
        bad.path = alloc::vec![[0.0; 3], [0.0, 0.0, 1.0]];
        bad.sections = alloc::vec![LoftSection::default(); 2];
        bad.sections[1].z = 1.0;
        bad.profile = Some(crossed.clone());
        assert!(refused(&bad).contains("crosses itself"), "{generator}");
    }
}

#[test]
fn a_swept_outline_faces_left_of_travel_and_up() {
    // Off center, so its bounds tell which way X and Y point.
    let mut beam = shape("sweep");
    beam.profile = Some(alloc::vec![[1.0, 2.0], [3.0, 2.0], [3.0, 5.0], [1.0, 5.0]]);
    for (to, min, max) in [
        ([0.0, 0.0, 1.0], [1.0, 2.0, 0.0], [3.0, 5.0, 1.0]),
        ([1.0, 0.0, 0.0], [0.0, 2.0, -3.0], [1.0, 5.0, -1.0]),
        ([0.0, 1.0, 0.0], [-3.0, 0.0, 2.0], [-1.0, 1.0, 5.0]),
    ] {
        beam.path = alloc::vec![[0.0; 3], to];
        let (low, high) = bounds(&build_shape(&beam).unwrap()[0]);
        for k in 0..3 {
            assert!((low[k] - min[k]).abs() < 1e-5, "{to:?}: {low:?}");
            assert!((high[k] - max[k]).abs() < 1e-5, "{to:?}: {high:?}");
        }
    }
}
