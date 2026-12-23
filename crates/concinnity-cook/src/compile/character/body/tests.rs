use std::collections::{HashMap, HashSet};

use concinnity_core::math::SaturatingFrom;
use concinnity_core::math::vec3::{cross, dot, length, sub};
use concinnity_engine::simulation::animation::skeleton::Skeleton;

use super::*;

fn humanoid() -> SkinnedBody {
    SkinnedBody {
        rig: "humanoid".to_string(),
        ..SkinnedBody::default()
    }
}

fn joint(name: &str, parent: i32, translation: [f32; 3]) -> SkeletonJoint {
    SkeletonJoint {
        name: name.to_string(),
        parent,
        translation,
        ..SkeletonJoint::default()
    }
}

// Two bones, end to end along Y.
fn two_bones() -> Vec<SkeletonJoint> {
    vec![
        joint("low", -1, [0.0; 3]),
        joint("high", 0, [0.0, 0.5, 0.0]),
    ]
}

fn limb() -> BodyShape {
    BodyShape {
        joints: vec!["low".to_string(), "high".to_string()],
        points: vec![[0.0; 3], [0.0, 1.0, 0.0]],
        radii: vec![0.1],
        ..BodyShape::default()
    }
}

fn of(shapes: Vec<BodyShape>) -> SkinnedBody {
    SkinnedBody {
        parts: vec![BodyPart {
            detail: Some(0.03),
            shapes,
            ..BodyPart::default()
        }],
        ..SkinnedBody::default()
    }
}

fn named(name: &str) -> BodyPart {
    BodyPart {
        name: name.to_string(),
        shapes: vec![limb()],
        ..BodyPart::default()
    }
}

fn error(body: &SkinnedBody, own: &[SkeletonJoint]) -> String {
    check(body, own).expect_err("the body is refused")
}

// Every edge is shared by two triangles that run along it in opposite ways.
fn is_closed(mesh: &ImportedSkinnedMesh) -> bool {
    let mut edges: HashMap<(u16, u16), i32> = HashMap::new();
    for t in mesh.indices.as_chunks::<3>().0 {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    edges.values().all(|sum| *sum == 0)
}

#[test]
fn the_humanoid_is_closed_and_faces_outward() {
    let mesh = build(&humanoid(), &[]).unwrap();
    assert!(is_closed(&mesh));
    let mut facing_in = 0;
    for t in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| &mesh.vertices[usize::from(i)]);
        let face = cross(sub(b.pos, a.pos), sub(c.pos, a.pos));
        let normal = a.normal.unwrap();
        assert!((length(normal) - 1.0).abs() < 1e-3);
        facing_in += usize::from(dot(face, normal) < 0.0);
    }
    // A few slivers sit in the creases between fingers.
    let faces = mesh.indices.len() / 3;
    assert!(facing_in * 1000 < faces, "{facing_in} of {faces} face in");
}

#[test]
fn the_humanoid_stands_on_the_ground_at_its_height() {
    for height in [1.8, 0.05] {
        let body = SkinnedBody {
            height,
            ..humanoid()
        };
        let mesh = build(&body, &[]).unwrap();
        let ys = || mesh.vertices.iter().map(|v| v.pos[1]);
        let (low, high) = (ys().fold(f32::MAX, f32::min), ys().fold(f32::MIN, f32::max));
        assert!(low.abs() < 0.01 * height, "stands at {low}");
        assert!((high - height).abs() < 0.02 * height, "is {high} tall");
        let skeleton = Skeleton::from_joint_defs(&mesh.skeleton);
        let hips = skeleton.bind_position(skeleton.joint_index("hips").unwrap());
        assert!((hips[1] - 0.95 * height / 1.8).abs() < 1e-4);
    }
}

#[test]
fn the_humanoid_has_the_joints_of_the_builtin_schema() {
    let ours = skeleton(&humanoid(), &[]).unwrap();
    let parent = |j: &SkeletonJoint| {
        usize::try_from(j.parent).map_or(String::new(), |p| ours[p].name.clone())
    };
    let ours: HashMap<_, _> = ours.iter().map(|j| (j.name.clone(), parent(j))).collect();
    let schema = crate::compile::character::builtin_schema::humanoid();
    let mut known = 0;
    for wanted in &schema.joints {
        match ours.get(&wanted.name) {
            Some(parent) => {
                assert_eq!(*parent, wanted.parent, "parent of {}", wanted.name);
                known += 1;
            }
            None => assert!(wanted.optional, "{} is missing", wanted.name),
        }
    }
    assert_eq!(known, ours.len());
}

#[test]
fn weights_add_up_and_every_joint_that_should_move_skin_does() {
    let mesh = build(&humanoid(), &[]).unwrap();
    let mut used = HashSet::new();
    for v in &mesh.vertices {
        assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        for (joint, weight) in v.joints.iter().zip(v.weights) {
            assert!(weight >= 0.0);
            if weight > 0.0 {
                used.insert(mesh.skeleton[*joint as usize].name.as_str());
            }
        }
    }
    let idle: Vec<_> = mesh
        .skeleton
        .iter()
        .map(|j| j.name.as_str())
        .filter(|name| !used.contains(name))
        .collect();
    assert_eq!(idle, ["root"]);
}

#[test]
fn both_sides_of_the_humanoid_match() {
    let mesh = build(&humanoid(), &[]).unwrap();
    let key = |p: [f32; 3]| p.map(|v| i32::saturating_from((v * 500.0).round()));
    let near: HashSet<_> = mesh.vertices.iter().map(|v| key(v.pos)).collect();
    for v in &mesh.vertices {
        let [x, y, z] = key([-v.pos[0], v.pos[1], v.pos[2]]);
        let found = (-1..=1)
            .any(|i| (-1..=1).any(|j| (-1..=1).any(|k| near.contains(&[x + i, y + j, z + k]))));
        assert!(found, "nothing mirrors {:?}", v.pos);
    }
}

#[test]
fn a_limb_hands_over_from_joint_to_joint() {
    let mesh = build(&of(vec![limb()]), &two_bones()).unwrap();
    let share = |v: &SkinnedVertexData, joint: u32| -> f32 {
        let bound = v.joints.iter().zip(v.weights);
        bound.filter(|(j, _)| **j == joint).map(|(_, w)| w).sum()
    };
    for v in &mesh.vertices {
        let high = share(v, 1);
        match v.pos[1] {
            y if y < 0.39 => assert_eq!(high, 0.0, "at {y}"),
            y if y > 0.61 => assert_eq!(high, 1.0, "at {y}"),
            y => assert!((high - (y - 0.4) / 0.2).abs() < 0.15, "{high} at {y}"),
        }
        // The surface is a radius from the bone.
        if (0.1..0.9).contains(&v.pos[1]) {
            assert!((v.pos[0].hypot(v.pos[2]) - 0.1).abs() < 1e-3);
        }
    }
}

#[test]
fn a_vertex_keeps_its_four_strongest_joints() {
    let (joints, weights) = binding::strongest(&[0.05, 0.3, 0.1, 0.25, 0.2, 0.1]);
    assert_eq!(joints[..3], [1, 3, 4]);
    assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    // Level with the fifth, the fourth has faded out.
    assert_eq!(weights[3], 0.0);
}

#[test]
fn blending_fills_the_gap_between_two_shapes() {
    let ball = |x: f32| BodyShape {
        joints: vec!["low".to_string()],
        points: vec![[x, 0.0, 0.0]],
        radii: vec![0.1],
        ..BodyShape::default()
    };
    let waist = |blend: f32| {
        let mut body = of(vec![ball(-0.09), ball(0.09)]);
        body.parts[0].blend = Some(blend);
        let mesh = build(&body, &two_bones()).unwrap();
        assert!(is_closed(&mesh));
        let middle = mesh.vertices.iter().filter(|v| v.pos[0].abs() < 0.016);
        middle.map(|v| v.pos[1]).fold(0.0, f32::max)
    };
    assert!(waist(0.08) > waist(0.0) + 0.01);
}

#[test]
fn a_mirrored_shape_rides_the_other_sides_joints() {
    let own = [
        joint("root", -1, [0.0; 3]),
        joint("arm_l", 0, [0.5, 0.0, 0.0]),
        joint("arm_r", 0, [-0.5, 0.0, 0.0]),
    ];
    let shape = BodyShape {
        joints: vec!["arm_l".to_string()],
        points: vec![[0.5, 0.0, 0.0]],
        radii: vec![0.1],
        mirror: true,
        ..BodyShape::default()
    };
    let mesh = build(&of(vec![shape]), &own).unwrap();
    for v in &mesh.vertices {
        assert_eq!(v.joints[0], if v.pos[0] > 0.0 { 1 } else { 2 });
    }
    assert!(mesh.vertices.iter().any(|v| v.pos[0] < 0.0));
}

#[test]
fn a_part_of_the_rigs_is_changed_by_name_and_any_other_is_added() {
    let hat = BodyPart {
        name: "hat".to_string(),
        color: Some([1.0, 0.0, 0.0]),
        shapes: vec![BodyShape {
            joints: vec!["head".to_string()],
            points: vec![[0.0, 1.8, 0.0]],
            radii: vec![0.1],
            ..BodyShape::default()
        }],
        ..BodyPart::default()
    };
    let top = BodyPart {
        name: "top".to_string(),
        color: Some([0.0, 1.0, 0.0]),
        ..BodyPart::default()
    };
    let plain = build(&humanoid(), &[]).unwrap();
    let body = SkinnedBody {
        parts: vec![top, hat],
        ..humanoid()
    };
    let dressed = build(&body, &[]).unwrap();
    // The recolored top keeps its shape.
    let of_color = |color: [f32; 3]| dressed.vertices.iter().filter(|v| v.color == color).count();
    assert!(of_color([0.0, 1.0, 0.0]) > 1000);
    assert_eq!(
        dressed.vertices.len(),
        plain.vertices.len() + of_color([1.0, 0.0, 0.0])
    );
}

#[test]
fn girth_leaves_the_head_alone() {
    let radius = |girth: f32, name: &str| {
        let parts = rig::parts(&SkinnedBody {
            girth,
            ..humanoid()
        })
        .unwrap();
        let part = parts.iter().find(|p| p.name == name).unwrap();
        part.shapes[0].radii[0]
    };
    assert_eq!(radius(1.5, "head"), radius(1.0, "head"));
    assert!((radius(1.5, "top") - 1.5 * radius(1.0, "top")).abs() < 1e-5);
}

#[test]
fn a_body_is_refused_with_the_reason() {
    let own = two_bones();
    let with = |change: fn(&mut BodyShape)| {
        let mut shape = limb();
        change(&mut shape);
        error(&of(vec![shape]), &own)
    };
    assert!(with(|s| s.joints[1] = "tail".into()).contains("'tail', which is not in the skeleton"));
    assert!(with(|s| s.joints.reverse()).contains("which is not its parent"));
    assert!(with(|s| s.joints.clear()).contains("`joints` is empty"));
    assert!(with(|s| s.points.clear()).contains("`points` is empty"));
    assert!(with(|s| s.radii = vec![0.1; 3]).contains("`radii` has 3 entries for 2 points"));
    assert!(with(|s| s.radii = vec![0.0]).contains("above 0"));

    let with = |change: fn(&mut SkinnedBody)| {
        let mut body = of(vec![limb()]);
        change(&mut body);
        error(&body, &own)
    };
    assert!(with(|b| b.parts[0].detail = Some(0.0)).contains("`detail` must be above 0"));
    assert!(with(|b| b.parts[0].blend = Some(-1.0)).contains("`blend` must be 0 or more"));
    assert!(with(|b| b.parts[0].shapes.clear()).contains("it has no `shapes`"));
    assert!(with(|b| b.parts.clear()).contains("it has no `parts`"));
    assert!(with(|b| b.height = 0.0).contains("`height` must be 0.05 or more"));
    assert!(with(|b| b.height = 0.02).contains("`height` must be 0.05 or more"));
    assert!(with(|b| b.parts = vec![named("hat"), named("hat")]).contains("named 'hat'"));
    assert!(with(|b| b.girth = 3.0).contains("`girth` must be from 0.6 to 1.8"));
    assert!(with(|b| b.rig = "horse".into()).contains("unknown rig 'horse'"));
    assert!(with(|b| b.rig = "humanoid".into()).contains("brings its own skeleton"));
    assert!(error(&of(vec![limb()]), &[]).contains("needs a `rig`"));
}

#[test]
fn a_joint_before_its_parent_is_refused() {
    for parent in [1, 2, 7] {
        let mut own = two_bones();
        own[1].parent = parent;
        let got = error(&of(vec![limb()]), &own);
        assert!(got.contains("`skeleton[1]` ('high') has parent"), "{got}");
        assert!(build(&of(vec![limb()]), &own).is_err());
    }
}

#[test]
fn a_body_the_grid_or_the_indices_cannot_hold_is_an_error() {
    let own = two_bones();
    let with = |detail: f32, radius: f32| {
        let mut shape = limb();
        shape.radii = vec![radius];
        // Between the lines of the coarsest grid.
        shape.points.iter_mut().for_each(|p| p[0] = 0.1);
        let mut body = of(vec![shape]);
        body.parts[0].detail = Some(detail);
        build(&body, &own).err().expect("the build fails")
    };
    assert!(with(0.0005, 0.1).contains("`detail` is too small"));
    assert!(with(0.004, 0.3).contains("more than 65,536 vertices"));
    assert!(with(0.3, 0.001).contains("thinner than its `detail`"));
}
