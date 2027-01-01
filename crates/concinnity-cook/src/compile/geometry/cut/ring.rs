// The thin ring that cuts a round: a closed solid that follows a rim, with the
// round on its inner side and the rest of it out in the open.

use std::collections::{BTreeSet, HashMap};

use boolmesh::Vec3;

use super::fit::Fit;
use super::rim::{Edge, Node, Rim};
use super::{Attributes, Mesh, closed_mesh};

// The marks of a ring's faces: the round, and the side out in the open, which
// never belongs in the result.
const ROUND: f64 = -1.0;
pub(super) const BACK: i32 = -2;
// How far the ring stands out from the rim, as a share of the round.
const STAND: f64 = 0.3;
// How far the round runs on past the surfaces, so it surely cuts through, as a
// share of its size. At an opening's ends, the whole ring does.
const PAST: f64 = 0.05;

type Triangle = ([Vec3; 3], [Attributes; 3]);

pub(super) struct Ring {
    pub size: f64,
    // The cuts it rounds a rim of.
    pub cuts: BTreeSet<usize>,
    low: Vec3,
    high: Vec3,
    triangles: Vec<Triangle>,
}

// The ring at one node.
struct Profile {
    // From the mesh's surface to the cut's, and how far it runs on past them, as
    // a share of its first and last face.
    arc: Vec<Vec3>,
    past: [f64; 2],
    // The corner out in the open.
    top: Vec3,
}

impl Ring {
    pub(super) fn new(rim: Rim, fit: Fit) -> Self {
        let mut profiles: Vec<Profile> = rim
            .nodes
            .iter()
            .map(|node| Profile::new(node, fit, &rim))
            .collect();
        if !rim.closed {
            let count = profiles.len();
            let by = PAST * fit.size;
            profiles[0].shift(rim.edges[0].along() * -by);
            profiles[count - 1].shift(rim.edges[rim.edges.len() - 1].along() * by);
        }
        let mut triangles = Vec::new();
        for (i, edge) in rim.edges.iter().enumerate() {
            let ends = [i, (i + 1) % rim.nodes.len()];
            stretch(
                edge,
                ends.map(|k| &rim.nodes[k]),
                ends.map(|k| &profiles[k]),
                fit.size,
                &mut triangles,
            );
        }
        if !rim.closed {
            let back = [Attributes::marked(f64::from(BACK)); 3];
            let (first, last) = (&profiles[0], &profiles[profiles.len() - 1]);
            for k in 1..first.arc.len() {
                triangles.push(([first.top, first.arc[k - 1], first.arc[k]], back));
                triangles.push(([last.top, last.arc[k], last.arc[k - 1]], back));
            }
        }
        let points = || triangles.iter().flat_map(|t| t.0);
        Self {
            size: fit.size,
            cuts: rim.cuts,
            low: points().fold(Vec3::INFINITY, Vec3::min),
            high: points().fold(Vec3::NEG_INFINITY, Vec3::max),
            triangles,
        }
    }

    pub(super) fn touches(&self, other: &Self) -> bool {
        self.low.cmple(other.high).all() && other.low.cmple(self.high).all()
    }
}

impl Profile {
    fn new(node: &Node, Fit { size, inside }: Fit, rim: &Rim) -> Self {
        let feet = node.ways.map(|way| way * size);
        let share = |angle: f64| (1.0 - angle.cos()) / (1.0 - node.turn.cos());
        let steps = rim.steps;
        // Tangent to both surfaces.
        let mut arc: Vec<Vec3> = (0..=steps)
            .map(|step| {
                let angle = node.turn * step as f64 / steps as f64;
                node.point + feet[0] * share(node.turn - angle) + feet[1] * share(angle)
            })
            .collect();
        let by = PAST * size.min(inside);
        let past = [[0, 1], [steps, steps - 1]]
            .map(|[end, inner]| by / arc[end].distance(arc[inner]).max(f64::MIN_POSITIVE));
        [arc[0], arc[steps]] = [
            arc[0].lerp(arc[1], -past[0]),
            arc[steps].lerp(arc[steps - 1], -past[1]),
        ];
        // Away from both surfaces, and never past the middle of the hole.
        let out = node.ways[0] + node.ways[1];
        let across = 1.0 + node.ways[0].normalize_or_zero().dot(node.ways[1]).max(0.0);
        Self {
            arc,
            past,
            top: node.point - out * (STAND * size).min(inside / across),
        }
    }

    fn shift(&mut self, by: Vec3) {
        for point in self.arc.iter_mut().chain([&mut self.top]) {
            *point += by;
        }
    }
}

// The ring's faces between two nodes.
fn stretch(
    edge: &Edge,
    nodes: [&Node; 2],
    profiles: [&Profile; 2],
    size: f64,
    triangles: &mut Vec<Triangle>,
) {
    let steps = profiles[0].arc.len() - 1;
    let mut quad = |points: [Vec3; 4], values: [Attributes; 4]| {
        for t in [[0, 1, 2], [2, 3, 0]] {
            triangles.push((t.map(|k| points[k]), t.map(|k| values[k])));
        }
    };
    for step in 0..steps {
        // The first half looks like the mesh's surface, the rest like the cut's.
        let side = usize::from(step >= steps.div_ceil(2));
        let values = [0, 1].map(|end| {
            let at = |step| carried(edge, end, side, nodes[end], size, [step, steps]);
            let [from, to] = [at(step), at(step + 1)];
            let on =
                |near: Attributes, far: Attributes, past: f64| near * (1.0 + past) + far * -past;
            let [first, last] = profiles[end].past;
            [
                if step == 0 { on(from, to, first) } else { from },
                if step + 1 == steps {
                    on(to, from, last)
                } else {
                    to
                },
            ]
        });
        let [a, b] = profiles.map(|p| &p.arc);
        quad(
            [a[step], b[step], b[step + 1], a[step + 1]],
            [values[0][0], values[1][0], values[1][1], values[0][1]],
        );
    }
    let [a, b] = profiles;
    let back = [Attributes::marked(f64::from(BACK)); 4];
    quad([a.arc[steps], b.arc[steps], b.top, a.top], back);
    quad([a.top, b.top, b.arc[0], a.arc[0]], back);
}

// What the round carries at the `end` of an edge and one of its steps: a normal
// between those of the two surfaces, and the texture of the one on `side`, as if
// the round were laid out flat on it up to the rim.
fn carried(
    edge: &Edge,
    end: usize,
    side: usize,
    node: &Node,
    size: f64,
    [step, steps]: [usize; 2],
) -> Attributes {
    let [from, to] = edge.sides[end].map(|at| at.normal());
    let angle = from.angle_between(to);
    let across = step as f64 / steps as f64;
    let normal = from * ((1.0 - across) * angle).sin() + to * (across * angle).sin();
    let turned = node.turn * if side == 0 { across } else { 1.0 - across };
    let away = size * (1.0 - turned / (node.turn * 0.5).tan()).max(0.0);
    edge.sides[end][side].moved(node.ways[side] * away, normal.normalize_or(from), ROUND)
}

// The solid several rings make, which must not touch each other.
pub(super) fn solid(rings: &[Ring]) -> Option<Mesh> {
    let mut places: HashMap<[u64; 3], usize> = HashMap::new();
    let (mut positions, mut corners, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for (points, attributes) in rings.iter().flat_map(|ring| &ring.triangles) {
        corners.extend(points.map(|p| {
            // Adding zero turns a negative zero positive.
            let p = (p + Vec3::ZERO).to_array();
            *places.entry(p.map(f64::to_bits)).or_insert_with(|| {
                positions.extend(p);
                positions.len() / 3 - 1
            })
        }));
        values.extend(attributes);
    }
    closed_mesh(&positions, &corners, &values)
}
