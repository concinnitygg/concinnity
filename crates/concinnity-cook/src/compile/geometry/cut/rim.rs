// The rims cuts leave: the loops of edges where a cut breaks the mesh's own
// surface, and which of them can have a round.

use std::collections::BTreeSet;

use boolmesh::Vec3;

use super::Attributes;
use super::surface::{SAME, Surface, next, runs_on};

// Edges shorter than this share of the radius, and of the mean edge, are what
// is left between two cuts that touch. They are passed over.
const SHORT: f64 = 0.02;
const SHORT_OF_MEAN: f64 = 0.1;
// Edges and faces up to this share of the mesh are rounding where two cuts touch.
const NOISE: f64 = 2e-5;
// The angles between the faces beside a rim, in radians, that a round fits
// between.
const TURNS: std::ops::Range<f64> = 0.69..2.45;
// The least cosine between two edges in a row, square to the rim, that a round
// can follow.
const SHARPEST: f64 = -0.9;
// How much less a round may reach down one side of a cut than down the next, as
// a share. In a slanted cut they differ.
const EVEN: f64 = 0.8;
// How square to the edge of the mesh an opening's sides have to be, as a cosine.
const SQUARE: f64 = 0.9999;

// Why a rim stays sharp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Why {
    Curved,
    Crosses,
    Meets,
    Slanted,
    Pointed,
    Crowded,
    Failed,
}

// A straight stretch of a rim. On either side of it lies a face: the mesh's
// first, and then the cut's.
#[derive(Debug)]
pub(super) struct Edge {
    // Its half edges on the mesh's own side. A point on it can split it.
    pub ids: Vec<usize>,
    pub ends: [Vec3; 2],
    // What the two faces carry at each end.
    pub sides: [[Attributes; 2]; 2],
    // Square to the edge along each face, away from the rim.
    pub into: [Vec3; 2],
}

impl Edge {
    fn new(surface: &Surface<'_>, id: usize) -> Self {
        let pair = surface.pair(id);
        let ends = surface.ends(id);
        let along = (ends[1] - ends[0]).normalize_or_zero();
        let at = |edge: usize| *surface.at(edge);
        Self {
            ids: vec![id],
            ends,
            sides: [[at(id), at(next(pair))], [at(next(id)), at(pair)]],
            into: [at(id).face().cross(along), at(pair).face().cross(-along)],
        }
    }

    pub(super) fn length(&self) -> f64 {
        self.ends[0].distance(self.ends[1])
    }

    pub(super) fn along(&self) -> Vec3 {
        (self.ends[1] - self.ends[0]).normalize_or_zero()
    }

    // The angle the surface turns through at the rim.
    fn turn(&self) -> f64 {
        let [mesh, cut] = self.sides[0];
        mesh.face().angle_between(cut.face())
    }
}

// A point of a rim, and how the round's foot on each face moves away from it as
// the round grows.
#[derive(Debug, Clone, Copy)]
pub(super) struct Node {
    pub point: Vec3,
    pub ways: [Vec3; 2],
    pub turn: f64,
}

// A rim in one plane.
pub(super) struct Rim {
    pub edges: Vec<Edge>,
    // One before each edge, and one after the last of an open rim.
    pub nodes: Vec<Node>,
    // Whether it runs all the way around. Otherwise it ends at an edge of the
    // mesh, square to it.
    pub closed: bool,
    // The region of the mesh's surface it lies in.
    pub place: usize,
    pub radius: f64,
    pub steps: usize,
    // The cuts that made it and ask for a round.
    pub cuts: BTreeSet<usize>,
}

// Every loop of half edges on the mesh's own faces along its cuts.
pub(super) fn trace(surface: &Surface<'_>) -> Vec<Vec<usize>> {
    let mut seen = vec![false; surface.edges()];
    let mut loops = Vec::new();
    for first in 0..surface.edges() {
        let (mut edge, mut ring) = (first, Vec::new());
        while !seen[edge] && surface.is_rim(edge) {
            seen[edge] = true;
            ring.push(edge);
            edge = next(edge);
            for _ in 0..surface.edges() {
                if surface.mark(surface.pair(edge)) != 0 {
                    break;
                }
                edge = next(surface.pair(edge));
            }
        }
        if !ring.is_empty() {
            loops.push(ring);
        }
    }
    loops
}

// The cuts along a loop that ask for a round. A wall that two cuts share is marked
// as the first one's, and only further on as the later one's.
pub(super) fn cuts(surface: &Surface<'_>, ring: &[usize]) -> BTreeSet<usize> {
    let sharing = |wall: usize| {
        let borders = surface.region(surface.place(wall)).borders.iter();
        borders.filter(move |&&edge| surface.mark(edge) > surface.mark(wall))
    };
    ring.iter()
        .map(|&edge| surface.pair(edge))
        .flat_map(|wall| sharing(wall).copied().chain([wall]))
        .filter_map(|edge| surface.round(edge))
        .filter(|round| round.radius > 0.0)
        .map(|round| round.cut)
        .collect()
}

// The cuts that ask for a round and have an edge with another cut, or with a copy
// of themselves. Those stay sharp. `extent` is the size of the mesh.
pub(super) fn crossings(surface: &Surface<'_>, extent: f64) -> BTreeSet<usize> {
    let least = NOISE * extent;
    let crosses = |edge: usize| {
        let pair = surface.pair(edge);
        let [ours, theirs] = [edge, pair].map(|edge| surface.mark(edge));
        theirs > 0
            && ours != theirs
            && !surface.runs_on(edge)
            && surface.is_convex(edge)
            && surface.is_larger(edge, least)
            && surface.is_larger(pair, least)
    };
    (0..surface.edges())
        .filter(|&edge| crosses(edge))
        .filter_map(|edge| surface.round(edge))
        .filter(|round| round.radius > 0.0)
        .map(|round| round.cut)
        .collect()
}

// The parts of a loop to be rounded: all of it, or the front and back of an
// opening through the mesh's edge.
pub(super) fn rims(surface: &Surface<'_>, ring: &[usize]) -> Result<Vec<Rim>, Why> {
    let flat = |&edge: &usize| surface.region(surface.place(edge)).flat;
    if !ring.iter().any(flat) {
        return Err(Why::Curved);
    }
    if !ring.iter().all(flat) {
        return Err(Why::Crosses);
    }
    let place = |i: usize| surface.place(ring[i]);
    let Some(start) = (1..ring.len()).find(|&i| place(i) != place(i - 1)) else {
        return Ok(vec![rim(surface, ring, true)?]);
    };
    let mut turned = ring.to_vec();
    turned.rotate_left(start);
    let parts: Vec<&[usize]> = turned
        .chunk_by(|&a, &b| surface.place(a) == surface.place(b))
        .collect();
    let [a, b, c, d] = parts[..] else {
        return Err(Why::Crosses);
    };
    [[a, b, c, d], [b, c, d, a]]
        .into_iter()
        .find(|parts| is_opening(surface, parts))
        .map_or(Err(Why::Crosses), |[front, _, back, _]| {
            [front, back]
                .into_iter()
                .map(|part| rim(surface, part, false))
                .collect()
        })
}

// Whether a loop goes around the front of an opening, straight through the
// mesh's edge to the back, around that and straight to the front again. One
// deeper than it is long is a groove, and its straight parts are its rims.
fn is_opening(surface: &Surface<'_>, parts: &[&[usize]; 4]) -> bool {
    let normal = parts.map(|part| surface.region(surface.place(part[0])).normal);
    let sides = parts.map(|part| -> Vec<Vec3> {
        let side = |&id: &usize| surface.ends(id)[1] - surface.ends(id)[0];
        part.iter().map(side).collect()
    });
    let length = |k: usize| sides[k].iter().map(|side| side.length()).sum::<f64>();
    let straight = |k: usize| sides[k].iter().sum::<Vec3>().length() >= length(k) * SAME;
    // The edge of the mesh lies square across both ends of the front and back.
    let square = |k: usize| {
        let [first, last] =
            [sides[k][0], sides[k][sides[k].len() - 1]].map(Vec3::normalize_or_zero);
        first.dot(normal[(k + 3) % 4]) <= -SQUARE && last.dot(normal[k + 1]) >= SQUARE
    };
    normal[0].dot(normal[2]) <= -SAME
        && straight(1)
        && straight(3)
        && [0, 2].into_iter().all(|k| !straight(k) && square(k))
        && length(1).max(length(3)) < length(0).min(length(2))
}

// One edge for each side of a rim. Points on a side can split it, and short edges
// are passed over.
fn sides(surface: &Surface<'_>, ids: &[usize], closed: bool, radius: f64) -> Vec<Edge> {
    let mut edges: Vec<Edge> = ids.iter().map(|&id| Edge::new(surface, id)).collect();
    let mean = edges.iter().map(Edge::length).sum::<f64>() / edges.len() as f64;
    let short = (SHORT * radius).min(SHORT_OF_MEAN * mean);
    let wall = |edge: &Edge| surface.place(surface.pair(edge.ids[0]));
    let goes_on = |edge: &Edge, after: &Edge| {
        wall(edge) == wall(after) && edge.along().dot(after.along()) >= SAME
    };
    let starts = |i: usize| {
        let before = &edges[(i + edges.len() - 1) % edges.len()];
        edges[i].length() >= short && !(closed && goes_on(before, &edges[i]))
    };
    let start = (0..edges.len()).find(|&i| starts(i)).unwrap_or(0);
    edges.rotate_left(start);
    if !closed {
        edges.truncate(edges.len() - start);
    }
    edges.dedup_by(|after, edge| {
        let same = goes_on(edge, after);
        if same {
            (edge.ends[1], edge.sides[1]) = (after.ends[1], after.sides[1]);
        }
        let joins = same || after.length() < short;
        if joins {
            edge.ids.append(&mut after.ids);
        }
        joins
    });
    edges
}

// A rim with these half edges, all in one region.
fn rim(surface: &Surface<'_>, ids: &[usize], closed: bool) -> Result<Rim, Why> {
    let (radius, steps) = ids
        .iter()
        .filter_map(|&id| surface.round(surface.pair(id)))
        .fold((f64::MAX, 1), |(radius, steps), round| {
            (round.radius.min(radius), round.steps.max(steps))
        });
    let edges = sides(surface, ids, closed, radius);
    if edges.len() < if closed { 3 } else { 1 } {
        return Err(Why::Crowded);
    }
    if edges.iter().any(|edge| !TURNS.contains(&edge.turn())) {
        return Err(Why::Slanted);
    }
    let count = edges.len();
    let pairs = (0..count).map(|i| (&edges[(i + count - 1) % count], &edges[i]));
    let mut nodes = Vec::with_capacity(count + 1);
    for (before, after) in pairs.skip(usize::from(!closed)) {
        let joined = before.sides[1][1].mark() == after.sides[0][1].mark()
            || runs_on(&before.sides[1][1], &after.sides[0][1]);
        if !joined {
            return Err(Why::Meets);
        }
        nodes.push(node(before, after)?);
    }
    if radius <= 0.0 {
        return Err(Why::Meets);
    }
    if !closed {
        let end = |edge: &Edge, end: usize| Node {
            point: edge.ends[end],
            ways: edge.into,
            turn: edge.turn(),
        };
        nodes.insert(0, end(&edges[0], 0));
        nodes.push(end(&edges[count - 1], 1));
    }
    Ok(Rim {
        edges,
        nodes,
        closed,
        place: surface.place(ids[0]),
        radius,
        steps,
        cuts: cuts(surface, ids),
    })
}

// The node between two edges. Its feet stay on the lines beside both of them.
fn node(before: &Edge, after: &Edge) -> Result<Node, Why> {
    let [a, b] = [before.into[0], after.into[0]];
    if a.dot(b) < SHARPEST {
        return Err(Why::Pointed);
    }
    let [c, d] = [before.into[1], after.into[1]];
    let faces = [before.sides[1][1].face(), after.sides[0][1].face()];
    let down = if faces[0].dot(faces[1]) >= SAME {
        (c + d).normalize_or_zero()
    } else {
        // Where two sides of the cut meet.
        let crease = faces[0].cross(faces[1]).normalize_or_zero();
        let crease = crease * (c + d).dot(crease).signum();
        let steep = [c, d].map(|into| into.dot(crease));
        let (least, most) = (steep[0].min(steep[1]), steep[0].max(steep[1]));
        if least < (EVEN * most).max(TURNS.start.sin()) {
            return Err(Why::Slanted);
        }
        // Deep enough on both, and deeper than asked for on one.
        crease / least
    };
    Ok(Node {
        point: before.ends[1].midpoint(after.ends[0]),
        ways: [(a + b) / (1.0 + a.dot(b)), down],
        turn: f64::midpoint(before.turn(), after.turn()),
    })
}
