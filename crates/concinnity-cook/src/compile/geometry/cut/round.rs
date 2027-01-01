// Rounds the rims cuts leave, by subtracting a ring that follows each. Only
// those in a flat face can have a round, and one whose ring would leave a flaw
// stays sharp.

use std::collections::{BTreeMap, BTreeSet};

use boolmesh::Vec3;
use boolmesh::prelude::OpType;

use super::fit::fit;
use super::rim::{Why, crossings, cuts, rims, trace};
use super::ring::{BACK, Ring, solid};
use super::surface::{Round, Surface};
use super::{Mesh, combine, volume};

// A face that looks the wrong way shows once it is this high, as a share of the
// round.
const VISIBLE: f64 = 0.02;
// How much more than its ring a subtraction may take, as a share of the ring and
// of the whole mesh. More means it went wrong.
const RING_SLACK: f64 = 0.05;
const MESH_SLACK: f64 = 1e-9;
// The share of the radius asked for from which a round counts as full. Closer
// than that, a warning would show the same number twice.
const FULL: f64 = 0.99;

// How the rims of one cut came out.
#[derive(Debug, Clone, Default)]
pub(super) struct Counts {
    pub rims: usize,
    pub sharp: BTreeMap<Why, usize>,
    // The sizes that are smaller than asked for: how many, and the least.
    pub smaller: usize,
    pub least: f64,
    // Whether it has an edge with another cut.
    pub crossed: bool,
}

impl Counts {
    pub(super) fn rounded(&self) -> usize {
        self.rims - self.sharp.values().sum::<usize>()
    }

    // Adds a rim with a round of some size, or why it has none.
    fn add(&mut self, made: Result<f64, Why>, asked: f64) {
        self.rims += 1;
        match made {
            Err(why) => *self.sharp.entry(why).or_default() += 1,
            Ok(size) if size < asked * FULL => {
                let least = if self.smaller == 0 { size } else { self.least };
                self.least = least.min(size);
                self.smaller += 1;
            }
            Ok(_) => {}
        }
    }
}

// The counts for each cut.
pub(super) type Tally = BTreeMap<usize, Counts>;

// `mesh` with the rims of its cuts rounded. `rounds` holds the round of each
// cutter, in the order of their marks.
pub(super) fn round(mesh: &Mesh, rounds: &[Round], tally: &mut Tally) -> Mesh {
    let surface = Surface::new(mesh, rounds);
    let loops = trace(&surface);
    let low = mesh.ps.iter().copied().fold(Vec3::INFINITY, Vec3::min);
    let high = mesh.ps.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
    let extent = low.distance(high);

    for cut in crossings(&surface, extent) {
        tally.entry(cut).or_default().crossed = true;
    }
    let mut count = |cuts: &BTreeSet<usize>, made: Result<f64, Why>| {
        for &cut in cuts {
            let asked = rounds.iter().find(|round| round.cut == cut);
            let asked = asked.map_or(0.0, |round| round.radius);
            tally.entry(cut).or_default().add(made, asked);
        }
    };
    let mut ready = Vec::new();
    for ring in &loops {
        let asking = cuts(&surface, ring);
        if asking.is_empty() {
            continue;
        }
        match rims(&surface, ring) {
            Err(why) => count(&asking, Err(why)),
            Ok(parts) => {
                for rim in parts {
                    match fit(&surface, &rim, extent) {
                        Err(why) => count(&rim.cuts, Err(why)),
                        Ok(fit) => ready.push(Ring::new(rim, fit)),
                    }
                }
            }
        }
    }
    subtract_all(mesh, ready, |ring, made| count(&ring.cuts, made))
}

// `mesh` less every ring that leaves no flaw. `done` hears how each came out.
fn subtract_all(
    mesh: &Mesh,
    mut waiting: Vec<Ring>,
    mut done: impl FnMut(&Ring, Result<f64, Why>),
) -> Mesh {
    let mut left = mesh.clone();
    while !waiting.is_empty() {
        // Rings that don't touch are subtracted together, which is faster.
        let (mut group, mut rest): (Vec<Ring>, Vec<Ring>) = (Vec::new(), Vec::new());
        for ring in waiting {
            let free = !group.iter().any(|other| other.touches(&ring));
            if free { &mut group } else { &mut rest }.push(ring);
        }
        waiting = rest;
        if let Some(less) = subtract(&left, &group) {
            left = less;
            for ring in &group {
                done(ring, Ok(ring.size));
            }
            continue;
        }
        for ring in &group {
            let less = subtract(&left, std::slice::from_ref(ring));
            done(ring, less.as_ref().map(|_| ring.size).ok_or(Why::Failed));
            left = less.unwrap_or(left);
        }
    }
    left
}

// `mesh` less `rings`, or `None` when that leaves a flaw.
fn subtract(mesh: &Mesh, rings: &[Ring]) -> Option<Mesh> {
    let cutter = solid(rings)?;
    let less = combine(mesh, &cutter, OpType::Subtract).ok()??;
    let (before, most) = (volume(mesh), volume(&cutter));
    let taken = before - volume(&less);
    let slack = before * MESH_SLACK;
    if !(-slack..=most * (1.0 + RING_SLACK) + slack).contains(&taken) || !less.is_manifold() {
        return None;
    }
    // Every corner counts: the library can merge faces of different parts.
    let uncovered = less.vals.iter().any(|corner| corner.mark() == BACK);
    let size = rings.iter().map(|r| r.size).fold(f64::MAX, f64::min);
    let flaws = |mesh: &Mesh| {
        let faces = 0..mesh.hs.len() / 3;
        let away = faces
            .clone()
            .filter(|&f| looks_away(mesh, f, VISIBLE * size));
        [
            away.count(),
            faces.filter(|&f| mixes(mesh, f)).count(),
            parts(mesh),
        ]
    };
    let worse = flaws(&less)
        .into_iter()
        .zip(flaws(mesh))
        .any(|(a, b)| a > b);
    (!uncovered && !worse).then_some(less)
}

// Whether a face at least `height` high looks away from its shading.
fn looks_away(mesh: &Mesh, face: usize, height: f64) -> bool {
    let [a, b, c] = [0, 1, 2].map(|k| mesh.ps[mesh.hs[face * 3 + k].tail]);
    let normal: Vec3 = (0..3).map(|k| mesh.vals[face * 3 + k].normal()).sum();
    let across = (b - a).cross(c - a);
    let longest = a.distance(b).max(b.distance(c)).max(c.distance(a));
    across.dot(normal) < 0.0 && across.length() > height * longest
}

// Whether a face has corners of different cuts, which stretches its texture. The
// library can leave one when it joins thin faces.
fn mixes(mesh: &Mesh, face: usize) -> bool {
    let [a, b, c] = [0, 1, 2].map(|k| mesh.vals[face * 3 + k].mark());
    a != b || b != c
}

// The number of separate shells.
fn parts(mesh: &Mesh) -> usize {
    let mut seen = vec![false; mesh.hs.len() / 3];
    let mut count = 0;
    for first in 0..seen.len() {
        if std::mem::replace(&mut seen[first], true) {
            continue;
        }
        count += 1;
        let mut todo = vec![first];
        while let Some(face) = todo.pop() {
            for k in 0..3 {
                let other = mesh.hs[face * 3 + k].pair / 3;
                if !std::mem::replace(&mut seen[other], true) {
                    todo.push(other);
                }
            }
        }
    }
    count
}
