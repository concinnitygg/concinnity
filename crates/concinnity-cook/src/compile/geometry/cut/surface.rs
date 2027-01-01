// The surface of a mesh with its cuts made: each face marked with the cut that
// made it, and the faces that lie in one plane gathered into regions.

use boolmesh::Vec3;

use super::{Attributes, Mesh};

// The cosine from which two directions count as one.
pub(super) const SAME: f64 = 0.99999;
// Faces that meet at more than this look like one surface when their normals
// agree within `SHADED`.
const BENT: f64 = 0.5;
const SHADED: f64 = 0.98;

// How the rims of one cutter are rounded; a radius of 0 keeps them sharp.
#[derive(Debug, Clone, Copy)]
pub(super) struct Round {
    // Which of the mesh's cuts it belongs to.
    pub cut: usize,
    pub radius: f64,
    pub steps: usize,
}

// Connected faces in one plane, all made by the mesh itself or all by cuts.
pub(super) struct Region {
    pub normal: Vec3,
    // Whether it is shaded flat too, rather than as part of a curve.
    pub flat: bool,
    // The half edges around it.
    pub borders: Vec<usize>,
}

// The half edge after `edge` around its face.
pub(super) fn next(edge: usize) -> usize {
    edge / 3 * 3 + (edge + 1) % 3
}

pub(super) struct Surface<'a> {
    mesh: &'a Mesh,
    // 0 on the mesh's own faces, one more than the cutter's place on the rest.
    marks: Vec<i32>,
    rounds: &'a [Round],
    regions: Vec<Region>,
    // The region of each face.
    places: Vec<usize>,
}

impl<'a> Surface<'a> {
    pub(super) fn new(mesh: &'a Mesh, rounds: &'a [Round]) -> Self {
        let marks: Vec<i32> = mesh.vals.iter().step_by(3).map(Attributes::mark).collect();
        let mut surface = Self {
            mesh,
            places: vec![usize::MAX; marks.len()],
            marks,
            rounds,
            regions: Vec::new(),
        };
        for face in 0..surface.places.len() {
            if surface.places[face] == usize::MAX {
                let region = surface.gather(face);
                surface.regions.push(region);
            }
        }
        surface
    }

    // The region around `first`, whose faces it takes.
    fn gather(&mut self, first: usize) -> Region {
        let place = self.regions.len();
        let normal = self.at(first * 3).face();
        let (mut flat, mut borders) = (true, Vec::new());
        let mut todo = vec![first];
        self.places[first] = place;
        while let Some(face) = todo.pop() {
            for edge in face * 3..face * 3 + 3 {
                flat &= self.at(edge).normal().dot(normal) >= SAME;
                let pair = self.pair(edge);
                let other = pair / 3;
                if self.places[other] == place {
                    continue;
                }
                let joins = (self.mark(edge) == 0) == (self.mark(pair) == 0)
                    && self.at(pair).face().dot(normal) >= SAME;
                if joins && self.places[other] == usize::MAX {
                    self.places[other] = place;
                    todo.push(other);
                } else {
                    borders.push(edge);
                }
            }
        }
        Region {
            normal,
            flat,
            borders,
        }
    }

    pub(super) fn edges(&self) -> usize {
        self.marks.len() * 3
    }

    pub(super) fn pair(&self, edge: usize) -> usize {
        self.mesh.hs[edge].pair
    }

    // Whether `edge` is on the mesh's own side of a rim.
    pub(super) fn is_rim(&self, edge: usize) -> bool {
        self.mark(edge) == 0 && self.mark(self.pair(edge)) > 0
    }

    pub(super) fn ends(&self, edge: usize) -> [Vec3; 2] {
        [self.mesh.hs[edge].tail, self.mesh.hs[edge].head].map(|i| self.mesh.ps[i])
    }

    pub(super) fn mark(&self, edge: usize) -> i32 {
        self.marks[edge / 3]
    }

    // What the surface carries at the start of `edge`.
    pub(super) fn at(&self, edge: usize) -> &Attributes {
        &self.mesh.vals[edge]
    }

    pub(super) fn place(&self, edge: usize) -> usize {
        self.places[edge / 3]
    }

    pub(super) fn region(&self, place: usize) -> &Region {
        &self.regions[place]
    }

    // The round of the cutter whose face `edge` is on, or `None` on the mesh's
    // own faces.
    pub(super) fn round(&self, edge: usize) -> Option<Round> {
        let place = usize::try_from(self.mark(edge) - 1).ok()?;
        self.rounds.get(place).copied()
    }

    // The way into the face of `edge`, square to it.
    fn into(&self, edge: usize) -> Vec3 {
        let [start, end] = self.ends(edge);
        self.at(edge).face().cross(end - start).normalize_or_zero()
    }

    // Whether the surface falls away on both sides of `edge`. Where cuts touch, it
    // can also fold flat onto itself.
    pub(super) fn is_convex(&self, edge: usize) -> bool {
        let (pair, face) = (self.pair(edge), self.at(edge).face());
        self.into(pair).dot(face) < 0.0 && self.at(pair).face().dot(face) > -SAME
    }

    // Whether `edge` is longer than `least`, and its face reaches further from it.
    pub(super) fn is_larger(&self, edge: usize, least: f64) -> bool {
        let ([start, end], into) = (self.ends(edge), self.into(edge));
        let borders = &self.region(self.place(edge)).borders;
        let reach = |&border: &usize| (self.ends(border)[0] - start).dot(into);
        start.distance(end) > least && borders.iter().any(|border| reach(border) > least)
    }

    // Whether the surface goes on past `edge` as a curve does.
    pub(super) fn runs_on(&self, edge: usize) -> bool {
        let pair = self.pair(edge);
        (self.mark(edge) == 0) == (self.mark(pair) == 0)
            && runs_on(self.at(edge), self.at(next(pair)))
    }
}

// Whether two faces that meet are parts of one flat or smoothly shaded surface.
pub(super) fn runs_on(a: &Attributes, b: &Attributes) -> bool {
    let along = a.face().dot(b.face());
    along >= SAME || (along >= BENT && a.normal().dot(b.normal()) >= SHADED)
}
