// Finds the one size of round that fits everywhere along a rim.

use boolmesh::Vec3;

use super::rim::{Edge, Rim, Why};
use super::surface::Surface;

// The share of the room that a round takes up to another rim, which has one of
// its own, and up to anything else.
const SHARED: f64 = 0.47;
const OWN: f64 = 0.9;
// The share of a hole's width that a ring takes from either side.
const ACROSS: f64 = 0.4;
// How near the ends of an edge its room is not looked at, as a share of the edge
// and of the radius. What lies there belongs to the edge beside it.
const MARGIN: f64 = 0.02;
// The least round, as a share of the size of the mesh.
const LEAST: f64 = 1e-5;
// How far from a rim to look, in radii.
const NEAR: f64 = 10.0;

// The size of a round, and the room its ring has inside the hole.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fit {
    pub size: f64,
    pub inside: f64,
}

// The largest round, up to the radius asked for, with room along the whole rim.
// `extent` is the size of the mesh.
pub(super) fn fit(surface: &Surface<'_>, rim: &Rim, extent: f64) -> Result<Fit, Why> {
    let radius = rim.radius.min(extent);
    let near = |edges: &[usize]| borders(surface, rim, radius * NEAR, edges);
    let ground = near(&surface.region(rim.place).borders);

    let (mut size, mut straight, mut inside) = (radius, f64::MAX, f64::MAX);
    for (i, edge) in rim.edges.iter().enumerate() {
        let ends = [i, (i + 1) % rim.nodes.len()].map(|k| rim.nodes[k]);
        let strip = |side: usize, sign: f64| Strip {
            edge,
            into: edge.into[side] * sign,
            ways: ends.map(|node| node.ways[side] * sign),
            margin: MARGIN * radius.min(edge.length()),
        };
        let (out, down) = (strip(0, 1.0), strip(1, 1.0));
        let wall = near(
            &surface
                .region(surface.place(surface.pair(edge.ids[0])))
                .borders,
        );
        let (bends, stops): (Vec<&Border>, Vec<&Border>) = wall.iter().partition(|b| b.runs_on);
        size = size.min(out.room(&ground, 1.0)).min(down.room(stops, 1.0));
        straight = straight.min(down.room(bends, 1.0));
        inside = inside.min(strip(0, -1.0).room(&ground, ACROSS));
    }
    if size > straight {
        return Err(Why::Curved);
    }
    if size < LEAST * extent {
        return Err(Why::Crowded);
    }
    Ok(Fit { size, inside })
}

// An edge where a surface ends.
struct Border {
    // Its half edge, on the mesh's own side where it is a rim.
    id: usize,
    ends: [Vec3; 2],
    // The share of the room up to it that a round can take.
    share: f64,
    // Whether the surface bends there, rather than breaks.
    runs_on: bool,
}

// The `edges` near a rim, as borders.
fn borders(surface: &Surface<'_>, rim: &Rim, reach: f64, edges: &[usize]) -> Vec<Border> {
    let points = || rim.nodes.iter().map(|node| node.point);
    let low = points().fold(Vec3::INFINITY, Vec3::min) - Vec3::splat(reach);
    let high = points().fold(Vec3::NEG_INFINITY, Vec3::max) + Vec3::splat(reach);
    let border = |&edge: &usize| {
        let ends = surface.ends(edge);
        let near = ends[0].min(ends[1]).cmple(high) & ends[0].max(ends[1]).cmpge(low);
        let pair = surface.pair(edge);
        let id = if surface.mark(edge) == 0 { edge } else { pair };
        let rounded = surface.is_rim(id)
            && surface
                .round(surface.pair(id))
                .is_some_and(|round| round.radius > 0.0);
        near.all().then(|| Border {
            id,
            ends,
            share: if rounded { SHARED } else { OWN },
            runs_on: surface.runs_on(edge),
        })
    };
    edges.iter().filter_map(border).collect()
}

// The ground a round covers on one side of an edge as it grows. It widens or
// narrows with the `ways` its two corners move.
struct Strip<'a> {
    edge: &'a Edge,
    into: Vec3,
    ways: [Vec3; 2],
    margin: f64,
}

impl Strip<'_> {
    // How large a round can be before the strip closes up or meets a border,
    // with a `share` of what it otherwise could.
    fn room<'b>(&self, borders: impl IntoIterator<Item = &'b Border>, share: f64) -> f64 {
        let along = self.edge.along();
        let closes = (self.ways[0] - self.ways[1]).dot(along);
        let most = if closes > 0.0 {
            OWN * share * self.edge.length() / closes
        } else {
            f64::MAX
        };
        let fastest = self.ways[0].dot(self.into).max(self.ways[1].dot(self.into));
        borders
            .into_iter()
            .filter(|border| !self.edge.ids.contains(&border.id))
            .filter_map(|border| Some(self.reached(border.ends)? * border.share * share))
            .map(|room| room / fastest)
            .fold(most, f64::min)
    }

    // How far from the edge the part of a line inside the strip starts.
    fn reached(&self, line: [Vec3; 2]) -> Option<f64> {
        let along = self.edge.along();
        let [start, end] = self.edge.ends;
        let inward = |way: Vec3, along: Vec3| {
            along
                .reject_from_normalized(way.normalize_or_zero())
                .normalize_or_zero()
        };
        let sides = [
            (start, inward(self.ways[0], along), self.margin),
            (end, inward(self.ways[1], -along), self.margin),
            (start, self.into, 0.0),
        ];
        let (mut from, mut to) = (0.0_f64, 1.0_f64);
        for (corner, inward, margin) in sides {
            let [a, b] = line.map(|p| (p - corner).dot(inward) - margin);
            if a < 0.0 && b < 0.0 {
                return None;
            }
            if a < 0.0 {
                from = from.max(a / (a - b));
            } else if b < 0.0 {
                to = to.min(a / (a - b));
            }
        }
        (from <= to).then(|| {
            [from, to]
                .map(|t| (line[0].lerp(line[1], t) - start).dot(self.into))
                .into_iter()
                .fold(f64::MAX, f64::min)
                .max(0.0)
        })
    }
}
