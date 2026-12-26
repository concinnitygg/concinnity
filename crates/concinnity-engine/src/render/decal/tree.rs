//! Where every decal of a scene sits, as a loose octree over their bounding
//! spheres. A view walks only the nodes it can see that hold something large
//! enough to show, so its cost follows what is in sight rather than how many
//! decals the scene holds. Adding or removing one touches the nodes on its
//! path and allocates only when an array has to grow.

use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;

// "No node" and "no block".
const NONE: u32 = u32::MAX;
const ROOT: u32 = 0;
// Half the root's width in meters. A sphere centered outside it stays in the
// root, which every view tests.
const ROOT_HALF: f32 = 16_777_216.0;
// Levels below the root; the last one's nodes are a few centimeters wide.
const MAX_DEPTH: u32 = 30;
const BLOCK_LEN: usize = 16;
// A depth-first walk holds at most seven waiting siblings a level, and the
// eight children it last pushed.
const STACK_LEN: usize = 7 * MAX_DEPTH as usize + 8;

/// A sphere as its center and radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Sphere {
    pub center: [f32; 3],
    pub radius: f32,
}

#[derive(Clone, Copy)]
struct Entry {
    sphere: Sphere,
    id: u32,
}

const NO_ENTRY: Entry = Entry {
    sphere: Sphere {
        center: [0.0; 3],
        radius: 0.0,
    },
    id: NONE,
};

// Up to `BLOCK_LEN` of one node's entries. Only the first block of a node's
// chain is ever part full.
#[derive(Clone)]
struct Block {
    entries: [Entry; BLOCK_LEN],
    len: usize,
    next: u32,
    node: u32,
}

#[derive(Clone)]
struct Node {
    center: [f32; 3],
    half: f32,
    // At least the largest radius below this node.
    max_radius: f32,
    parent: u32,
    children: [u32; 8],
    blocks: u32,
    count: usize,
    depth: u32,
    // Whether entries that fit a child go to it.
    split: bool,
}

impl Node {
    fn new(center: [f32; 3], half: f32, parent: u32, depth: u32) -> Self {
        Self {
            center,
            half,
            max_radius: 0.0,
            parent,
            children: [NONE; 8],
            blocks: NONE,
            count: 0,
            depth,
            split: false,
        }
    }

    fn octant(&self, p: [f32; 3]) -> usize {
        (0..3).fold(0, |bits, axis| {
            bits | (usize::from(p[axis] >= self.center[axis]) << axis)
        })
    }

    fn is_unused(&self) -> bool {
        self.count == 0 && self.children.iter().all(|&c| c == NONE)
    }
}

// Where an id's entry is stored.
#[derive(Clone, Copy)]
struct Place {
    block: u32,
    index: usize,
}

const NOWHERE: Place = Place {
    block: NONE,
    index: 0,
};

/// What a walk asks of a node before it goes in: whether anything in the box
/// at `center`, `half` wide each way, can matter when the spheres centered in
/// it are no larger than `max_radius`.
pub(super) trait NodeTest {
    fn enters(&self, center: [f32; 3], half: f32, max_radius: f32) -> bool;
}

/// Bounding spheres by id.
pub(super) struct DecalTree {
    nodes: Vec<Node>,
    free_nodes: Vec<u32>,
    blocks: Vec<Block>,
    free_blocks: Vec<u32>,
    places: Vec<Place>,
}

impl DecalTree {
    pub(super) const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            blocks: Vec::new(),
            free_blocks: Vec::new(),
            places: Vec::new(),
        }
    }

    /// Drop every sphere, keeping the memory.
    pub(super) fn clear(&mut self) {
        self.nodes.clear();
        self.free_nodes.clear();
        self.blocks.clear();
        self.free_blocks.clear();
        self.places.fill(NOWHERE);
    }

    /// Add `id`, which the tree must not hold, at `sphere`.
    pub(super) fn insert(&mut self, id: u32, sphere: Sphere) {
        if self.nodes.is_empty() {
            self.nodes.push(Node::new([0.0; 3], ROOT_HALF, NONE, 0));
        }
        let slot = usize::saturating_from(id);
        if self.places.len() <= slot {
            self.places.resize(slot + 1, NOWHERE);
        }
        debug_assert!(self.places[slot].block == NONE, "id {id} is already placed");
        let mut node = self.add_below(ROOT, Entry { sphere, id });
        // Bounded by the depth: each round ends the split or goes a level down.
        for _ in 0..=MAX_DEPTH {
            let n = &self.nodes[node as usize];
            if n.split || n.count <= BLOCK_LEN || n.depth >= MAX_DEPTH {
                break;
            }
            node = self.split(node);
        }
    }

    /// Remove `id`; a no-op when the tree does not hold it.
    pub(super) fn remove(&mut self, id: u32) {
        let Some(place) = self.places.get_mut(usize::saturating_from(id)) else {
            return;
        };
        let Place { block, index } = core::mem::replace(place, NOWHERE);
        if block == NONE {
            return;
        }
        let node = self.blocks[block as usize].node;
        // The node's last entry, at the end of its first block, fills the gap.
        let first = self.nodes[node as usize].blocks;
        let head = &mut self.blocks[first as usize];
        head.len -= 1;
        let last = head.entries[head.len];
        let (emptied, next) = (head.len == 0, head.next);
        if last.id != id {
            self.blocks[block as usize].entries[index] = last;
            self.places[last.id as usize] = Place { block, index };
        }
        let n = &mut self.nodes[node as usize];
        n.count -= 1;
        if emptied {
            n.blocks = next;
            self.free_blocks.push(first);
        }
        self.release_unused(node);
    }

    /// Hand every sphere in a node `test` enters to `visit`, with its id. The
    /// root's own spheres are always visited.
    pub(super) fn walk(&self, test: &impl NodeTest, mut visit: impl FnMut(u32, Sphere)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [NONE; STACK_LEN];
        stack[0] = ROOT;
        let mut waiting = 1;
        // Each node is pushed once, by its parent.
        while waiting > 0 {
            waiting -= 1;
            let node = &self.nodes[stack[waiting] as usize];
            let mut at = node.blocks;
            while at != NONE {
                let block = &self.blocks[at as usize];
                for e in &block.entries[..block.len] {
                    visit(e.id, e.sphere);
                }
                at = block.next;
            }
            for &child in node.children.iter().filter(|&&c| c != NONE) {
                let c = &self.nodes[child as usize];
                if waiting < STACK_LEN && test.enters(c.center, c.half, c.max_radius) {
                    stack[waiting] = child;
                    waiting += 1;
                }
            }
        }
    }

    // Store `entry` in the deepest node at or below `from` it belongs in, and
    // return that node.
    fn add_below(&mut self, from: u32, entry: Entry) -> u32 {
        let Sphere { center, radius } = entry.sphere;
        let mut node = from;
        // Bounded by the depth: every step goes one level down.
        while self.nodes[node as usize].split {
            let n = &self.nodes[node as usize];
            // False for a sphere that is not finite, which stays in the root.
            let fits = radius <= n.half * 0.5
                && (0..3).all(|axis| (center[axis] - n.center[axis]).abs() <= n.half);
            if !fits {
                break;
            }
            node = self.child(node, n.octant(center));
            let c = &mut self.nodes[node as usize];
            c.max_radius = c.max_radius.max(radius);
        }
        self.append(node, entry);
        node
    }

    // The child of `node` in `octant`, made when it is missing.
    fn child(&mut self, node: u32, octant: usize) -> u32 {
        let n = &self.nodes[node as usize];
        if n.children[octant] != NONE {
            return n.children[octant];
        }
        let half = n.half * 0.5;
        let center = core::array::from_fn(|axis| {
            n.center[axis] + if octant >> axis & 1 == 1 { half } else { -half }
        });
        let made = Node::new(center, half, node, n.depth + 1);
        let id = if let Some(id) = self.free_nodes.pop() {
            self.nodes[id as usize] = made;
            id
        } else {
            self.nodes.push(made);
            u32::saturating_from(self.nodes.len() - 1)
        };
        self.nodes[node as usize].children[octant] = id;
        id
    }

    fn append(&mut self, node: u32, entry: Entry) {
        let first = self.nodes[node as usize].blocks;
        let full = first == NONE || self.blocks[first as usize].len == BLOCK_LEN;
        let block = if full {
            let made = Block {
                entries: [NO_ENTRY; BLOCK_LEN],
                len: 0,
                next: first,
                node,
            };
            let id = if let Some(id) = self.free_blocks.pop() {
                self.blocks[id as usize] = made;
                id
            } else {
                self.blocks.push(made);
                u32::saturating_from(self.blocks.len() - 1)
            };
            self.nodes[node as usize].blocks = id;
            id
        } else {
            first
        };
        let b = &mut self.blocks[block as usize];
        let index = b.len;
        b.entries[index] = entry;
        b.len += 1;
        self.places[entry.id as usize] = Place { block, index };
        self.nodes[node as usize].count += 1;
    }

    // Let `node` pass what fits on to its children, and return the child that
    // took everything, or `node` when none did.
    fn split(&mut self, node: u32) -> u32 {
        let n = &mut self.nodes[node as usize];
        n.split = true;
        let total = n.count;
        n.count = 0;
        let mut at = core::mem::replace(&mut n.blocks, NONE);
        // Bounded by the node's own chain, two blocks when it splits.
        while at != NONE {
            let block = self.blocks[at as usize].clone();
            self.free_blocks.push(at);
            for &entry in &block.entries[..block.len] {
                let into = self.add_below(node, entry);
                if self.nodes[into as usize].count == total {
                    return into;
                }
            }
            at = block.next;
        }
        node
    }

    // Free `node` and every ancestor left with nothing below it.
    fn release_unused(&mut self, mut node: u32) {
        // Bounded by the depth: every step goes one level up.
        while node != ROOT && self.nodes[node as usize].is_unused() {
            let parent = self.nodes[node as usize].parent;
            for child in &mut self.nodes[parent as usize].children {
                if *child == node {
                    *child = NONE;
                }
            }
            self.free_nodes.push(node);
            node = parent;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeSet;

    struct Everything;
    impl NodeTest for Everything {
        fn enters(&self, _: [f32; 3], _: f32, _: f32) -> bool {
            true
        }
    }

    // Enters the nodes whose spheres can reach the box `lo..hi`.
    struct Region([f32; 3], [f32; 3]);
    impl NodeTest for Region {
        fn enters(&self, center: [f32; 3], half: f32, max_radius: f32) -> bool {
            let reach = half + max_radius;
            (0..3).all(|i| center[i] + reach >= self.0[i] && center[i] - reach <= self.1[i])
        }
    }

    fn sphere(center: [f32; 3], radius: f32) -> Sphere {
        Sphere { center, radius }
    }

    fn ids(tree: &DecalTree, test: &impl NodeTest) -> BTreeSet<u32> {
        let mut seen = BTreeSet::new();
        tree.walk(test, |id, _| assert!(seen.insert(id), "{id} visited twice"));
        seen
    }

    // `n` spheres spread over a kilometer with sizes from 5 cm to 12 m.
    fn scattered(n: u32) -> Vec<Sphere> {
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 16_777_216.0
        };
        (0..n)
            .map(|_| {
                let center = [
                    next() * 1000.0 - 500.0,
                    next() * 20.0,
                    next() * 1000.0 - 500.0,
                ];
                sphere(center, 0.05 + next().powi(4) * 12.0)
            })
            .collect()
    }

    // The ids `region` finds in `tree`, which holds `spheres` by index, having
    // checked that no sphere reaching it is missing.
    fn assert_finds_all_reaching(
        tree: &DecalTree,
        spheres: &[Sphere],
        region: &Region,
    ) -> BTreeSet<u32> {
        let found = ids(tree, region);
        for (id, s) in (0..).zip(spheres) {
            let reaches = (0..3).all(|i| {
                s.center[i] + s.radius >= region.0[i] && s.center[i] - s.radius <= region.1[i]
            });
            assert!(!reaches || found.contains(&id), "missed {id} at {s:?}");
        }
        found
    }

    #[test]
    fn a_region_finds_every_sphere_reaching_it_and_skips_most_others() {
        let spheres = scattered(5_000);
        let mut tree = DecalTree::new();
        for (id, s) in (0..).zip(&spheres) {
            tree.insert(id, *s);
        }
        assert_eq!(ids(&tree, &Everything).len(), spheres.len());
        let region = Region([100.0, 0.0, 100.0], [140.0, 20.0, 140.0]);
        let found = assert_finds_all_reaching(&tree, &spheres, &region);
        assert!(found.len() < spheres.len() / 10, "{}", found.len());
    }

    // A large sphere is found through nodes that split while they held only
    // small ones.
    #[test]
    fn large_spheres_added_after_small_ones_are_found() {
        let mut spheres = scattered(5_000);
        spheres.sort_by(|a, b| a.radius.total_cmp(&b.radius));
        let mut tree = DecalTree::new();
        for (id, s) in (0..).zip(&spheres) {
            tree.insert(id, *s);
        }
        for k in 0..40 {
            let (x, z) = (k as f32 * 23.0 - 450.0, k as f32 * 16.1 - 315.0);
            let region = Region([x, 0.0, z], [x + 40.0, 20.0, z + 40.0]);
            assert_finds_all_reaching(&tree, &spheres, &region);
        }
    }

    // Removing leaves the others where they were, and once everything is gone
    // only the root is still in use, so a cycle of adds and removes across a
    // world does not grow the tree.
    #[test]
    fn removes_keep_the_rest_and_give_their_nodes_back() {
        let spheres = scattered(3_000);
        let mut tree = DecalTree::new();
        let mut sizes = Vec::new();
        for _ in 0..3 {
            for (id, s) in (0..).zip(&spheres) {
                tree.insert(id, *s);
            }
            for id in (0..3_000).step_by(2) {
                tree.remove(id);
            }
            let odd: BTreeSet<u32> = (1..3_000).step_by(2).collect();
            assert_eq!(ids(&tree, &Everything), odd);
            for id in (1..3_000).step_by(2) {
                tree.remove(id);
            }
            assert!(ids(&tree, &Everything).is_empty());
            assert_eq!(tree.free_nodes.len() + 1, tree.nodes.len());
            assert_eq!(tree.free_blocks.len(), tree.blocks.len());
            sizes.push((tree.nodes.len(), tree.blocks.len()));
        }
        assert!(sizes.windows(2).all(|w| w[0] == w[1]), "{sizes:?}");
        tree.remove(4);
        tree.remove(9_999);
    }

    // Spheres nothing can separate end in one node instead of splitting
    // forever, and ones the root cannot place are still visited.
    #[test]
    fn stacked_and_unplaceable_spheres_are_kept() {
        let mut tree = DecalTree::new();
        for id in 0..100 {
            tree.insert(id, sphere([3.0, 1.0, -2.0], 0.001));
        }
        tree.insert(100, sphere([1e30, 0.0, 0.0], 1.0));
        tree.insert(101, sphere([f32::NAN, 0.0, 0.0], 1.0));
        tree.insert(102, sphere([0.0; 3], 1e12));
        assert_eq!(ids(&tree, &Everything).len(), 103);
        assert!(tree.nodes.len() <= MAX_DEPTH as usize + 1);
        let elsewhere = ids(&tree, &Region([500.0; 3], [501.0; 3]));
        assert_eq!(elsewhere, BTreeSet::from([100, 101, 102]));
        for id in 0..103 {
            tree.remove(id);
        }
        assert!(ids(&tree, &Everything).is_empty());
    }

    #[test]
    fn a_cleared_tree_takes_the_same_ids_again() {
        let mut tree = DecalTree::new();
        tree.insert(5, sphere([1.0; 3], 1.0));
        tree.clear();
        assert!(ids(&tree, &Everything).is_empty());
        tree.insert(5, sphere([2.0; 3], 1.0));
        assert_eq!(ids(&tree, &Everything), BTreeSet::from([5]));
    }
}
