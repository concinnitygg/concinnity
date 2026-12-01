//! The size classes a platform that cannot index textures one by one (WebGPU)
//! keeps a world's textures in: one texture array per class, each a square
//! edge in [`CLASS_EDGES`] in one of two encodings, full mip chains. The cook
//! reshapes every texture to a class for such a platform; its backend finds a
//! texture's array from the cooked image's format and size.

use super::texture::{TextureFormat, TextureImage};

/// The square edges, in texels, a class texture takes, smallest first.
pub const CLASS_EDGES: [u32; 3] = [512, 1024, 2048];

/// How many classes there are: every edge in each encoding. Mirrored by
/// `POOL_CLASSES` in `main_resources.hlsl`.
pub const POOL_CLASSES: usize = CLASS_EDGES.len() * 2;

/// The edge a texture whose longest edge is `longest` takes: the smallest
/// class that holds it whole, the largest when none does, and no larger than
/// the largest class at or below `max_size` where one is set (`0` sets none),
/// though never below the smallest class.
pub fn class_edge(longest: u32, max_size: u32) -> u32 {
    let edge = CLASS_EDGES
        .iter()
        .copied()
        .find(|&edge| edge >= longest)
        .unwrap_or(CLASS_EDGES[CLASS_EDGES.len() - 1]);
    if max_size == 0 {
        return edge;
    }
    let cap = CLASS_EDGES
        .iter()
        .copied()
        .rev()
        .find(|&edge| edge <= max_size)
        .unwrap_or(CLASS_EDGES[0]);
    edge.min(cap)
}

/// The class `image` sits in, or `None` when it is not a class texture: square,
/// at a class edge, BC7 or RGBA8, with its whole mip chain.
pub fn class_of(image: &TextureImage) -> Option<usize> {
    let base = image.mips.first()?;
    let size = CLASS_EDGES.iter().position(|&edge| edge == base.width)?;
    let encoding = match image.format {
        TextureFormat::Bc7 => 0,
        TextureFormat::Rgba8 => 1,
        TextureFormat::Bc1 | TextureFormat::Bc3 | TextureFormat::Bc5 => return None,
    };
    let full_chain = base.width.ilog2() as usize + 1;
    (base.height == base.width && image.mips.len() == full_chain)
        .then_some(encoding * CLASS_EDGES.len() + size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bake::texture::TextureMip;
    use alloc::vec;
    use alloc::vec::Vec;

    fn image(format: TextureFormat, edge: u32, mips: usize) -> TextureImage {
        TextureImage {
            format,
            mips: (0..mips)
                .map(|level| TextureMip {
                    width: (edge >> level).max(1),
                    height: (edge >> level).max(1),
                    data: Vec::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn a_texture_takes_the_smallest_class_that_holds_it() {
        assert_eq!(class_edge(64, 0), 512);
        assert_eq!(class_edge(512, 0), 512);
        assert_eq!(class_edge(513, 0), 1024);
        assert_eq!(class_edge(2048, 0), 2048);
        assert_eq!(class_edge(8192, 0), 2048, "past the largest, the largest");
    }

    #[test]
    fn a_size_cap_lowers_the_class_but_never_below_the_smallest() {
        assert_eq!(class_edge(4096, 1024), 1024);
        assert_eq!(class_edge(4096, 1000), 512, "the class at or below the cap");
        assert_eq!(class_edge(4096, 64), 512);
        assert_eq!(class_edge(256, 2048), 512, "a cap never raises the class");
    }

    #[test]
    fn every_class_has_one_index() {
        let mut seen = Vec::new();
        for format in [TextureFormat::Bc7, TextureFormat::Rgba8] {
            for edge in CLASS_EDGES {
                let full = edge.ilog2() as usize + 1;
                seen.push(class_of(&image(format, edge, full)).expect("a class texture"));
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..POOL_CLASSES).collect::<Vec<_>>());
    }

    #[test]
    fn what_is_not_a_class_texture_has_none() {
        assert_eq!(class_of(&image(TextureFormat::Bc7, 256, 9)), None, "edge");
        assert_eq!(
            class_of(&image(TextureFormat::Bc5, 512, 10)),
            None,
            "format"
        );
        assert_eq!(class_of(&image(TextureFormat::Bc7, 512, 1)), None, "chain");
        let mut wide = image(TextureFormat::Rgba8, 512, 10);
        wide.mips[0].height = 256;
        assert_eq!(class_of(&wide), None, "square");
        assert_eq!(
            class_of(&TextureImage {
                format: TextureFormat::Bc7,
                mips: vec![]
            }),
            None
        );
    }

    #[test]
    fn the_class_count_matches_the_shader() {
        use crate::render::shader::consts;
        let src = crate::render::shader::embedded::MAIN_RESOURCES;
        assert_eq!(consts::uint(src, "POOL_CLASSES"), POOL_CLASSES);
    }
}
