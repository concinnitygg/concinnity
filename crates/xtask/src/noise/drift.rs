// How far each part of a picture drifts over a run of frames.

use std::io;

use crate::image::Image;

// The side of the square blocks a frame is averaged over, in pixels. An edge
// anti-aliasing leaves crawling by a pixel barely moves a block's average; a
// blotch that comes and goes does.
const BLOCK: usize = 8;
// How many levels of 255 a block's brightness may vary by and still count as
// still.
const TOLERANCE: f32 = 2.0;
// What a block's drift is multiplied by in the map.
const MAP_GAIN: f32 = 12.0;
// Rec. 709's share of each channel in the brightness.
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// The least and most brightness each block has had over the frames added.
#[derive(Debug, Default)]
pub(super) struct Drift {
    size: (u32, u32),
    blocks: Vec<(f32, f32)>,
}

impl Drift {
    /// Add the next frame, which must be the size of the others.
    pub(super) fn add(&mut self, frame: &Image) -> io::Result<()> {
        let size = (frame.width, frame.height);
        if self.blocks.is_empty() {
            self.size = size;
        } else if self.size != size {
            return Err(io::Error::other("the frames are not all one size"));
        }
        let means = means(frame);
        if means.is_empty() {
            return Err(io::Error::other("the frames are too small to compare"));
        }
        if self.blocks.is_empty() {
            self.blocks = means.into_iter().map(|mean| (mean, mean)).collect();
        } else {
            for ((least, most), mean) in self.blocks.iter_mut().zip(means) {
                *least = least.min(mean);
                *most = most.max(mean);
            }
        }
        Ok(())
    }

    /// The share of blocks that drift, 0 to 1.
    pub(super) fn share(&self) -> f64 {
        let drifting = self.spans().filter(|span| *span > TOLERANCE).count();
        drifting as f64 / self.blocks.len().max(1) as f64
    }

    /// The furthest any block drifts, in levels of 255.
    pub(super) fn most(&self) -> f32 {
        self.spans().fold(0.0, f32::max)
    }

    /// How many blocks wide the picture is.
    pub(super) fn width(&self) -> usize {
        self.size.0 as usize / BLOCK
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a span is not negative, and its level is at most 255"
    )]
    /// How far each block drifts, as gray levels, a row of blocks at a time.
    pub(super) fn map(&self) -> Vec<u8> {
        self.spans()
            .map(|span| (span * MAP_GAIN).min(255.0) as u8)
            .collect()
    }

    fn spans(&self) -> impl Iterator<Item = f32> {
        self.blocks.iter().map(|(least, most)| most - least)
    }
}

// The mean brightness of each whole block of `frame`, a row of blocks at a
// time.
fn means(frame: &Image) -> Vec<f32> {
    let across = frame.width as usize / BLOCK;
    let rows: Vec<&[[u8; 3]]> = frame.rows().collect();
    let mut means = Vec::with_capacity(across * (rows.len() / BLOCK));
    for band in rows.as_chunks::<BLOCK>().0 {
        let mut sums = vec![0.0_f32; across];
        for row in band {
            for (sum, pixels) in sums.iter_mut().zip(row.as_chunks::<BLOCK>().0) {
                *sum += pixels.iter().copied().map(luma).sum::<f32>();
            }
        }
        means.extend(sums.iter().map(|sum| sum / (BLOCK * BLOCK) as f32));
    }
    means
}

fn luma(pixel: [u8; 3]) -> f32 {
    pixel
        .into_iter()
        .zip(LUMA)
        .map(|(level, share)| f32::from(level) * share)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;
    use concinnity_testing::fixtures::png;

    // A 16x8 frame, two blocks wide, with the pixels `lit` says brighter.
    fn frame(lit: impl Fn(usize, usize) -> bool) -> Image {
        let pixels: Vec<u8> = (0..16 * 8)
            .flat_map(|i| {
                let level = if lit(i % 16, i / 16) { 110 } else { 100 };
                [level, level, level, 255]
            })
            .collect();
        let dir = TempTree::new();
        Image::read(&dir.write("frame.png", png::rgba(16, 8, &pixels))).unwrap()
    }

    fn drift(frames: &[Image]) -> Drift {
        let mut drift = Drift::default();
        for frame in frames {
            drift.add(frame).unwrap();
        }
        drift
    }

    #[test]
    fn a_blotch_that_comes_and_goes_drifts_and_a_lone_crawling_pixel_does_not() {
        // The same first and last frame: only what lies between tells.
        let blotch = drift(&[
            frame(|_, _| false),
            frame(|x, _| x >= 8),
            frame(|_, _| false),
        ]);
        assert!((blotch.share() - 0.5).abs() < 1e-9);
        assert!((blotch.most() - 10.0).abs() < 1e-3);
        assert_eq!((blotch.width(), blotch.map()), (2, vec![0, 120]));

        let crawl = drift(&[
            frame(|x, y| (x, y) == (3, 3)),
            frame(|x, y| (x, y) == (4, 3)),
        ]);
        assert!(crawl.share() < 1e-9 && crawl.most() < 1.0, "{crawl:?}");
    }

    #[test]
    fn frames_of_another_size_and_ones_without_a_whole_block_are_refused() {
        let dir = TempTree::new();
        let small = dir.write("small.png", png::solid(4, 4, [80, 80, 80, 255]));
        let small = Image::read(&small).unwrap();
        assert!(Drift::default().add(&small).is_err());
        assert!(drift(&[frame(|_, _| false)]).add(&small).is_err());
    }
}
