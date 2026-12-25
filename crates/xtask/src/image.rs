// Reading a PNG and scoring how far apart two are.

use std::fs::File;
use std::io::{self, BufReader, BufWriter};
use std::path::Path;

// How many of a channel's 256 levels two pixels may differ by and still count
// as the same.
const TOLERANCE: u8 = 2;

/// An image's color, as 8-bit RGB. Alpha is dropped.
pub(crate) struct Image {
    pub(crate) width: u32,
    pub(crate) height: u32,
    rgb: Vec<[u8; 3]>,
}

impl Image {
    pub(crate) fn read(path: &Path) -> io::Result<Self> {
        Self::decode(path).map_err(|e| {
            io::Error::new(e.kind(), format!("could not read {}: {e}", path.display()))
        })
    }

    /// Its rows of 8-bit RGB pixels, top first.
    pub(crate) fn rows(&self) -> std::slice::ChunksExact<'_, [u8; 3]> {
        self.rgb.chunks_exact(self.width.max(1) as usize)
    }

    fn decode(path: &Path) -> io::Result<Self> {
        let mut decoder = png::Decoder::new(BufReader::new(File::open(path)?));
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info()?;
        let size = reader
            .output_buffer_size()
            .ok_or_else(|| io::Error::other("the image is too large"))?;
        let mut bytes = vec![0; size];
        let frame = reader.next_frame(&mut bytes)?;
        bytes.truncate(frame.buffer_size());
        let samples = frame.color_type.samples();
        let rgb = bytes
            .chunks_exact(samples)
            .map(|pixel| match *pixel {
                [r, g, b] | [r, g, b, _] => [r, g, b],
                [gray, ..] => [gray; 3],
                [] => [0; 3],
            })
            .collect();
        Ok(Self {
            width: frame.width,
            height: frame.height,
            rgb,
        })
    }
}

/// Write a `width` pixels wide image of 8-bit gray levels to `path`.
pub(crate) fn write_gray(path: &Path, width: usize, levels: &[u8]) -> io::Result<()> {
    let side = |pixels: usize| u32::try_from(pixels).map_err(io::Error::other);
    let (width, height) = (side(width)?, side(levels.len() / width.max(1))?);
    let mut encoder = png::Encoder::new(BufWriter::new(File::create(path)?), width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.write_header()?.write_image_data(levels)?;
    Ok(())
}

/// How far apart two images of one size are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Score {
    /// Root mean square difference over every channel, 0 to 1.
    pub(crate) rmse: f64,
    /// The share of pixels that differ by more than a rounding step, 0 to 1.
    pub(crate) changed: f64,
    /// The largest difference in any channel, in levels of 255.
    pub(crate) max: u8,
}

impl Score {
    /// Two images that are the same.
    pub(crate) const SAME: Self = Self {
        rmse: 0.0,
        changed: 0.0,
        max: 0,
    };

    /// The columns [`Self::row`] fills.
    pub(crate) const HEADER: &'static str = "    rmse  changed  max";

    pub(crate) fn row(&self) -> String {
        format!(
            "{:>8.5} {:>7.3}% {:>4}",
            self.rmse,
            self.changed * 100.0,
            self.max
        )
    }

    /// The score of two images, or why they have none.
    pub(crate) fn of(before: &Image, after: &Image) -> io::Result<Self> {
        if (before.width, before.height) != (after.width, after.height) {
            return Err(io::Error::other(format!(
                "sizes differ: {}x{} and {}x{}",
                before.width, before.height, after.width, after.height
            )));
        }
        let (mut squares, mut changed, mut max) = (0_u64, 0_u64, 0_u8);
        for (a, b) in before.rgb.iter().zip(&after.rgb) {
            let mut largest = 0;
            for (a, b) in a.iter().zip(b) {
                let apart = a.abs_diff(*b);
                squares += u64::from(apart) * u64::from(apart);
                largest = largest.max(apart);
            }
            changed += u64::from(largest > TOLERANCE);
            max = max.max(largest);
        }
        let pixels = before.rgb.len().max(1) as f64;
        Ok(Self {
            rmse: (squares as f64 / (pixels * 3.0)).sqrt() / 255.0,
            changed: changed as f64 / pixels,
            max,
        })
    }

    /// The score of the images at two paths.
    pub(crate) fn of_files(before: &Path, after: &Path) -> io::Result<Self> {
        Self::of(&Image::read(before)?, &Image::read(after)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;
    use concinnity_testing::fixtures::png;

    #[test]
    fn a_score_counts_pixels_past_the_tolerance_and_the_largest_difference() {
        let dir = TempTree::new();
        let flat = dir.write("flat.png", png::solid(2, 2, [100, 100, 100, 255]));
        let near = [
            100, 100, 100, 255, 102, 100, 100, 255, 100, 151, 100, 255, 100, 100, 100, 0,
        ];
        let near = dir.write("near.png", png::rgba(2, 2, &near));
        assert_eq!(Score::of_files(&flat, &flat).unwrap(), Score::SAME);
        let score = Score::of_files(&flat, &near).unwrap();
        assert_eq!((score.changed, score.max), (0.25, 51));
        let expected = (f64::from(2 * 2 + 51 * 51) / 12.0).sqrt() / 255.0;
        assert!((score.rmse - expected).abs() < 1e-12, "{score:?}");
    }

    #[test]
    fn gray_images_score_as_the_color_they_show_and_sizes_must_match() {
        let dir = TempTree::new();
        let gray = dir.write("gray.png", png::gray(1, 1, &[80]));
        let color = dir.write("color.png", png::solid(1, 1, [80, 80, 80, 255]));
        let wide = dir.write("wide.png", png::solid(2, 1, [80, 80, 80, 255]));
        assert_eq!(Score::of_files(&gray, &color).unwrap().max, 0);
        let refused = Score::of_files(&gray, &wide).unwrap_err().to_string();
        assert_eq!(refused, "sizes differ: 1x1 and 2x1");
    }
}
