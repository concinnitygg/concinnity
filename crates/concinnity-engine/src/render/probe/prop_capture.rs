//! One frame's capture of the prop probe, laid out and ordered the same way by
//! every backend: the six faces share one color and one depth target, a tile
//! each. All six cull before the first draws, so one render pass can hold every
//! face, and the finished tiles are copied into the cube the convolution reads.

use crate::gfx::frustum::Frustum;
use crate::render::backend::error::RenderResult;
use crate::render::planar_reflection::PixelRect;
use crate::render::probe::bake::CAPTURE_FACES;
use crate::render::probe::capture::face_frustum;
use crate::render::probe::prop::PropProbeFrame;
use crate::render::uniforms::{FaceShading, ViewUniforms};
use concinnity_core::math::SaturatingFrom;

// Tiles per row and rows of the atlas.
const COLUMNS: u32 = 3;
const ROWS: u32 = 2;

const _: () = assert!((COLUMNS * ROWS) as usize == CAPTURE_FACES);

/// The target the six faces render into, a square tile each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropAtlas {
    face_size: u32,
}

impl PropAtlas {
    /// What the target clears to: transparent black, so a texel's alpha is the
    /// geometry's coverage and its readers add the sky behind it as it is when
    /// they read.
    pub const CLEAR: [f32; 4] = [0.0; 4];

    /// The atlas of six faces of `face_size` texels.
    pub const fn new(face_size: u32) -> Self {
        Self { face_size }
    }

    /// Width of the whole target in texels.
    pub const fn width(self) -> u32 {
        COLUMNS * self.face_size
    }

    /// Height of the whole target in texels.
    pub const fn height(self) -> u32 {
        ROWS * self.face_size
    }

    /// The texels face `face` renders into.
    pub fn tile(self, face: usize) -> PixelRect {
        debug_assert!(face < CAPTURE_FACES);
        let face = u32::saturating_from(face);
        PixelRect {
            x: (face % COLUMNS) * self.face_size,
            y: (face / COLUMNS) * self.face_size,
            width: self.face_size,
            height: self.face_size,
        }
    }
}

/// Where face `face` of frame slot `frame` sits in a ring holding every face
/// of each of the `frames` slots in flight.
pub const fn face_ring_index(face: usize, frames: usize, frame: usize) -> usize {
    face * frames + frame
}

/// One face of a capture.
#[derive(Clone, Copy)]
pub struct PropFace {
    /// The view volume its records are culled against.
    pub frustum: Frustum,
    /// The view block it draws through.
    pub view: ViewUniforms,
    /// The texels of the atlas it draws into.
    pub tile: PixelRect,
}

/// The six faces one frame captures, in cube-face order. A face's index is its
/// cull slot and its layer of the cube.
#[derive(Clone, Copy)]
pub struct PropFaces {
    /// Where every face looks out from.
    pub eye: [f32; 3],
    /// The cull records `[first, end)` left out of every face: the prop's own.
    pub exclude: [u32; 2],
    /// Each face.
    pub faces: [PropFace; CAPTURE_FACES],
}

impl PropProbeFrame {
    /// The faces this frame captures, shaded by `shading`.
    pub fn faces(&self, shading: &FaceShading) -> PropFaces {
        let eye = self.eye();
        let atlas = PropAtlas::new(self.plan().face_size());
        PropFaces {
            eye,
            exclude: self.records,
            faces: core::array::from_fn(|face| PropFace {
                frustum: face_frustum(eye, face, self.capture_distance),
                view: ViewUniforms::face(&shading.probe_face(eye, face))
                    .with_stand_ins(self.stand_ins()),
                tile: atlas.tile(face),
            }),
        }
    }
}

/// A backend's half of the `PropProbe` node: how it records each step.
/// [`Self::encode`] is the node, so no backend orders the steps itself.
pub trait PropProbePass {
    /// Cull the frame's records for every face, each into its own slot, and
    /// leave every slot's draws ready to execute.
    ///
    /// # Errors
    ///
    /// Returns an error if the culls cannot be recorded.
    fn cull_faces(&self, faces: &PropFaces) -> RenderResult<()>;

    /// Draw every face's slot into its tile of the atlas, in one render pass.
    ///
    /// # Errors
    ///
    /// Returns an error if the render pass cannot be recorded.
    fn draw_faces(&self, faces: &PropFaces) -> RenderResult<()>;

    /// Copy each face's tile into its layer of the capture cube.
    ///
    /// # Errors
    ///
    /// Returns an error if the copies cannot be recorded.
    fn copy_faces(&self, faces: &PropFaces) -> RenderResult<()>;

    /// Convolve the capture into the probe's cube, and leave that cube ready
    /// for the passes that sample it.
    ///
    /// # Errors
    ///
    /// Returns an error if the convolution cannot be recorded.
    fn convolve(&self) -> RenderResult<()>;

    /// Record the whole node for `faces`.
    ///
    /// # Errors
    ///
    /// Returns the first step's error.
    fn encode(&self, faces: &PropFaces) -> RenderResult<()> {
        self.cull_faces(faces)?;
        self.draw_faces(faces)?;
        self.copy_faces(faces)?;
        self.convolve()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every texel of the atlas belongs to exactly one face.
    #[test]
    fn the_tiles_cover_the_atlas_once() {
        let atlas = PropAtlas::new(4);
        let mut covered = [0u8; 12 * 8];
        assert_eq!((atlas.width(), atlas.height()), (12, 8));
        for face in 0..CAPTURE_FACES {
            let t = atlas.tile(face);
            for y in t.y..t.y + t.height {
                for x in t.x..t.x + t.width {
                    covered[(y * atlas.width() + x) as usize] += 1;
                }
            }
        }
        assert!(covered.iter().all(|&c| c == 1));
    }

    #[test]
    fn a_ring_gives_every_face_and_frame_its_own_entry() {
        let mut seen = [false; CAPTURE_FACES * 3];
        for face in 0..CAPTURE_FACES {
            for frame in 0..3 {
                assert!(!core::mem::replace(
                    &mut seen[face_ring_index(face, 3, frame)],
                    true
                ));
            }
        }
        assert!(seen.iter().all(|&s| s));
    }
}
