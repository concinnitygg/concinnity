//! What a planet world needs next: the ground patch moved under its focus once
//! that is headed off the current one's middle, or the whole simulated frame
//! moved to the camera once it strays too far from the origin.

use super::{
    GroundPatch, LocalFrame, PlanetFrame, PlanetShape, REBASE_DISTANCE, Rebase, ground_patch,
    needs_rebase,
};
use concinnity_core::math::narrow_f32;

/// Cells along each side of a ground patch.
pub const PATCH_CELLS: u32 = 128;

/// Half the width of a ground patch, in meters: one-meter cells.
pub const PATCH_HALF_WIDTH: f32 = 64.0;

// Cells along each side of the patch a frame moves with while the focus passes
// high over the ground: as fine as any, only too small to stand much on, so
// building it costs next to nothing.
const PASSING_CELLS: u32 = 8;

// How far from the ground patch's center the focus may be headed before a new
// patch is built there, in meters: well inside the patch's half width.
const FOLLOW_DISTANCE: f32 = PATCH_HALF_WIDTH * 0.375;

/// What a patch request is for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PatchPurpose {
    /// The focus is leaving the patch; same frame.
    Follow,
    /// The frame moves once the patch built in it arrives.
    Rebase {
        /// The frame the world moves to.
        frame: LocalFrame,
        /// The move into it.
        rebase: Rebase,
    },
}

/// A patch to build.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchPlan {
    /// What the patch is for.
    pub purpose: PatchPurpose,
    /// The frame it is built in.
    pub frame: LocalFrame,
    /// The local point it is centered on.
    pub around: [f32; 3],
    /// One-meter cells along each side.
    pub cells: u32,
}

/// Where a world's focus is going.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Heading {
    /// The local point it will be at while the next patch is in place.
    pub ahead: [f32; 3],
    /// Whether it passes over the ground too high and fast to need any.
    pub passing: bool,
}

/// What a world with its camera at local point `camera` and its focus on
/// `heading` needs next, if anything. `patch_center` is the middle of the
/// full-size patch it has.
pub fn next_patch(
    camera: [f32; 3],
    heading: Heading,
    frame: &PlanetFrame,
    patch_center: Option<[f32; 3]>,
) -> Option<PatchPlan> {
    if needs_rebase(camera, REBASE_DISTANCE) {
        let up = frame.shape.up_at(frame.frame.to_world(camera));
        let (next, rebase) = frame.frame.recentered(camera, up);
        return Some(PatchPlan {
            purpose: PatchPurpose::Rebase {
                frame: next,
                rebase,
            },
            frame: next,
            around: rebase.apply_point(heading.ahead),
            cells: if heading.passing {
                PASSING_CELLS
            } else {
                PATCH_CELLS
            },
        });
    }
    if heading.passing {
        return None;
    }
    let ahead = heading.ahead;
    let strayed = patch_center.is_none_or(|c| {
        let (dx, dz) = (ahead[0] - c[0], ahead[2] - c[2]);
        dx * dx + dz * dz > FOLLOW_DISTANCE * FOLLOW_DISTANCE
    });
    strayed.then(|| PatchPlan::follow(frame.frame, ahead))
}

impl PatchPlan {
    /// A full-size patch around local point `around` of the frame the world is
    /// in, `frame`.
    pub fn follow(frame: LocalFrame, around: [f32; 3]) -> Self {
        Self {
            purpose: PatchPurpose::Follow,
            frame,
            around,
            cells: PATCH_CELLS,
        }
    }
}

/// The ground patch of `cells` one-meter cells a side around local point
/// `around` of `frame`, or `None` where the ground cannot be built there (a
/// point off the planet).
pub fn build_patch(
    shape: &PlanetShape,
    frame: &LocalFrame,
    around: [f32; 3],
    cells: u32,
) -> Option<GroundPatch> {
    let half_width = narrow_f32(f64::from(cells) * 0.5);
    ground_patch(shape, frame, around, cells, half_width)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: PlanetShape = PlanetShape {
        center: [0.0, -50_000.0, 0.0],
        radius: 50_000.0,
        amplitude: 20.0,
        feature_size: 1_000.0,
        octaves: 4,
        seed: 1,
        continents: crate::environment::planet::Continents::NONE,
        edits: None,
    };

    fn frame() -> PlanetFrame {
        PlanetFrame {
            shape: SHAPE,
            frame: LocalFrame::AUTHORED,
        }
    }

    fn to(ahead: [f32; 3]) -> Heading {
        Heading {
            ahead,
            passing: false,
        }
    }

    #[test]
    fn a_camera_near_the_patch_middle_needs_nothing() {
        let camera = [5.0, 1.0, -3.0];
        assert_eq!(
            next_patch(camera, to(camera), &frame(), Some([0.0; 3])),
            None
        );
    }

    #[test]
    fn a_camera_off_the_patch_middle_moves_the_patch() {
        let camera = [30.0, 1.0, 0.0];
        let plan = next_patch(camera, to(camera), &frame(), Some([0.0; 3])).unwrap();
        assert_eq!(plan, PatchPlan::follow(LocalFrame::AUTHORED, camera));
        assert!(
            next_patch([0.0; 3], to([0.0; 3]), &frame(), None).is_some(),
            "no patch yet"
        );
    }

    // A focus headed off the middle gets its patch where it is going, wherever
    // the camera is, and one headed back to the middle keeps the patch it has.
    #[test]
    fn the_patch_is_built_where_the_focus_is_headed() {
        let (near, far) = ([5.0, 1.0, 0.0], [35.0, 1.0, 0.0]);
        let plan = next_patch(near, to(far), &frame(), Some([0.0; 3])).unwrap();
        assert_eq!(plan, PatchPlan::follow(LocalFrame::AUTHORED, far));
        assert_eq!(next_patch(far, to(near), &frame(), Some([0.0; 3])), None);
    }

    // Far enough out, the frame moves to the camera and the patch is built
    // where the focus is headed there.
    #[test]
    fn a_camera_far_from_the_origin_moves_the_frame() {
        let camera = [1_001.0, -9.0, 0.0];
        let ahead = [1_031.0, -9.0, 0.0];
        let plan = next_patch(camera, to(ahead), &frame(), Some([1_000.0, 0.0, 0.0])).unwrap();
        let PatchPurpose::Rebase {
            frame: next,
            rebase,
        } = plan.purpose
        else {
            panic!("expected a rebase, got {plan:?}");
        };
        assert_eq!(next, plan.frame);
        assert_eq!(plan.cells, PATCH_CELLS);
        let origin = rebase.apply_point(camera);
        assert!(origin.iter().all(|c| c.abs() < 1e-3), "{origin:?}");
        assert_eq!(rebase.apply_point(ahead), plan.around);
    }

    // Passing high over the ground, only the frame moves, with a small patch.
    #[test]
    fn a_passing_focus_moves_only_the_frame() {
        let passing = |ahead| Heading {
            ahead,
            passing: true,
        };
        let near = [500.0, 900.0, 0.0];
        assert_eq!(next_patch([0.0; 3], passing(near), &frame(), None), None);
        let far = [1_500.0, 900.0, 0.0];
        let plan = next_patch(far, passing(far), &frame(), None).unwrap();
        assert!(matches!(plan.purpose, PatchPurpose::Rebase { .. }));
        assert_eq!(plan.cells, PASSING_CELLS);
    }

    #[test]
    fn a_patch_is_built_around_the_point_asked_for() {
        for (cells, half) in [(PATCH_CELLS, PATCH_HALF_WIDTH), (PASSING_CELLS, 4.0)] {
            let around = [10.0, 0.0, -4.0];
            let patch = build_patch(&SHAPE, &LocalFrame::AUTHORED, around, cells).unwrap();
            assert_eq!(patch.center[0], 10.0);
            assert_eq!(patch.center[2], -4.0);
            assert_eq!(patch.grid.extent(), [half; 2]);
        }
    }
}
