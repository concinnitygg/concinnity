//! One frame's mirror view of a reflector plane: the reflected camera, the
//! cull frustum narrowed to the plane's crop, the cluster grid binned over the
//! reflected view, and the view block the mirror render reads.

use crate::gfx::frustum::Frustum;
use crate::gfx::render_types::ClusterParams;
use crate::render::decal::{DecalSpan, DecalView};
use crate::render::light::cluster_range::ClusterReach;
use crate::render::planar_reflection::{
    PLANAR_CLIP_BIAS, PLANAR_CROP_MARGIN, PixelRect, PlanarFramePlan, PlanarMatrices,
    orient_plane_toward, planar_matrices,
};
use crate::render::uniforms::{FaceCamera, FaceShading, ProbeUniforms};
use crate::transform::{Mat4, mat4_inverse, mat4_mul};

/// The main camera every mirror view of a frame reflects, and the mirror
/// targets' size.
#[derive(Clone, Copy, Debug)]
pub struct MirrorFrame {
    view: Mat4,
    proj: Mat4,
    cam_pos: [f32; 3],
    view_distance: Option<f32>,
    width: u32,
    height: u32,
}

impl MirrorFrame {
    /// The frame seen through `view` and `view_proj`, whose (jittered)
    /// projection the mirror renders share so a reflection lines up with the
    /// reflective fragment's screen-space sample. Mirror targets are
    /// `width` x `height`.
    pub fn new(
        view: Mat4,
        view_proj: Mat4,
        cam_pos: [f32; 3],
        view_distance: Option<f32>,
        (width, height): (u32, u32),
    ) -> Self {
        Self {
            view,
            proj: mat4_mul(view_proj, mat4_inverse(view)),
            cam_pos,
            view_distance,
            width,
            height,
        }
    }
}

impl MirrorFrame {
    /// The views `plan` renders this frame across the reflector `planes`, each
    /// cropped to the target texels its reflectors cover, with its plane's slot.
    pub fn views<'a>(
        &'a self,
        planes: &'a [[f32; 4]],
        plan: &PlanarFramePlan,
    ) -> impl Iterator<Item = (usize, MirrorView)> + 'a {
        let crops = plan.crops(planes.len(), self.width, self.height, PLANAR_CROP_MARGIN);
        (0..crops.as_slice().len()).filter_map(move |i| {
            let (slot, crop) = *crops.as_slice().get(i)?;
            Some((slot, MirrorView::new(self, *planes.get(slot)?, crop)))
        })
    }
}

/// The camera reflected across one plane for one frame.
#[derive(Clone, Copy, Debug)]
pub struct MirrorView {
    /// The reflected view, oblique projection and eye.
    pub matrices: PlanarMatrices,
    /// The reflected view-projection narrowed to the plane's crop.
    pub crop_view_proj: Mat4,
    /// The reflected frustum narrowed to the plane's crop. The oblique clip
    /// rides the view-projection, so it also rejects geometry behind the
    /// reflector.
    pub frustum: Frustum,
}

impl MirrorView {
    /// The view of `frame` reflected across `plane`, oriented toward the
    /// camera so the oblique near-plane clip keeps the camera's side, and
    /// culled to `crop` of the mirror target.
    pub fn new(frame: &MirrorFrame, plane: [f32; 4], crop: PixelRect) -> Self {
        let oriented = orient_plane_toward(plane, frame.cam_pos);
        let matrices = planar_matrices(
            frame.view,
            frame.proj,
            frame.cam_pos,
            oriented,
            PLANAR_CLIP_BIAS,
        );
        let crop_view_proj =
            crop.crop_view_projection(matrices.view_proj, frame.width, frame.height);
        let frustum = Frustum::from_camera(crop_view_proj, frame.view_distance);
        Self {
            matrices,
            crop_view_proj,
            frustum,
        }
    }

    /// `base` (the main camera's cluster params) rebinned over the reflected
    /// view, reaching as far as `reach`'s lights, the reflection `probes` and
    /// the `decals` this mirror picked do. The mirror bins the same lights and
    /// probes the main camera does.
    pub fn cluster_params(
        &self,
        frame: &MirrorFrame,
        base: &ClusterParams,
        reach: &ClusterReach,
        probes: &[ProbeUniforms],
        decals: DecalSpan,
    ) -> ClusterParams {
        let range = reach.range(
            self.matrices.eye,
            base.z_near,
            probes,
            decals.reach,
            frame.view_distance,
        );
        base.with_decals(decals.first, decals.count)
            .with_camera(&self.matrices.cluster_camera(
                base.z_near,
                range,
                frame.width,
                frame.height,
            ))
    }

    /// The camera this mirror's decals are picked for.
    pub fn decal_view(&self, frame: &MirrorFrame) -> DecalView {
        DecalView {
            eye: self.matrices.eye,
            frustum: self.frustum,
            focal_px: 0.5 * frame.height as f32 * frame.proj[1][1].abs(),
        }
    }

    /// The face camera the mirror's view block is built from.
    pub fn face_camera(&self, shading: &FaceShading) -> FaceCamera {
        let m = &self.matrices;
        shading.camera(m.view_proj, m.view, m.eye)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::depth::camera_projection;
    use crate::transform::IDENTITY;

    fn frame(cam_pos: [f32; 3]) -> MirrorFrame {
        let mut view = IDENTITY;
        view[3] = [-cam_pos[0], -cam_pos[1], -cam_pos[2], 1.0];
        let proj = camera_projection(1.0, 1.0, 0.1);
        MirrorFrame::new(view, mat4_mul(proj, view), cam_pos, Some(500.0), (64, 32))
    }

    fn full(frame: &MirrorFrame) -> PixelRect {
        PixelRect {
            x: 0,
            y: 0,
            width: frame.width,
            height: frame.height,
        }
    }

    #[test]
    fn the_frame_recovers_the_projection() {
        let f = frame([1.0, 2.0, 3.0]);
        let expected = camera_projection(1.0, 1.0, 0.1);
        for (got, want) in f.proj.iter().flatten().zip(expected.iter().flatten()) {
            assert!((got - want).abs() < 1e-4, "{:?}", f.proj);
        }
    }

    #[test]
    fn the_view_matches_the_planar_matrices_of_the_oriented_plane() {
        let f = frame([0.0, 5.0, 0.0]);
        // A water plane at y = 1 whose normal points away from the camera.
        let plane = [0.0, -1.0, 0.0, 1.0];
        let v = MirrorView::new(&f, plane, full(&f));
        let expected = planar_matrices(
            f.view,
            f.proj,
            f.cam_pos,
            orient_plane_toward(plane, f.cam_pos),
            PLANAR_CLIP_BIAS,
        );
        assert_eq!(v.matrices.view_proj, expected.view_proj);
        assert!(
            (v.matrices.eye[1] + 3.0).abs() < 1e-4,
            "{:?}",
            v.matrices.eye
        );
        let shading = crate::render::scene_state::SceneView::new([0.0; 4]).face_shading(
            2.0,
            5,
            1.0,
            crate::render::probe::radiance::FaceStorage::PROBE,
            &crate::render::uniforms::DaylightBlock::OFF,
        );
        let cam = v.face_camera(&shading);
        assert_eq!(
            (cam.cam_pos, cam.vp),
            (v.matrices.eye, v.matrices.view_proj)
        );
        assert_eq!(cam.shading, shading);
    }

    #[test]
    fn the_mirror_bins_the_main_cameras_probes_and_its_own_decals() {
        let f = frame([0.0, 5.0, 0.0]);
        let v = MirrorView::new(&f, [0.0, 1.0, 0.0, 0.0], full(&f));
        let base = ClusterParams::for_camera(
            &v.matrices.cluster_camera(0.1, 100.0, f.width, f.height),
            4,
            3,
            2,
        );
        let own = DecalSpan {
            first: 2,
            count: 7,
            reach: 40.0,
        };
        let params = v.cluster_params(&f, &base, &ClusterReach::default(), &[], own);
        assert_eq!((params.num_lights, params.num_probes), (4, 3));
        assert_eq!((params.first_decal, params.num_decals), (2, 7));
        assert_eq!(params.z_far, 40.0);
        assert_eq!((params.screen_w, params.screen_h), (64.0, 32.0));
    }

    // A mirror judges a decal's size by its own target, at the main camera's
    // field of view.
    #[test]
    fn a_mirrors_decals_are_picked_from_its_own_eye() {
        let f = frame([0.0, 5.0, 0.0]);
        let v = MirrorView::new(&f, [0.0, 1.0, 0.0, 0.0], full(&f));
        let picked = v.decal_view(&f);
        assert_eq!(picked.eye, v.matrices.eye);
        let expected = crate::gfx::projection::focal_px(32.0, 1.0);
        assert!((picked.focal_px - expected).abs() < 1e-3, "{picked:?}");
    }
}
