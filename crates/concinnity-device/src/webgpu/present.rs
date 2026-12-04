//! What a frame presents in: the format to write, and what acquiring the next
//! surface texture means for the frame.

use concinnity_engine::render::backend::error::{DeviceLostReason, RenderError, RenderResult};

/// The format to present in, of the `formats` a surface offers: an 8-bit one
/// that does no sRGB encoding of its own, since the composite encodes, or
/// `None` when none is offered.
pub(super) fn output_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat::{Bgra8Unorm, Rgba8Unorm};
    formats
        .iter()
        .copied()
        .find(|format| matches!(format, Bgra8Unorm | Rgba8Unorm))
}

/// What acquiring the next surface texture leaves the frame to do.
pub(super) enum Acquired {
    /// Draw into this texture and present it.
    Frame(
        #[cfg_attr(
            not(backend_webgpu),
            expect(dead_code, reason = "only a browser build presents what it acquires")
        )]
        wgpu::SurfaceTexture,
    ),
    /// Draw nothing this frame: the surface has nothing to show it on.
    Skip,
    /// Configure the surface again; the frame did not present.
    Reconfigure,
}

/// Classify the result of acquiring a surface texture.
///
/// # Errors
///
/// Returns an error when the surface is lost, which reconfiguring cannot
/// recover, or refused the request.
pub(super) fn acquired(current: wgpu::CurrentSurfaceTexture) -> RenderResult<Acquired> {
    match current {
        wgpu::CurrentSurfaceTexture::Success(texture)
        | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => Ok(Acquired::Frame(texture)),
        wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
            Ok(Acquired::Skip)
        }
        wgpu::CurrentSurfaceTexture::Outdated => Ok(Acquired::Reconfigure),
        wgpu::CurrentSurfaceTexture::Lost => Err(RenderError::DeviceLost {
            reason: DeviceLostReason::SurfaceLost,
            detail: "the canvas's surface was lost".into(),
        }),
        wgpu::CurrentSurfaceTexture::Validation => {
            Err(RenderError::Other("the canvas refused a frame".into()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_output_is_an_unencoded_8_bit_format_or_none() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba16Float};
        assert_eq!(
            output_format(&[Bgra8UnormSrgb, Bgra8Unorm]),
            Some(Bgra8Unorm)
        );
        assert_eq!(output_format(&[Bgra8UnormSrgb, Rgba16Float]), None);
        assert_eq!(output_format(&[]), None);
    }

    // A surface with nothing to show skips the frame, a stale one is
    // configured again, and a lost one ends the run as a lost device.
    #[test]
    fn each_acquire_failure_leaves_the_frame_its_own_way() {
        use wgpu::CurrentSurfaceTexture as Current;
        assert!(matches!(acquired(Current::Timeout), Ok(Acquired::Skip)));
        assert!(matches!(acquired(Current::Occluded), Ok(Acquired::Skip)));
        assert!(matches!(
            acquired(Current::Outdated),
            Ok(Acquired::Reconfigure)
        ));
        let lost = acquired(Current::Lost).err();
        assert!(
            lost.as_ref().is_some_and(RenderError::is_device_failure),
            "{lost:?}"
        );
        assert!(matches!(
            acquired(Current::Validation),
            Err(RenderError::Other(_))
        ));
    }
}
