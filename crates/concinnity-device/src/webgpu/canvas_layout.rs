//! How a canvas is measured: the drawing buffer its content box needs, and
//! the CSS lengths and sizes read and written to get there.

use concinnity_core::math::SaturatingFrom;

/// The drawing buffer a canvas needs to show every device pixel its content
/// covers: its content size `css` in CSS pixels times the device pixel
/// `ratio`, scaled down as a whole where a side would pass `max`, the device's
/// largest texture, and at least one on each side. `None` for a canvas with
/// no content to cover.
pub(super) fn drawing_size(css: (f64, f64), ratio: f64, max: u32) -> Option<(u32, u32)> {
    let (width, height) = css;
    if width.is_nan() || height.is_nan() || width <= 0.0 || height <= 0.0 {
        return None;
    }
    let ratio = if ratio.is_finite() && ratio > 0.0 {
        ratio
    } else {
        1.0
    };
    let limit = f64::from(max.max(1));
    let scale = ratio.min(limit / width).min(limit / height);
    let pixels = |side: f64| u32::saturating_from((side * scale).round()).clamp(1, max.max(1));
    Some((pixels(width), pixels(height)))
}

/// The content box of an element whose computed `size` is its content box, or
/// under `box-sizing: border-box` its border box, which then holds `insets`
/// (padding and border, across and down) as well.
pub(super) fn content_box(size: (f64, f64), border_box: bool, insets: (f64, f64)) -> (f64, f64) {
    if border_box {
        (size.0 - insets.0, size.1 - insets.1)
    } else {
        size
    }
}

/// The CSS sizes to fix on a canvas whose layout follows its drawing buffer
/// across (`width`) or down (`height`).
pub(super) fn axes_to_pin(width: bool, height: bool) -> impl Iterator<Item = &'static str> {
    [("width", width), ("height", height)]
        .into_iter()
        .filter_map(|(property, follows)| follows.then_some(property))
}

/// A computed CSS length in pixels (`"12.5px"`), or zero for anything else.
pub(super) fn css_pixels(value: &str) -> f64 {
    value
        .strip_suffix("px")
        .and_then(|number| number.trim().parse().ok())
        .filter(|pixels: &f64| pixels.is_finite())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_drawing_buffer_covers_every_device_pixel() {
        assert_eq!(drawing_size((800.0, 600.0), 2.0, 8192), Some((1600, 1200)));
        assert_eq!(drawing_size((333.0, 101.0), 1.5, 8192), Some((500, 152)));
        assert_eq!(drawing_size((0.2, 0.2), 1.0, 8192), Some((1, 1)));
        assert_eq!(
            drawing_size((640.0, 480.0), f64::NAN, 8192),
            Some((640, 480))
        );
    }

    // A hidden canvas, or one not in the page, has no content to draw for.
    #[test]
    fn a_canvas_without_content_has_no_drawing_buffer() {
        assert_eq!(drawing_size((0.0, 150.0), 2.0, 8192), None);
        assert_eq!(drawing_size((300.0, -4.0), 2.0, 8192), None);
        assert_eq!(drawing_size((f64::NAN, 150.0), 2.0, 8192), None);
    }

    #[test]
    fn only_the_axes_that_follow_the_buffer_are_pinned() {
        assert_eq!(
            axes_to_pin(true, true).collect::<Vec<_>>(),
            ["width", "height"]
        );
        assert_eq!(axes_to_pin(false, true).collect::<Vec<_>>(), ["height"]);
        assert_eq!(axes_to_pin(false, false).count(), 0);
    }

    // A canvas wider than the device's largest texture draws at that size,
    // with the height scaled down alike so the image keeps its shape.
    #[test]
    fn the_drawing_buffer_stays_within_the_device_at_its_shape() {
        assert_eq!(drawing_size((6000.0, 100.0), 2.0, 8192), Some((8192, 137)));
        assert_eq!(drawing_size((10.0, 10.0), 1.0, 0), Some((1, 1)));
    }

    #[test]
    fn a_border_box_holds_its_insets_and_a_content_box_does_not() {
        assert_eq!(
            content_box((299.6, 149.6), false, (20.0, 20.0)),
            (299.6, 149.6)
        );
        assert_eq!(
            content_box((320.0, 170.0), true, (20.0, 20.0)),
            (300.0, 150.0)
        );
    }

    #[test]
    fn a_computed_length_reads_as_pixels() {
        assert_eq!(css_pixels("12.5px"), 12.5);
        assert_eq!(css_pixels("0px"), 0.0);
        assert_eq!(css_pixels("auto"), 0.0);
        assert_eq!(css_pixels(""), 0.0);
    }
}
