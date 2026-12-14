//! A screen shown while a world is being prepared: a line on what is being
//! done, over a bar for how far along it is, laid out in window pixels so it
//! re-centers on resize.

use crate::components::{TextAlign, TextLabel};
use crate::ecs::FontHandle;
use crate::gfx::render_types::{TextDrawCall, TextVertex};
use crate::render::overlay::call_buffer::TextCallBuffer;
use crate::render::overlay::maps::Placement;
use crate::render::overlay::text::{FontSet, build_text_calls_into};
use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;

// On-screen height of the line, in window pixels.
const LINE_PX: f32 = 30.0;

// Vertical anchors as a fraction of window height.
const LINE_Y: f32 = 0.44;
const BAR_Y: f32 = 0.54;

// The bar's width as a fraction of the window's, and its height in pixels.
const BAR_WIDTH: f32 = 0.5;
const BAR_PX: f32 = 6.0;

// Linear-space RGB, like every other `TextLabel` color.
const LINE_COLOR: [f32; 3] = [0.82, 0.82, 0.82];
const TRACK_COLOR: [f32; 3] = [0.08, 0.08, 0.08];
const FILL_COLOR: [f32; 3] = [0.82, 0.82, 0.82];

/// The screen's draw list, laid out again each frame into the buffers of the
/// last, so drawing it allocates nothing once it has settled.
#[derive(Default)]
pub struct LoadingScreen {
    line: TextLabel,
    buffer: TextCallBuffer,
    calls: Vec<TextDrawCall>,
}

impl LoadingScreen {
    /// Lay out `line` over a bar filled to `progress`, from 0 to 1, for a
    /// window `win_w` by `win_h`, and return the calls that draw it. A bar
    /// with no progress shows its track alone.
    pub fn build(
        &mut self,
        line: &str,
        progress: Option<f32>,
        win_w: f32,
        win_h: f32,
        fonts: &FontSet,
        handle: FontHandle,
    ) -> &[TextDrawCall] {
        self.buffer.recycle(core::mem::take(&mut self.calls));
        let size_px = fonts.get(handle).map_or(1.0, |f| f.size_px).max(1.0);
        let label = &mut self.line;
        label.content.clear();
        label.content.push_str(line);
        label.font = Some(handle);
        label.x = win_w * 0.5;
        label.y = win_h * LINE_Y;
        label.color = LINE_COLOR;
        label.scale = LINE_PX / size_px;
        label.align = TextAlign::Center;
        label.visible = true;
        build_text_calls_into(
            &mut self.buffer,
            [(&self.line, Placement::default())],
            fonts,
            [win_w, win_h],
        );

        let (vertices, indices) = self.buffer.geometry();
        let mut bar = TextDrawCall {
            vertices,
            indices,
            atlas_slot: 0,
            clip_rect: None,
            layer: 0,
            rank: 0,
        };
        push_bar(&mut bar, progress, win_w, win_h);
        self.buffer.calls.push(bar);
        self.calls = self.buffer.take();
        &self.calls
    }
}

// Append the bar's track, and its fill when there is progress, to `call`.
fn push_bar(call: &mut TextDrawCall, progress: Option<f32>, win_w: f32, win_h: f32) {
    let width = win_w * BAR_WIDTH;
    let x = (win_w - width) * 0.5;
    let y = win_h * BAR_Y;
    push_rect(call, [x, y, width, BAR_PX], TRACK_COLOR);
    if let Some(done) = progress {
        let filled = width * done.clamp(0.0, 1.0);
        if filled > 0.0 {
            push_rect(call, [x, y, filled, BAR_PX], FILL_COLOR);
        }
    }
}

// Append an opaque solid rectangle `[x, y, width, height]` to `call`.
fn push_rect(call: &mut TextDrawCall, [x, y, w, h]: [f32; 4], color: [f32; 3]) {
    let base = u16::saturating_from(call.vertices.len());
    // A negative u marks a solid fill; v carries its alpha.
    let corner = |px: f32, py: f32| TextVertex {
        pos: [px, py],
        uv: [-1.0, 1.0],
        color,
        mode: 0.0,
    };
    call.vertices.extend_from_slice(&[
        corner(x, y),
        corner(x + w, y),
        corner(x + w, y + h),
        corner(x, y + h),
    ]);
    call.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::overlay::test_fonts::{FONT as HANDLE, loaded_fonts as test_font_set};

    // The x extent of the rectangle starting at vertex `first`.
    fn span(call: &TextDrawCall, first: usize) -> (f32, f32) {
        (call.vertices[first].pos[0], call.vertices[first + 1].pos[0])
    }

    // Check the bar alone, for `progress` in a window `win_w` by 600.
    fn with_bar(progress: Option<f32>, win_w: f32, check: impl FnOnce(&TextDrawCall)) {
        let mut screen = LoadingScreen::default();
        let calls = screen.build("", progress, win_w, 600.0, &test_font_set(), HANDLE);
        check(calls.last().expect("the bar draws last"));
    }

    #[test]
    fn the_line_is_centered_above_the_bar() {
        let mut screen = LoadingScreen::default();
        let calls = screen.build(
            "Compiling 3/10",
            Some(0.3),
            1000.0,
            600.0,
            &test_font_set(),
            HANDLE,
        );
        let [text, bar] = calls else {
            panic!("the line, then the bar");
        };
        let xs = text.vertices.iter().map(|v| v.pos[0]);
        let (left, right) = xs.fold((f32::MAX, f32::MIN), |(l, r), x| (l.min(x), r.max(x)));
        // Centered on its advance, so its ink sits within a few pixels.
        assert!(
            (f32::midpoint(left, right) - 500.0).abs() < 4.0,
            "{left}..{right}"
        );
        let bottom = text
            .vertices
            .iter()
            .map(|v| v.pos[1])
            .fold(f32::MIN, f32::max);
        assert!(bottom < bar.vertices[0].pos[1]);
    }

    #[test]
    fn the_fill_covers_the_share_of_the_track_done() {
        with_bar(Some(0.25), 1000.0, |bar| {
            assert_eq!(bar.vertices.len(), 8, "a track and a fill");
            assert_eq!(bar.indices.len(), 12);
            assert_eq!(span(bar, 0), (250.0, 750.0));
            assert_eq!(span(bar, 4), (250.0, 375.0));
            assert!(bar.vertices.iter().all(|v| v.uv[0] < 0.0), "solid fills");
        });
    }

    #[test]
    fn without_progress_only_the_track_draws() {
        for progress in [None, Some(0.0)] {
            with_bar(progress, 800.0, |bar| {
                assert_eq!(bar.vertices.len(), 4, "{progress:?}");
            });
        }
    }

    #[test]
    fn progress_past_the_end_fills_the_track() {
        with_bar(Some(3.0), 1000.0, |bar| {
            assert_eq!(span(bar, 4), span(bar, 0));
        });
    }

    // Once settled, a frame laid out again reuses the last one's buffers, and
    // follows a resize and a new line.
    #[test]
    fn a_new_frame_reuses_the_last_ones_buffers() {
        let fonts = test_font_set();
        let mut screen = LoadingScreen::default();
        // The pooled buffers settle into their sizes over the first frames.
        for _ in 0..2 {
            screen.build("Cooking 1/2", Some(0.5), 1000.0, 600.0, &fonts, HANDLE);
        }
        let first = screen.build("Cooking 1/2", Some(0.5), 1000.0, 600.0, &fonts, HANDLE);
        let buffers: Vec<_> = first.iter().map(|c| c.vertices.as_ptr()).collect();
        let list = first.as_ptr();
        let again = screen.build("Cooking 2/2", Some(1.0), 800.0, 600.0, &fonts, HANDLE);
        assert_eq!(again.as_ptr(), list, "the call list is reused");
        for call in again {
            assert!(
                buffers.contains(&call.vertices.as_ptr()),
                "geometry is reused"
            );
        }
        assert_eq!(
            span(again.last().unwrap(), 0),
            (200.0, 600.0),
            "the new size"
        );
    }
}
