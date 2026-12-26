//! The debug HUD's content chip: draws and triangles per kind of content.

use alloc::string::{String, ToString};
use core::fmt;

use crate::profile::{ContentCount, ContentCounts, ContentKind};

// A triangle count in three figures: bare below a thousand, then thousands and
// millions.
fn triangles_text(triangles: u32) -> impl fmt::Display {
    fmt::from_fn(move |out| match triangles {
        t if t < 1_000 => write!(out, "{t}"),
        t if t < 999_950 => write!(out, "{:.1}K", t as f32 / 1_000.0),
        t => write!(out, "{:.1}M", t as f32 / 1_000_000.0),
    })
}

// One view's half of a row: `draws/triangles`, the triangles `--` for a kind
// that counts none, or `-` when the view drew none of the kind.
fn cell_text(kind: ContentKind, count: ContentCount) -> impl fmt::Display {
    fmt::from_fn(move |out| {
        if count.draws == 0 {
            return out.write_str("-");
        }
        write!(out, "{}/", count.draws)?;
        if kind.counts_triangles() {
            write!(out, "{}", triangles_text(count.triangles))
        } else {
            out.write_str("--")
        }
    })
}

/// The content chip: one row per kind with draws in either view, as
/// `kind main | shadow stage`, under a header giving the shadow views drawn.
/// Blank when the frame counted no draws, and `CONTENT not counted` when the
/// backend counts none (`None`).
pub(super) fn content_text(counts: Option<&ContentCounts>) -> String {
    let Some(counts) = counts else {
        return "CONTENT not counted".to_string();
    };
    let rows = || {
        ContentKind::ALL
            .into_iter()
            .map(|kind| {
                (
                    kind,
                    counts.main[kind as usize],
                    counts.shadow[kind as usize],
                )
            })
            .filter(|(_, main, shadow)| main.draws > 0 || shadow.draws > 0)
    };
    if rows().next().is_none() {
        return String::new();
    }
    fmt::from_fn(|out| {
        write!(
            out,
            "CONTENT draws/tris main | shadow x{}",
            counts.shadow_views
        )?;
        for (kind, main, shadow) in rows() {
            write!(
                out,
                "\n{} {} | {} {}",
                kind.name(),
                cell_text(kind, main),
                cell_text(kind, shadow),
                kind.stage().name()
            )?;
        }
        Ok(())
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn a_frame_with_no_draws_leaves_the_chip_blank() {
        assert_eq!(content_text(Some(&ContentCounts::default())), "");
    }

    // A backend that counts nothing says so, where zeros would read as an
    // empty frame.
    #[test]
    fn a_backend_that_counts_nothing_says_so() {
        assert_eq!(content_text(None), "CONTENT not counted");
    }

    // A kind takes one row holding both views, a kind in neither takes none,
    // a view without the kind shows a dash, and grass shows no triangle count.
    #[test]
    fn a_kind_takes_one_row_for_both_views() {
        let mut counts = ContentCounts::default();
        let at = |kind: ContentKind| kind as usize;
        counts.main[at(ContentKind::Static)] = ContentCount::new(412, 1_204_000);
        counts.main[at(ContentKind::Grass)] = ContentCount::new(5, 0);
        counts.main[at(ContentKind::Water)] = ContentCount::new(1, 2_048);
        counts.shadow[at(ContentKind::Static)] = ContentCount::new(1_236, 3_612_000);
        counts.shadow[at(ContentKind::Grass)] = ContentCount::new(3, 0);
        counts.shadow[at(ContentKind::Skinned)] = ContentCount::new(3, 999);
        counts.shadow_views = 3;
        let text = content_text(Some(&counts));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines,
            [
                "CONTENT draws/tris main | shadow x3",
                "static 412/1.2M | 1236/3.6M pre-cull",
                "skinned - | 3/999 pre-cull",
                "grass 5/-- | 3/-- drawn",
                "water 1/2.0K | - drawn",
            ]
        );
    }
}
