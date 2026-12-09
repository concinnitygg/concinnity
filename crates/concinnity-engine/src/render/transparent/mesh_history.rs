//! Where each see-through mesh stood last frame, which is what its reduced
//! reflection follows the mesh's own motion by.

use alloc::vec::Vec;

use crate::environment::planet::Rebase;
use crate::gfx::render_types::{DrawIndex, DrawObject};
use crate::transform::Mat4;

/// The see-through meshes the last frame drew, each with the model it drew at,
/// in the frame the world is in now.
#[derive(Default)]
pub struct SeeThroughHistory {
    last: Vec<(DrawIndex, Mat4)>,
}

impl SeeThroughHistory {
    /// The model draw `index`, now at `model`, had last frame: `model` itself
    /// when the last frame did not draw it, so it reads as standing still.
    pub fn last_model(&self, index: DrawIndex, model: Mat4) -> Mat4 {
        self.last
            .iter()
            .find(|(i, _)| *i == index)
            .map_or(model, |&(_, last)| last)
    }

    /// Step to the next frame, keeping where this one drew the shown meshes
    /// among the draws `indices` of `objects`.
    pub fn advance(&mut self, objects: &[DrawObject], indices: &[usize]) {
        self.last.clear();
        self.last.extend(indices.iter().filter_map(|&i| {
            let obj = objects.get(i).filter(|o| o.visible && o.resident)?;
            Some((DrawIndex::from_usize(i), obj.model))
        }));
    }

    /// Carry what is held into the frame `rebase` moves the world to.
    pub(crate) fn rebase(&mut self, rebase: &Rebase) {
        for (_, last) in &mut self.last {
            *last = rebase.apply_matrix(*last);
        }
    }

    /// Forget draw `index`, whose slot another object now fills.
    pub(crate) fn forget(&mut self, index: DrawIndex) {
        self.last.retain(|(i, _)| *i != index);
    }

    /// Forget every mesh, across a cut.
    pub(crate) fn clear(&mut self) {
        self.last.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::IDENTITY;
    use alloc::vec;

    fn at(x: f32) -> Mat4 {
        let mut m = IDENTITY;
        m[3][0] = x;
        m
    }

    fn drawn(x: f32) -> DrawObject {
        DrawObject {
            model: at(x),
            visible: true,
            resident: true,
            ..crate::test_support::draw_object()
        }
    }

    #[test]
    fn a_mesh_remembers_where_the_last_frame_drew_it() {
        let mut history = SeeThroughHistory::default();
        assert_eq!(history.last_model(DrawIndex(1), at(5.0)), at(5.0));
        let objects = vec![drawn(1.0), drawn(2.0), drawn(3.0)];
        history.advance(&objects, &[1, 2, 9]);
        assert_eq!(history.last_model(DrawIndex(1), at(5.0)), at(2.0));
        assert_eq!(history.last_model(DrawIndex(2), at(5.0)), at(3.0));
        assert_eq!(history.last_model(DrawIndex(0), at(5.0)), at(5.0));
    }

    #[test]
    fn a_mesh_the_last_frame_hid_reads_as_still() {
        let mut history = SeeThroughHistory::default();
        let mut objects = vec![drawn(1.0), drawn(2.0)];
        history.advance(&objects, &[0, 1]);
        objects[0].visible = false;
        objects[1].resident = false;
        history.advance(&objects, &[0, 1]);
        assert_eq!(history.last_model(DrawIndex(0), at(5.0)), at(5.0));
        assert_eq!(history.last_model(DrawIndex(1), at(5.0)), at(5.0));
    }

    #[test]
    fn a_refilled_slot_and_a_cut_forget() {
        let mut history = SeeThroughHistory::default();
        history.advance(&[drawn(1.0), drawn(2.0)], &[0, 1]);
        history.forget(DrawIndex(0));
        assert_eq!(history.last_model(DrawIndex(0), at(5.0)), at(5.0));
        assert_eq!(history.last_model(DrawIndex(1), at(5.0)), at(2.0));
        history.clear();
        assert_eq!(history.last_model(DrawIndex(1), at(5.0)), at(5.0));
    }

    #[test]
    fn a_rebase_carries_where_a_mesh_was() {
        let mut history = SeeThroughHistory::default();
        history.advance(&[drawn(1.0)], &[0]);
        history.rebase(&Rebase {
            translation: [10.0, 0.0, 0.0],
            ..Rebase::IDENTITY
        });
        assert_eq!(history.last_model(DrawIndex(0), at(5.0)), at(11.0));
    }
}
