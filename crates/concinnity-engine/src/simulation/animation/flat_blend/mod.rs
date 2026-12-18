//! The weighted-blend drive for a clip bucket: every clip targeting the mesh
//! plays simultaneously, mixed by a live weight vector. Startup fade-ins and
//! runtime crossfade commands are both ramps between weight vectors.

use alloc::vec::Vec;

use super::skeleton::AnimationClip;

mod morph;
mod root;

pub use morph::morph_weights_into;
pub use root::root_delta;

/// A runtime clip plus the static metadata captured from its `Animation`
/// asset. The live blend weight is stored separately on the owning
/// [`FlatState`] so a runtime crossfade can re-weight clips without rewriting
/// their data. Shared by graph buckets too (a graph indexes into the same
/// clip list; `declared_weight` / `fade_in_secs` are then unused).
pub struct ClipEntry {
    /// The clip.
    pub clip: AnimationClip,
    /// The declared steady-state weight from the asset. The bucket settles
    /// on this once any initial fade-in or runtime crossfade completes.
    pub declared_weight: f32,
    /// Seconds the clip ramps from zero to `declared_weight` at world start.
    /// Zero plays the clip at full strength from the first frame.
    pub fade_in_secs: f32,
}

/// One ramp between two weight vectors. The bucket holds at most one
/// transition at a time; a new transition supersedes any in flight.
#[derive(Debug)]
pub struct Transition {
    /// The weights the ramp starts from.
    pub source_weights: Vec<f32>,
    /// The weights the ramp ends on.
    pub target_weights: Vec<f32>,
    /// Seconds since the system's first step.
    pub start_secs: f32,
    /// Length of the ramp. Zero snaps to `target_weights` on the next
    /// advance.
    pub duration_secs: f32,
}

/// The live blend vector consumed by the per-pose weighted blend, plus any
/// in-flight ramp.
#[derive(Default)]
pub struct FlatState {
    /// The weight of each clip this frame.
    pub current_weights: Vec<f32>,
    /// The ramp in flight, if any.
    pub transition: Option<Transition>,
}

impl FlatState {
    /// Append a clip at `weight`, which a ramp in flight leaves there.
    pub fn push_clip(&mut self, weight: f32) {
        self.current_weights.push(weight);
        if let Some(ramp) = &mut self.transition {
            ramp.source_weights.push(weight);
            ramp.target_weights.push(weight);
        }
    }

    /// Ramp the clips from position `first` on to their declared weights from
    /// `now_secs`, over the longest fade-in any of them asks for, while the
    /// clips before them carry on to where they were headed. Does nothing when
    /// none asks for one.
    pub fn fade_in(&mut self, clips: &[ClipEntry], first: usize, now_secs: f32) {
        let added = clips.get(first..).unwrap_or_default();
        let duration_secs = added.iter().fold(0.0f32, |m, c| m.max(c.fade_in_secs));
        if duration_secs <= 0.0 {
            return;
        }
        let mut target_weights = match self.transition.take() {
            Some(ramp) => ramp.target_weights,
            None => self.current_weights.clone(),
        };
        target_weights.truncate(first);
        target_weights.extend(added.iter().map(|c| c.declared_weight));
        self.transition = Some(Transition {
            source_weights: self.current_weights.clone(),
            target_weights,
            start_secs: now_secs,
            duration_secs,
        });
    }
}

/// Advance one bucket's `current_weights` along its active transition (if
/// any).
pub fn advance_weights(state: &mut FlatState, now_secs: f32) {
    if let Some(tr) = &state.transition {
        let finished = if tr.duration_secs <= 0.0 {
            true
        } else {
            now_secs >= tr.start_secs + tr.duration_secs
        };
        if finished {
            state.current_weights.clone_from(&tr.target_weights);
            state.transition = None;
        } else {
            let progress = ((now_secs - tr.start_secs) / tr.duration_secs).clamp(0.0, 1.0);
            for (slot, (src, dst)) in state
                .current_weights
                .iter_mut()
                .zip(tr.source_weights.iter().zip(tr.target_weights.iter()))
            {
                *slot = src + (dst - src) * progress;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    // A bucket mid-ramp between two weight vectors.
    fn ramp(source: Vec<f32>, target: Vec<f32>, start: f32, duration: f32) -> FlatState {
        FlatState {
            current_weights: source.clone(),
            transition: Some(Transition {
                source_weights: source,
                target_weights: target,
                start_secs: start,
                duration_secs: duration,
            }),
        }
    }

    #[test]
    fn advance_weights_lerps_mid_ramp() {
        // A quarter of the way through a 1s ramp: each slot sits a quarter of
        // the way from its source toward its target, and the ramp stays live.
        let mut s = ramp(vec![0.0, 1.0], vec![1.0, 0.0], 0.0, 1.0);
        advance_weights(&mut s, 0.25);
        assert!((s.current_weights[0] - 0.25).abs() < 1e-6);
        assert!((s.current_weights[1] - 0.75).abs() < 1e-6);
        assert!(s.transition.is_some(), "ramp still in flight");
    }

    #[test]
    fn advance_weights_snaps_and_clears_at_end() {
        // At start + duration the ramp finishes: weights snap to the target and
        // the transition is dropped.
        let mut s = ramp(vec![0.0], vec![1.0], 0.0, 1.0);
        advance_weights(&mut s, 1.0);
        assert_eq!(s.current_weights, vec![1.0]);
        assert!(s.transition.is_none(), "finished ramp is cleared");
    }

    #[test]
    fn advance_weights_zero_duration_snaps_immediately() {
        // A zero-length ramp finishes on the next step, snapping to the target.
        let mut s = ramp(vec![0.3], vec![0.9], 0.0, 0.0);
        advance_weights(&mut s, 0.0);
        assert_eq!(s.current_weights, vec![0.9]);
        assert!(s.transition.is_none());
    }

    #[test]
    fn advance_weights_without_a_transition_is_a_noop() {
        // No ramp in flight: the weights are left untouched.
        let mut s = FlatState {
            current_weights: vec![0.4, 0.6],
            transition: None,
        };
        advance_weights(&mut s, 5.0);
        assert_eq!(s.current_weights, vec![0.4, 0.6]);
    }
}
