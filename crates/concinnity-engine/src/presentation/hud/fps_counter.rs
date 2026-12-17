//! FPS-counter overlay behavior. An internal system (not a declarable asset):
//! `World::start` constructs one from the world's `FpsCounter` component and it
//! updates that component's `label` with the current rate once per second.

use crate::ecs::SystemClock;
use crate::ecs::{Access, PipelineContext, Ref, StepResult, System, World};

use crate::protocol::FrameTime;
use alloc::format;

use crate::components::TextLabel;
use crate::ecs::asset_id::AssetId;

use super::rate_window::RateWindow;

// Seconds each rate readout averages over.
const WINDOW_SECS: f32 = 1.0;

/// The FPS counter, built from a world's `FpsCounter` request component.
#[derive(Debug)]
pub(crate) struct FpsCounterSystem {
    window: RateWindow,
    label: Option<AssetId>,
}

impl FpsCounterSystem {
    /// The system for a world that declares an `FpsCounter`.
    pub(crate) fn for_world(world: &World) -> Option<Self> {
        world.query::<FpsCounter>().next().map(Self::new)
    }

    /// Build the counter from a world's `FpsCounter` request component.
    pub(crate) fn new(config: &FpsCounter) -> Self {
        Self {
            window: RateWindow::default(),
            label: config.label.map(Ref::id),
        }
    }
}

impl System for FpsCounterSystem {
    fn access(&self) -> Access {
        Access::new()
            .on_clock(SystemClock::Frame)
            .writes_components(crate::component_mask![TextLabel])
            .reads_resources(crate::resource_mask![crate::ecs::EntityById, FrameTime])
    }

    fn step(&mut self, ctx: &mut PipelineContext<'_>) -> StepResult {
        let dt = ctx.resource::<FrameTime>().copied().unwrap_or_default().dt;
        if let Some((frames, secs)) = self.window.tick(dt, WINDOW_SECS) {
            let fps = frames as f32 / secs;
            crate::ecs::by_asset_id::update::<TextLabel>(ctx, self.label, |l| {
                l.content = format!("FPS: {fps:.0}");
            });
        }
        StepResult::Continue
    }
}

/// Requests a frames-per-second counter; optionally writes it to a
/// [`TextLabel`](#textlabel).
///
/// Declaring an `FpsCounter` updates the named [`TextLabel`](#textlabel) with the
/// current rate once per second. Omit `label` to suppress on-screen display.
///
/// To display an FPS overlay, declare a [Font](#font), a
/// [`TextLabel`](#textlabel), and an `FpsCounter` that references the label:
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, crate::ecs::AssetFields)]
#[serde(default)]
#[derive(Default, crate::blob::BlobForm)]
pub struct FpsCounter {
    /// A [`TextLabel`](#textlabel) to update with the current FPS each second.
    /// Leave unset to suppress on-screen display.
    pub label: Option<Ref<TextLabel>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::{Phase, World};
    use crate::test_support::start_with;
    use alloc::string::String;

    // Once a second of frame time has accumulated the step writes the rate
    // into the counter's label.
    #[test]
    fn rate_written_into_label_after_a_second() {
        let config = FpsCounter {
            label: Some(Ref::new(AssetId(1))),
        };
        let mut world = World::new();
        world.push_identified(AssetId(1), TextLabel::default());
        start_with(
            &mut world,
            Phase::Late,
            "FpsCounterSystem",
            FpsCounterSystem::new(&config),
        );

        // Two half-second frames: the second closes the 1s window.
        world.insert_resource(FrameTime {
            dt: 0.5,
            elapsed: 0.0,
        });
        world.step();
        assert_eq!(content(&world), "", "the window has not closed yet");
        world.step();
        assert_eq!(content(&world), "FPS: 2");
    }

    fn content(world: &World) -> String {
        world
            .get_by_id::<TextLabel>(AssetId(1))
            .map_or_default(|l| l.content.clone())
    }
}
