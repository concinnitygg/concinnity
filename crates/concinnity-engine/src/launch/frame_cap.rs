// The frame-rate cap in force for a run.

use core::num::NonZeroU32;

use super::LaunchRequest;
use crate::benchmark::BenchmarkRun;
use crate::ecs::World;
use crate::protocol::FrameRateCap;

/// The cap in force in `world` (0 is uncapped): the launch's own cap, else a
/// benchmarked run's, else the one the world publishes, no higher than the
/// limit the person running it prefers.
pub fn frame_cap(world: &World) -> u32 {
    let (asked, limit) = asked_and_limit(world);
    limit.filter(|&limit| lowers(limit, asked)).unwrap_or(asked)
}

/// Whether the preferred limit holds `world` under the frame rate it asks for.
pub fn fps_limited(world: &World) -> bool {
    let (asked, limit) = asked_and_limit(world);
    limit.is_some_and(|limit| lowers(limit, asked))
}

fn lowers(limit: u32, asked: u32) -> bool {
    asked == 0 || limit < asked
}

// The cap `world` runs at with no limit, and the limit it is held to. A launch
// that names a cap and a benchmark are held to none.
fn asked_and_limit(world: &World) -> (u32, Option<u32>) {
    let request = world.resource::<LaunchRequest>();
    let launch = request.and_then(|launch| launch.args.limit_fps);
    let benchmark = world
        .resource::<BenchmarkRun>()
        .map(|run| run.config.fps_cap);
    if let Some(own) = launch.or(benchmark) {
        return (own, None);
    }
    let published = world.resource::<FrameRateCap>().map_or(0, |c| c.0);
    let limit = request.and_then(|launch| launch.preferences.limit_fps);
    (published, limit.map(NonZeroU32::get))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The launch's cap holds over a benchmark's, which holds over the
    // published one; a world with none is uncapped.
    #[test]
    fn the_launch_outranks_a_benchmark_which_outranks_the_world() {
        use crate::components::BenchmarkConfig;
        use crate::launch::LaunchArgs;

        let mut world = World::new();
        assert_eq!(frame_cap(&world), 0);
        world.insert_resource(FrameRateCap(60));
        assert_eq!(frame_cap(&world), 60);
        world.insert_resource(BenchmarkRun::new(BenchmarkConfig::default()));
        assert_eq!(frame_cap(&world), 0);
        world.insert_resource(LaunchRequest {
            args: LaunchArgs {
                limit_fps: Some(1000),
                ..LaunchArgs::NONE
            },
            ..Default::default()
        });
        assert_eq!(frame_cap(&world), 1000);
    }

    // The preferred limit lowers what the world asks for and never raises it,
    // and a launch's own cap and a benchmark are held to none.
    #[test]
    fn a_preferred_limit_lowers_the_worlds_cap_alone() {
        use crate::components::BenchmarkConfig;
        use crate::launch::{LaunchArgs, Preferences};

        let mut world = World::new();
        let mut request = LaunchRequest {
            preferences: Preferences {
                limit_fps: NonZeroU32::new(60),
                ..Default::default()
            },
            ..Default::default()
        };
        world.insert_resource(request.clone());
        for (asked, cap, limited) in [
            (0, 60, true),
            (144, 60, true),
            (60, 60, false),
            (30, 30, false),
        ] {
            world.insert_resource(FrameRateCap(asked));
            assert_eq!(
                (frame_cap(&world), fps_limited(&world)),
                (cap, limited),
                "{asked}"
            );
        }

        world.insert_resource(BenchmarkRun::new(BenchmarkConfig::default()));
        assert_eq!((frame_cap(&world), fps_limited(&world)), (0, false));

        world.remove_resource::<BenchmarkRun>();
        request.args = LaunchArgs {
            limit_fps: Some(240),
            ..LaunchArgs::NONE
        };
        world.insert_resource(request);
        assert_eq!((frame_cap(&world), fps_limited(&world)), (240, false));
    }
}
