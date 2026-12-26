//! The verbs answered from the per-frame snapshot, or from a handle it holds,
//! without waiting on the engine.

use concinnity_core::fanout::FanOutTiming;
use concinnity_engine::profile::{ContentCount, ContentKind};
use concinnity_engine::settings::QualityPreset;
use serde::Serialize;
use serde_json::{Value, json};
use std::sync::atomic::Ordering;

use crate::api::call::Call;
use crate::api::memory;
use crate::api::topic::Topic;
use crate::api::verb::{Access, Args, Reply, Verb};

pub(in crate::api) const VERBS: &[Verb] = &[
    Verb {
        name: "ping",
        topic: Topic::App,
        description: "Check that the app answers; replies with a pong.",
        access: Access::ReadOnly,
        params: &[],
        run: ping,
    },
    Verb {
        name: "state",
        topic: Topic::App,
        description: "Report the current frame, the quality preset the player chose (null until one is), whether a requested reload has yet to land, the system and component counts, and the running system names.",
        access: Access::ReadOnly,
        params: &[],
        run: state,
    },
    Verb {
        name: "assets",
        topic: Topic::Content,
        description: "Report how many instances of each component the running world holds, keyed by discriminant.",
        access: Access::ReadOnly,
        params: &[],
        run: assets,
    },
    Verb {
        name: "names",
        topic: Topic::Content,
        description: "Report the build's asset id to handle table, indexed by id: each asset's `$id`, or `<Type>#<ordinal>` for an anonymous one.",
        access: Access::ReadOnly,
        params: &[],
        run: names,
    },
    Verb {
        name: "streaming",
        topic: Topic::Content,
        description: "Report streaming residency for the texture, mesh, and chunk pools, plus the memory back-off reading.",
        access: Access::ReadOnly,
        params: &[],
        run: streaming,
    },
    Verb {
        name: "memory",
        topic: Topic::Performance,
        description: "Report the allocation layer's heap counters, per-tag ledger, and busiest size class.",
        access: Access::ReadOnly,
        params: &[],
        run: memory,
    },
    Verb {
        name: "budget",
        topic: Topic::Performance,
        description: "Report the resolved thread and memory budgets alongside the current resident set size.",
        access: Access::ReadOnly,
        params: &[],
        run: budget,
    },
    Verb {
        name: "profile",
        topic: Topic::Performance,
        description: "Report last-frame CPU time per system plus render draw-call, object, per-pass GPU timings, and the CPU's blocked-on-GPU time. `render.content` counts draws and triangles per kind of content, for the camera's view (`main`) and for the shadow maps (`shadow`, summed over `shadow_views`); `counted` is `pre-cull` for content handed to the GPU cull (an upper bound: what the cull kept is not counted) or `drawn` for draws the engine issued itself, and `triangles` is null where none are counted. `render.content` is null on a backend that does not count (WebGPU). Decals, SDF volumes, lines, sky and clouds are not listed, and reflection, probe and grass pre-pass redraws are not added.",
        access: Access::ReadOnly,
        params: &[],
        run: profile,
    },
    Verb {
        name: "camera-get",
        topic: Topic::Camera,
        description: "Report the active camera's position, yaw, pitch, vertical field of view, near plane, and view distance (null when unlimited).",
        access: Access::ReadOnly,
        params: &[],
        run: camera_get,
    },
    Verb {
        name: "shutdown",
        topic: Topic::App,
        description: "Cancel the run loop's shutdown token so the engine exits cleanly on its next iteration.",
        access: Access::Mutating,
        params: &[],
        run: shutdown,
    },
    Verb {
        name: "reload-shaders",
        topic: Topic::Content,
        description: "Queue a rebuild of every built-in render pipeline from disk-resident shader source.",
        access: Access::Mutating,
        params: &[],
        run: reload_shaders,
    },
    Verb {
        name: "reload-assets",
        topic: Topic::Content,
        description: "Queue a re-decode of file-backed textures and a reload of world, animation, and shader stage sources.",
        access: Access::Mutating,
        params: &[],
        run: reload_assets,
    },
];

// A snapshot struct's fields, after the frame it was taken on.
#[derive(Serialize)]
struct Framed<'a, T> {
    frame: u64,
    #[serde(flatten)]
    snapshot: &'a T,
}

fn framed(frame: u64, snapshot: &impl Serialize) -> Reply {
    serde_json::to_value(Framed { frame, snapshot }).map_err(|e| e.to_string())
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "every verb's `run` returns `Reply`"
)]
fn ping(_: &Call<'_>, _: Args) -> Reply {
    Ok(json!({ "pong": true }))
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "every verb's `run` returns `Reply`"
)]
fn state(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    Ok(json!({
        "frame": s.frame,
        "quality_preset": s.quality_preset.map(QualityPreset::name),
        "reloading": s.reload.as_ref().is_some_and(|r| r.reloading()),
        "system_count": s.system_count,
        "component_count": s.component_count,
        "systems": s.systems,
    }))
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "every verb's `run` returns `Reply`"
)]
fn assets(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    Ok(json!({ "frame": s.frame, "assets": s.assets }))
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "every verb's `run` returns `Reply`"
)]
fn names(call: &Call<'_>, _: Args) -> Reply {
    Ok(json!({ "names": &*call.snapshot().names }))
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "every verb's `run` returns `Reply`"
)]
fn streaming(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    let pools = &s.streaming;
    Ok(json!({
        "frame": s.frame,
        "texture": pool(pools.texture, pools.texture_bytes),
        "mesh": pool(pools.mesh, pools.mesh_bytes),
        "chunk": chunk_pool(pools.chunk, pools.chunk_bytes),
        "planet": pools.planet.map(|(resident, pending)| json!({
            "resident": resident,
            "pending": pending,
        })),
        "pressure": s.streaming_pressure,
    }))
}

// A streaming pool's (resident, pending, unloaded) counts with its resident
// bytes and byte budget (0 for a count-only pool), or null when it is not
// streaming.
fn pool(counts: Option<(usize, usize, usize)>, bytes: Option<(u64, u64)>) -> Value {
    let Some((resident, pending, unloaded)) = counts else {
        return Value::Null;
    };
    let (resident_bytes, byte_budget) = bytes.unwrap_or((0, 0));
    json!({
        "resident": resident,
        "pending": pending,
        "unloaded": unloaded,
        "resident_bytes": resident_bytes,
        "byte_budget": byte_budget,
    })
}

// The chunk pool has no `unloaded` count: an infinite world has no bounded set
// of chunks still to load.
fn chunk_pool(counts: Option<(usize, usize)>, bytes: Option<(u64, u64)>) -> Value {
    let Some((resident, pending)) = counts else {
        return Value::Null;
    };
    let (resident_bytes, byte_budget) = bytes.unwrap_or((0, 0));
    json!({
        "resident": resident,
        "pending": pending,
        "resident_bytes": resident_bytes,
        "byte_budget": byte_budget,
    })
}

// The allocation layer's counters are global rather than snapshot state, so
// they are read at reply time.
#[expect(
    clippy::unnecessary_wraps,
    reason = "every verb's `run` returns `Reply`"
)]
fn memory(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    Ok(memory::report(
        s.frame,
        concinnity_core::memory::stats(),
        &concinnity_core::memory::ledger().snapshot(),
        concinnity_core::memory::size_classes().and_then(|c| c.busiest()),
        s.scratch,
    ))
}

fn budget(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    let budget = s
        .budget
        .as_ref()
        .ok_or("budgets not published yet (Runtime::start has not run)")?;
    framed(s.frame, budget)
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "every verb's `run` returns `Reply`"
)]
fn profile(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    let r = &s.profile_render;
    // Alloc counts share the timing list's order in builds that sample them,
    // and are omitted otherwise rather than reported as a misleading zero.
    let systems: Vec<_> = s
        .profile_systems
        .iter()
        .enumerate()
        .map(|(i, (name, micros))| {
            let mut entry = json!({ "name": name, "micros": micros });
            if let Some((_, allocs)) = s.profile_allocs.get(i) {
                entry["allocs"] = json!(allocs);
            }
            if let Some((_, timing)) = s.profile_fan_outs.iter().find(|(n, _)| n == name) {
                entry["fan_out"] = fan_out_json(timing);
            }
            entry
        })
        .collect();
    // A pass slot the backend does not time keeps an empty name.
    let passes: Vec<_> = r
        .pass_times_us
        .iter()
        .filter(|(name, _)| !name.is_empty())
        .map(|(name, micros)| json!({ "name": name, "micros": micros }))
        .collect();
    Ok(json!({
        "frame": s.frame,
        "frame_allocs": s.profile_frame_allocs,
        "systems": systems,
        "render": {
            "draw_calls": r.draw_calls,
            "content": r.content.map(|c| json!({
                "main": content_json(&c.main),
                "shadow": content_json(&c.shadow),
                "shadow_views": c.shadow_views,
            })),
            "objects": r.objects,
            "skinned_visible": r.skinned_visible,
            "skinned_pool_free": r.skinned_pool_free,
            "gpu_frame_us": r.gpu_frame_us,
            "gpu_wait_us": r.gpu_wait_us,
            "render_cpu_us": r.render_cpu_us,
            "recording_fan_out": fan_out_json(&r.recording_fan_out),
            "packing_fan_out": fan_out_json(&r.packing_fan_out),
            "vram_bytes": r.vram_bytes,
            "transient_pool_bytes": r.transient_pool_bytes,
            "auto_exposure_ev": r.auto_exposure_ev,
            "max_edr": r.max_edr,
            "passes": passes,
        },
    }))
}

// One entry per kind of content: its draws and triangles and where they were
// counted, the triangles null for a kind that counts none.
fn content_json(counts: &[ContentCount]) -> Value {
    ContentKind::ALL
        .into_iter()
        .zip(counts)
        .map(|(kind, count)| {
            json!({
                "kind": kind.name(),
                "draws": count.draws,
                "triangles": kind.counts_triangles().then_some(count.triangles),
                "counted": kind.stage().name(),
            })
        })
        .collect()
}

// How long a fan-out held the thread waiting on it, against its jobs' work.
fn fan_out_json(t: &FanOutTiming) -> Value {
    json!({
        "wall_us": t.wall_us,
        "first_job_us": t.first_job_us,
        "job_sum_us": t.job_sum_us,
        "longest_job_us": t.longest_job_us,
        "tail_us": t.tail_us,
    })
}

fn camera_get(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    let camera = s
        .camera
        .as_ref()
        .ok_or("no Camera3D snapshot (world has no camera, or tick has not run yet)")?;
    framed(s.frame, camera)
}

// The token is attached before the run loop starts, so a missing one means the
// loop has not been entered yet.
fn shutdown(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    let token = s
        .shutdown_token
        .as_ref()
        .ok_or("shutdown token not attached yet")?;
    token.cancel();
    Ok(json!({ "shutdown": true }))
}

// `tick` captures the flag once the backend exposes it: never under `cn run` or
// a backend without shader hot-reload.
fn reload_shaders(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    let flag = s
        .shader_reload
        .as_ref()
        .ok_or("shader hot-reload not available (cn run -f only)")?;
    flag.store(true, Ordering::SeqCst);
    Ok(json!({ "reload_queued": true }))
}

// `tick` captures the signals once the reload driver is armed, which needs
// `cn run -f` and a graphics init that parked its reload sources.
fn reload_assets(call: &Call<'_>, _: Args) -> Reply {
    let s = call.snapshot();
    let signals = s.reload.as_ref().ok_or(
        "asset hot-reload not available (cn run -f only; no file-backed textures captured yet)",
    )?;
    signals.request_all();
    Ok(json!({ "reload_queued": true }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::state::{
        AssetEntry, BudgetMemory, BudgetSnapshot, BudgetThreads, CameraSnapshot, PressureSnapshot,
        WorldSnapshot,
    };
    use crate::api::verbs::testing::ask;
    use crate::hot_reload::ReloadSignals;
    use concinnity_engine::profile::RenderStats;
    use concinnity_engine::render::streaming::pools::StreamingStats;
    use concinnity_engine::shutdown::ShutdownToken;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    fn answer(name: &str, state: WorldSnapshot) -> Value {
        ask(state, name).expect("the snapshot answers")
    }

    #[test]
    fn ping_pongs() {
        assert_eq!(
            answer("ping", WorldSnapshot::default()),
            json!({ "pong": true })
        );
    }

    #[test]
    fn state_reports_counts_and_systems() {
        let st = WorldSnapshot {
            frame: 42,
            quality_preset: Some(QualityPreset::Ultra),
            system_count: 3,
            component_count: 7,
            systems: vec!["GraphicsSystem".into(), "PhysicsSystem".into()],
            ..Default::default()
        };
        let r = answer("state", st);
        assert_eq!(r["frame"], 42);
        assert_eq!(r["quality_preset"], "Ultra");
        assert_eq!(r["system_count"], 3);
        assert_eq!(r["component_count"], 7);
        assert_eq!(r["systems"][0], "GraphicsSystem");
    }

    #[test]
    fn state_reports_a_reload_until_it_settles() {
        let signals = Arc::new(ReloadSignals::default());
        let reloading = || {
            let st = WorldSnapshot {
                reload: Some(Arc::clone(&signals)),
                ..Default::default()
            };
            answer("state", st)["reloading"].clone()
        };
        assert_eq!(reloading(), false);
        signals.request_all();
        assert_eq!(reloading(), true);
        signals.settle(signals.seen());
        assert_eq!(reloading(), false);
    }

    #[test]
    fn budget_reports_threads_and_memory() {
        let st = WorldSnapshot {
            frame: 9,
            budget: Some(BudgetSnapshot {
                threads: BudgetThreads {
                    total_cores: 10,
                    job_threads: 9,
                },
                memory: BudgetMemory {
                    total_ram_mib: Some(65536),
                    budget_mib: 16384,
                    overridden: true,
                    rss_mib: Some(512),
                },
            }),
            ..Default::default()
        };
        assert_eq!(
            answer("budget", st),
            json!({
                "frame": 9,
                "threads": { "total_cores": 10, "job_threads": 9 },
                "memory": {
                    "total_ram_mib": 65536,
                    "budget_mib": 16384,
                    "overridden": true,
                    "rss_mib": 512,
                },
            })
        );
    }

    #[test]
    fn budget_before_start_is_not_ready() {
        assert!(ask(WorldSnapshot::default(), "budget").is_err());
    }

    #[test]
    fn assets_lists_discriminant_and_count() {
        let st = WorldSnapshot {
            frame: 1,
            assets: vec![AssetEntry {
                discriminant: 5,
                count: 12,
            }],
            ..Default::default()
        };
        let r = answer("assets", st);
        assert_eq!(r["assets"][0]["discriminant"], 5);
        assert_eq!(r["assets"][0]["count"], 12);
    }

    #[test]
    fn names_returns_id_table() {
        let st = WorldSnapshot {
            names: Arc::new(vec!["hero".into(), "floor".into()]),
            ..Default::default()
        };
        assert_eq!(answer("names", st)["names"][1], "floor");
    }

    #[test]
    fn streaming_pools_are_null_when_absent() {
        let r = answer("streaming", WorldSnapshot::default());
        assert!(r["texture"].is_null());
        assert!(r["chunk"].is_null());
        assert!(r["planet"].is_null());
        assert!(r["pressure"].is_null());
    }

    #[test]
    fn streaming_reports_populated_pools() {
        let st = WorldSnapshot {
            frame: 9,
            streaming: StreamingStats {
                texture: Some((10, 2, 1)),
                mesh: Some((4, 0, 3)),
                chunk: Some((7, 5)),
                planet: Some((300, 12)),
                texture_bytes: Some((2048, 4096)),
                mesh_bytes: Some((1024, 0)),
                chunk_bytes: Some((3072, 8192)),
            },
            ..Default::default()
        };
        let r = answer("streaming", st);
        assert_eq!(r["frame"], 9);
        assert_eq!(
            r["texture"],
            json!({
                "resident": 10,
                "pending": 2,
                "unloaded": 1,
                "resident_bytes": 2048,
                "byte_budget": 4096,
            })
        );
        // A 0 byte_budget flags a count-only pool.
        assert_eq!(r["mesh"]["byte_budget"], 0);
        assert_eq!(r["planet"], json!({ "resident": 300, "pending": 12 }));
        assert_eq!(
            r["chunk"],
            json!({
                "resident": 7,
                "pending": 5,
                "resident_bytes": 3072,
                "byte_budget": 8192,
            })
        );
    }

    #[test]
    fn streaming_reports_ram_back_off_pressure() {
        let st = WorldSnapshot {
            streaming_pressure: Some(PressureSnapshot {
                rss_bytes: 900,
                budget_bytes: 1000,
                under_pressure: true,
            }),
            ..Default::default()
        };
        assert_eq!(
            answer("streaming", st)["pressure"],
            json!({ "rss_bytes": 900, "budget_bytes": 1000, "under_pressure": true })
        );
    }

    #[test]
    fn profile_reports_system_timings() {
        let st = WorldSnapshot {
            profile_systems: vec![("GraphicsSystem".into(), 1234)],
            ..Default::default()
        };
        let r = answer("profile", st);
        assert_eq!(r["systems"][0]["name"], "GraphicsSystem");
        assert_eq!(r["systems"][0]["micros"], 1234);
        assert!(r["render"]["passes"].is_array());
        assert_eq!(r["render"]["gpu_wait_us"], 0);
        // An unsampled build omits the alloc fields rather than reporting
        // zeroes that read as "this frame allocated nothing".
        assert!(r["systems"][0].get("allocs").is_none());
        assert!(r["frame_allocs"].is_null());
    }

    #[test]
    fn profile_reports_fan_outs_for_the_render_side_and_each_system() {
        let timing = FanOutTiming {
            wall_us: 2_000,
            first_job_us: 900,
            job_sum_us: 1_200,
            longest_job_us: 300,
            tail_us: 250,
        };
        let st = WorldSnapshot {
            profile_systems: vec![("PhysicsSystem".into(), 10), ("BehaviorSystem".into(), 900)],
            profile_fan_outs: vec![("BehaviorSystem".into(), timing)],
            profile_render: RenderStats {
                recording_fan_out: timing,
                packing_fan_out: timing,
                ..Default::default()
            },
            ..Default::default()
        };
        let r = answer("profile", st);
        let expected = json!({
            "wall_us": 2_000,
            "first_job_us": 900,
            "job_sum_us": 1_200,
            "longest_job_us": 300,
            "tail_us": 250,
        });
        assert_eq!(r["render"]["recording_fan_out"], expected);
        assert_eq!(r["render"]["packing_fan_out"], expected);
        assert!(r["systems"][0].get("fan_out").is_none());
        assert_eq!(r["systems"][1]["fan_out"], expected);
    }

    #[test]
    fn profile_reports_alloc_counts_when_sampled() {
        let st = WorldSnapshot {
            profile_systems: vec![("SpawnSystem".into(), 10), ("GraphicsSystem".into(), 1234)],
            profile_allocs: vec![("SpawnSystem".into(), 0), ("GraphicsSystem".into(), 17)],
            profile_frame_allocs: Some(29),
            ..Default::default()
        };
        let r = answer("profile", st);
        assert_eq!(r["frame_allocs"], 29);
        assert_eq!(r["systems"][0]["allocs"], 0);
        assert_eq!(r["systems"][1]["allocs"], 17);
    }

    // Every kind is listed with where it was counted, and a kind whose
    // triangles are not counted reports null rather than zero.
    #[test]
    fn profile_reports_content_counts_with_where_they_were_counted() {
        use concinnity_engine::profile::ContentCounts;
        // A backend that counts nothing reports null, never zeros.
        let uncounted = answer("profile", WorldSnapshot::default());
        assert!(uncounted["render"]["content"].is_null());
        let mut content = ContentCounts::default();
        content.main[ContentKind::Static as usize] = ContentCount::new(40, 9_000);
        content.shadow[ContentKind::Grass as usize] = ContentCount::new(3, 0);
        content.shadow_views = 3;
        let st = WorldSnapshot {
            profile_render: RenderStats {
                content: Some(content),
                ..Default::default()
            },
            ..Default::default()
        };
        let r = answer("profile", st);
        let content = &r["render"]["content"];
        assert_eq!(content["shadow_views"], 3);
        assert_eq!(
            content["main"][ContentKind::Static as usize],
            json!({ "kind": "static", "draws": 40, "triangles": 9_000, "counted": "pre-cull" })
        );
        assert_eq!(
            content["shadow"][ContentKind::Grass as usize],
            json!({ "kind": "grass", "draws": 3, "triangles": null, "counted": "drawn" })
        );
        assert_eq!(
            content["main"].as_array().map(Vec::len),
            Some(ContentKind::COUNT)
        );
    }

    #[test]
    fn profile_reports_only_the_populated_render_passes() {
        let mut render = RenderStats {
            draw_calls: 128,
            objects: 64,
            ..Default::default()
        };
        render.pass_times_us[0] = ("shadow", 900);
        let st = WorldSnapshot {
            profile_render: render,
            ..Default::default()
        };
        let r = answer("profile", st);
        assert_eq!(r["render"]["draw_calls"], 128);
        assert_eq!(r["render"]["objects"], 64);
        assert_eq!(
            r["render"]["passes"],
            json!([{ "name": "shadow", "micros": 900 }])
        );
    }

    #[test]
    fn camera_get_reports_the_pose_after_the_frame() {
        let st = WorldSnapshot {
            frame: 2,
            camera: Some(CameraSnapshot {
                position: [1.0, 2.0, 3.0],
                yaw: 0.5,
                pitch: -0.25,
                fov_y_degrees: 60.0,
                near: 0.125,
                view_distance: None,
            }),
            ..Default::default()
        };
        assert_eq!(
            answer("camera-get", st),
            json!({
                "frame": 2,
                "position": [1.0, 2.0, 3.0],
                "yaw": 0.5,
                "pitch": -0.25,
                "fov_y_degrees": 60.0,
                "near": 0.125,
                "view_distance": null,
            })
        );
    }

    #[test]
    fn camera_get_errors_when_absent() {
        assert!(ask(WorldSnapshot::default(), "camera-get").is_err());
    }

    #[test]
    fn shutdown_cancels_the_attached_token() {
        let token = ShutdownToken::new();
        let st = WorldSnapshot {
            shutdown_token: Some(token.clone()),
            ..Default::default()
        };
        assert_eq!(answer("shutdown", st), json!({ "shutdown": true }));
        assert!(token.is_canceled(), "the run loop's token must be canceled");
    }

    #[test]
    fn a_handle_the_snapshot_has_not_captured_is_an_error() {
        for verb in ["shutdown", "reload-shaders", "reload-assets"] {
            assert!(ask(WorldSnapshot::default(), verb).is_err(), "{verb}");
        }
    }

    #[test]
    fn reload_shaders_flips_the_captured_flag() {
        let flag = Arc::new(AtomicBool::new(false));
        let st = WorldSnapshot {
            shader_reload: Some(Arc::clone(&flag)),
            ..Default::default()
        };
        assert_eq!(
            answer("reload-shaders", st),
            json!({ "reload_queued": true })
        );
        assert!(flag.load(Ordering::SeqCst));
    }

    #[test]
    fn reload_assets_requests_every_reload() {
        let signals = Arc::new(ReloadSignals::default());
        let st = WorldSnapshot {
            reload: Some(Arc::clone(&signals)),
            ..Default::default()
        };
        assert_eq!(
            answer("reload-assets", st),
            json!({ "reload_queued": true })
        );
        assert!(signals.take_assets());
        assert!(signals.take_world());
        assert!(signals.take_shaders().all);
        assert!(signals.take_sdf_volumes().all);
        assert!(signals.take_animations());
    }
}
