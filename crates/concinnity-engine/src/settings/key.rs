//! The typed vocabulary of every user-facing setting: cycle rows, sliders, and
//! the keyboard and gamepad rebind rows. The `snake_case` strings a world authors
//! (and a settings row's action carries) are parsed into a [`SettingKey`] once,
//! at the edge that reads them.

use crate::components::GamepadAction;
use crate::input::keymap::Bindable;

/// Which kind of settings row a [`SettingKey`] drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingKind {
    /// A row that steps through a list of option labels.
    Cycle,
    /// A row whose value is a fraction of a continuous range.
    Slider,
    /// A row that captures a keyboard key for a gameplay action.
    KeyRebind,
    /// A row that captures a gamepad button for a gameplay action.
    PadRebind,
}

macro_rules! setting_keys {
    (
        cycle { $(#[doc = $cycle_doc:literal] $cycle:ident => $cycle_str:literal,)* }
        slider { $(#[doc = $slider_doc:literal] $slider:ident => $slider_str:literal,)* }
        key_rebind { $(#[doc = $key_doc:literal] $key:ident,)* }
        pad_rebind { $(#[doc = $pad_doc:literal] $pad:ident,)* }
    ) => {
        /// A setting is a choice a player can change while the app runs, from
        /// the settings menu or the stored settings file.
        ///
        /// A setting that overrides an asset field starts from the world's
        /// authored value, and leaving it unchanged keeps that value.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, crate::ecs::Documented)]
        pub enum SettingKey {
            $(#[doc = $cycle_doc] $cycle,)*
            $(#[doc = $slider_doc] $slider,)*
            /// The keyboard binding for a gameplay action.
            KeyRebind(Bindable),
            /// The gamepad binding for a gameplay action.
            PadRebind(GamepadAction),
        }

        impl SettingKey {
            /// Every setting: the cycle rows, the sliders, then the rebinds.
            pub const ALL: [SettingKey; 69] = [
                $(SettingKey::$cycle,)*
                $(SettingKey::$slider,)*
                $(SettingKey::KeyRebind(Bindable::$key),)*
                $(SettingKey::PadRebind(GamepadAction::$pad),)*
            ];

            /// The `snake_case` key string worlds and settings-row actions use,
            /// such as `vsync`.
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(SettingKey::$cycle => $cycle_str,)*
                    $(SettingKey::$slider => $slider_str,)*
                    SettingKey::KeyRebind(action) => action.setting_key(),
                    SettingKey::PadRebind(action) => action.setting_key(),
                }
            }

            /// Which kind of row this setting drives.
            pub const fn kind(self) -> SettingKind {
                match self {
                    $(SettingKey::$cycle)|* => SettingKind::Cycle,
                    $(SettingKey::$slider)|* => SettingKind::Slider,
                    SettingKey::KeyRebind(_) => SettingKind::KeyRebind,
                    SettingKey::PadRebind(_) => SettingKind::PadRebind,
                }
            }
        }

        #[cfg(feature = "schema")]
        const _: () = {
            use crate::ecs::schema::{Body, Described, Documented, FieldType, Schema, TypeSchema, ValueSchema};

            const fn value(key: SettingKey, doc: &'static str) -> ValueSchema {
                ValueSchema { name: key.as_str(), doc: doc.trim_ascii_start() }
            }

            impl Schema for SettingKey {
                const SCHEMA: &'static TypeSchema = &TypeSchema {
                    name: "SettingKey",
                    doc: <SettingKey as Documented>::DOC,
                    body: Body::Values(&[
                        $(value(SettingKey::$cycle, $cycle_doc),)*
                        $(value(SettingKey::$slider, $slider_doc),)*
                        $(value(SettingKey::KeyRebind(Bindable::$key), $key_doc),)*
                        $(value(SettingKey::PadRebind(GamepadAction::$pad), $pad_doc),)*
                    ]),
                    default: None,
                };
            }

            impl Described for SettingKey {
                const TYPE: FieldType = FieldType::Enum(<SettingKey as Schema>::SCHEMA);
            }
        };
    };
}

setting_keys! {
    cycle {
        /// The graphics API a launch renders with.
        GraphicsApi => "graphics_api",
        /// The master graphics-quality preset.
        GraphicsQuality => "graphics_quality",
        /// Vertical sync.
        Vsync => "vsync",
        /// Windowed, borderless, or fullscreen.
        WindowMode => "window_mode",
        /// The display mode, enumerated from the display at runtime.
        Resolution => "resolution",
        /// The upscaling quality tier.
        RenderScale => "render_scale",
        /// The upscaler implementation.
        UpscaleBackend => "upscale_backend",
        /// The DLSS render preset.
        DlssPreset => "dlss_preset",
        /// The frame-rate cap.
        FpsCap => "fps_cap",
        /// The master volume.
        MasterVolume => "master_volume",
        /// The music bus volume.
        MusicVolume => "music_volume",
        /// The sound-effects bus volume.
        SfxVolume => "sfx_volume",
        /// The voice bus volume.
        VoiceVolume => "voice_volume",
        /// The anti-aliasing mode.
        AaMode => "aa_mode",
        /// The SSGI trace resolution.
        SsgiResolution => "ssgi_resolution",
        /// The SSGI rays per pixel per frame.
        SsgiRays => "ssgi_rays",
        /// The ray-traced reflection trace resolution.
        RtReflectionResolution => "rt_reflection_resolution",
        /// The reflection blur resolution.
        ReflectionBlurResolution => "reflection_blur_resolution",
        /// The shadow-map cascade resolution, or shadows off.
        ShadowMapSize => "shadow_map_size",
        /// The shadow re-render cadence.
        ShadowUpdate => "shadow_update",
        /// The shadow cascade count.
        ShadowCascades => "shadow_cascades",
        /// The scene sampler's anisotropic filtering degree.
        Anisotropy => "anisotropy",
        /// The frames buffered ahead of presentation.
        FramesInFlight => "frames_in_flight",
        /// The texture streaming pool and upload budget tier.
        TextureQuality => "texture_quality",
        /// Temporal upscaling.
        TemporalUpscaling => "temporal_upscaling",
        /// HDR display output.
        HdrDisplay => "hdr_display",
        /// The PQ transfer function for HDR output.
        HdrPq => "hdr_pq",
        /// Two-pass occlusion culling.
        OcclusionTwoPass => "occlusion_two_pass",
        /// The stats HUD master toggle.
        PerfStats => "perf_stats",
        /// The stats HUD frame-rate readout.
        ShowFps => "show_fps",
        /// The stats HUD video-memory readout.
        ShowVram => "show_vram",
        /// Screen-space ambient occlusion.
        Ssao => "ssao",
        /// Screen-space reflections.
        Ssr => "ssr",
        /// Hardware ray-traced reflections.
        RayTracedReflections => "ray_traced_reflections",
        /// Sun shadows inside ray-traced reflections.
        RtReflectionShadows => "rt_reflection_shadows",
        /// Screen-space global illumination.
        Ssgi => "ssgi",
        /// Automatic exposure adaptation.
        AutoExposure => "auto_exposure",
    }
    slider {
        /// Exposure compensation in EV.
        Exposure => "exposure",
        /// Bloom strength.
        BloomIntensity => "bloom_intensity",
        /// The luminance bloom starts at.
        BloomThreshold => "bloom_threshold",
        /// The softness of the bloom threshold.
        BloomKnee => "bloom_knee",
        /// Vignette strength.
        Vignette => "vignette",
        /// Color-grading LUT strength.
        LutStrength => "lut_strength",
        /// Image-based ambient light scale.
        AmbientIntensity => "ambient_intensity",
        /// The SSAO sample radius.
        SsaoRadius => "ssao_radius",
        /// SSAO strength.
        SsaoIntensity => "ssao_intensity",
        /// SSR strength.
        SsrIntensity => "ssr_intensity",
        /// The SSR ray length.
        SsrMaxDistance => "ssr_max_distance",
        /// SSGI strength.
        SsgiIntensity => "ssgi_intensity",
        /// The SSGI ray length.
        SsgiMaxDistance => "ssgi_max_distance",
        /// The darkest exposure auto exposure adapts to.
        AutoExposureMinEv => "auto_exposure_min_ev",
        /// The brightest exposure auto exposure adapts to.
        AutoExposureMaxEv => "auto_exposure_max_ev",
        /// How fast auto exposure adapts.
        AutoExposureSpeed => "auto_exposure_speed",
        /// Mouse look sensitivity.
        MouseSensitivity => "mouse_sensitivity",
        /// Gamepad stick look sensitivity.
        GamepadLookSensitivity => "gamepad_look_sensitivity",
        /// The gamepad stick deadzone.
        GamepadDeadzone => "gamepad_deadzone",
        /// The camera field of view.
        Fov => "fov",
    }
    key_rebind {
        /// The key that moves forward.
        Forward,
        /// The key that moves backward.
        Backward,
        /// The key that strafes left.
        Left,
        /// The key that strafes right.
        Right,
        /// The key held to move faster.
        Sprint,
        /// The key that jumps.
        Jump,
        /// The key held to go down.
        Descend,
        /// The key that interacts with the entity under the cursor.
        Interact,
    }
    pad_rebind {
        /// The gamepad button held to move faster.
        Sprint,
        /// The gamepad button that jumps.
        Jump,
        /// The gamepad button held to go down.
        Descend,
        /// The gamepad button that interacts with the entity under the cursor.
        Interact,
    }
}

impl SettingKey {
    /// The quality-feature toggles (Video "Quality" group). Each gates render
    /// work the backend sets up when effects are built, so a change rebuilds them.
    pub const QUALITY_TOGGLES: [Self; 6] = [
        Self::Ssao,
        Self::Ssr,
        Self::RayTracedReflections,
        Self::RtReflectionShadows,
        Self::Ssgi,
        Self::AutoExposure,
    ];

    /// The quality cycle knobs (Video "Quality" group). Each picks how a feature
    /// the backend builds runs, so a change rebuilds it.
    pub const QUALITY_CYCLES: [Self; 5] = [
        Self::AaMode,
        Self::SsgiResolution,
        Self::SsgiRays,
        Self::RtReflectionResolution,
        Self::ReflectionBlurResolution,
    ];

    /// The setting named by `key`, or `None` if no setting has that name.
    pub fn parse(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.as_str() == key)
    }

    /// The key strings for a list of settings, in order.
    pub const fn names<const N: usize>(keys: [Self; N]) -> [&'static str; N] {
        let mut names = [""; N];
        let mut i = 0;
        while i < N {
            names[i] = keys[i].as_str();
            i += 1;
        }
        names
    }

    /// Whether this is one of the [`QUALITY_TOGGLES`](Self::QUALITY_TOGGLES).
    pub fn is_quality_toggle(self) -> bool {
        Self::QUALITY_TOGGLES.contains(&self)
    }

    /// Whether this is one of the [`QUALITY_CYCLES`](Self::QUALITY_CYCLES).
    pub fn is_quality_cycle(self) -> bool {
        Self::QUALITY_CYCLES.contains(&self)
    }
}

impl serde::Serialize for SettingKey {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> serde::Deserialize<'de> for SettingKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let key = alloc::string::String::deserialize(d)?;
        Self::parse(&key)
            .ok_or_else(|| serde::de::Error::custom(format_args!("unknown setting {key:?}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_key_round_trips_through_its_string() {
        for key in SettingKey::ALL {
            assert_eq!(SettingKey::parse(key.as_str()), Some(key), "{key:?}");
            let json = serde_json::to_value(key).unwrap();
            assert_eq!(json, key.as_str());
            assert_eq!(serde_json::from_value::<SettingKey>(json).unwrap(), key);
        }
        assert!(serde_json::from_value::<SettingKey>("nope".into()).is_err());
    }

    #[test]
    fn key_strings_are_unique() {
        for (i, a) in SettingKey::ALL.iter().enumerate() {
            for b in &SettingKey::ALL[i + 1..] {
                assert_ne!(a.as_str(), b.as_str(), "{a:?} and {b:?}");
            }
        }
    }

    #[test]
    fn parse_rejects_names_that_are_not_settings() {
        for key in ["taa", "", "key_nope", "pad_nope", "Vsync", "vsync "] {
            assert_eq!(SettingKey::parse(key), None, "{key:?}");
        }
    }

    #[test]
    fn kind_classifies_sliders_rebinds_and_cycles() {
        let count = |kind| SettingKey::ALL.iter().filter(|k| k.kind() == kind).count();
        assert_eq!(count(SettingKind::Cycle), 37);
        assert_eq!(count(SettingKind::Slider), 20);
        assert_eq!(count(SettingKind::KeyRebind), Bindable::ALL.len());
        assert_eq!(count(SettingKind::PadRebind), GamepadAction::ALL.len());
        assert_eq!(SettingKey::BloomIntensity.kind(), SettingKind::Slider);
        assert_eq!(SettingKey::Vsync.kind(), SettingKind::Cycle);
        assert_eq!(
            SettingKey::KeyRebind(Bindable::Jump).kind(),
            SettingKind::KeyRebind
        );
        assert_eq!(
            SettingKey::PadRebind(GamepadAction::Jump).kind(),
            SettingKind::PadRebind
        );
    }

    #[test]
    fn all_holds_every_rebind_action() {
        for action in Bindable::ALL {
            assert!(SettingKey::ALL.contains(&SettingKey::KeyRebind(action)));
        }
        for action in GamepadAction::ALL {
            assert!(SettingKey::ALL.contains(&SettingKey::PadRebind(action)));
        }
    }

    #[cfg(feature = "schema")]
    #[test]
    fn the_schema_lists_every_key_in_order() {
        use crate::ecs::schema::{Body, Schema};
        let Body::Values(values) = SettingKey::SCHEMA.body else {
            panic!("SettingKey is a string enum");
        };
        let names: alloc::vec::Vec<&str> = values.iter().map(|v| v.name).collect();
        let keys: alloc::vec::Vec<&str> = SettingKey::ALL.iter().map(|k| k.as_str()).collect();
        assert_eq!(names, keys);
        assert!(
            values
                .iter()
                .all(|v| !v.doc.is_empty() && !v.doc.starts_with(' '))
        );
    }

    #[cfg(feature = "schema")]
    #[test]
    fn every_setting_is_documented() {
        use crate::ecs::schema::Documented;
        for key in SettingKey::ALL {
            assert!(!key.doc().is_empty(), "{key:?}");
        }
        assert_eq!(SettingKey::Vsync.doc(), "Vertical sync.");
    }

    #[test]
    fn names_follow_the_key_order() {
        assert_eq!(
            SettingKey::names(SettingKey::QUALITY_TOGGLES),
            [
                "ssao",
                "ssr",
                "ray_traced_reflections",
                "rt_reflection_shadows",
                "ssgi",
                "auto_exposure"
            ]
        );
    }
}
