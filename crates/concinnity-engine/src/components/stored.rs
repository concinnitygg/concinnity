//! The stored vocabulary: every type a world can hold as a component.
//!
//! Membership is the component registry's `stored` group. Named here are the ones a running world mints and the ones whose
//! runtime struct differs from the authored args it bakes from. What the cook
//! consumes instead of storing is [`super::cook`].
//!
//! This is the module `concinnity::components` globs, so a type reaches the
//! framework's runtime namespace by reaching this one.

pub use crate::app::config::FramePriority;
pub use crate::audio::bus::AudioBus;
pub use crate::audio::cue::{AudioCue, CueKind};
pub use crate::audio::emitter::{AudioEmitter, Rolloff};
pub use crate::benchmark::PlanetTour;
pub use crate::benchmark::config::{BenchmarkConfig, BenchmarkPhase, BenchmarkRoute, CameraPose};
pub use crate::defaults::engine::EngineDefaults;
pub use crate::environment::planet::{GroundCover, Planet, PlanetGround, PlanetSea};
pub use crate::environment::sky::rotation::SkyRotation;
pub use crate::environment::terrain::{GroundRule, Terrain, TerrainLayer};
pub use crate::environment::water::{WaterSurface, WaterWave};
pub use crate::environment::wind::Wind;
pub use crate::geometry::block_type::BlockType;
pub use crate::geometry::procedural_mesh::ProceduralMesh;
pub use crate::geometry::shape::{LoftSection, MeshRepeat, MeshShape, MirrorAxis};
pub use crate::geometry::voxel_chunk::VoxelChunk;
pub use crate::geometry::voxel_world::VoxelWorld;
pub use crate::input::key_binding::KeyBinding;
pub use crate::input::key_event::{KeyEvent, KeyMods, KeyPress};
pub use crate::presentation::hud::debug_hud::DebugHud;
pub use crate::presentation::hud::fps_counter::FpsCounter;
pub use crate::presentation::hud::loading_overlay::LoadingOverlay;
pub use crate::presentation::hud::stat_hud::StatHud;
pub use crate::presentation::screenshot::Screenshot;
pub use crate::presentation::ui::binding::{
    Binding, UiEmit, UiStateList, UiStateValue, UiStateValues, UiValue, ValueOp,
};
pub use crate::presentation::ui::hit_region::HitRegion;
pub use crate::presentation::ui::layout::{
    LabelBox, Layout, LayoutAlign, LayoutAnchor, LayoutChild, LayoutDirection, LayoutItem,
    LayoutSize,
};
pub use crate::presentation::ui::screen::{Screen, ScreenInput, ScreenSpace};
pub use crate::presentation::ui::scroll_panel::{ScrollGroup, ScrollPanel, ScrollRow};
pub use crate::presentation::ui::sprite::{Sprite, SpriteFit};
pub use crate::presentation::ui::text_field::TextField;
pub use crate::presentation::ui::text_label::{TextAlign, TextLabel};
pub use crate::presentation::ui::ui_state::{UiImage, UiItem};
pub use crate::presentation::ui::widgets::{
    Button, Canvas, Checkbox, Grid, Icon, IconPart, LineMark, List, ListToggle, MAX_LIST_TOGGLES,
    Menu, MenuEntry, Modal, ModalButton, ModalRects, ShownToast, Tabs, TextArea, TextLanguage,
    Toast, ToastTone, Toasts, ValueSlider, WidgetStyle,
};
pub use crate::render::config::ambient_occlusion::{AmbientOcclusion, AmbientOcclusionOverrides};
pub use crate::render::config::anti_aliasing::{
    AaMode, AntiAliasing, AntiAliasingOverrides, UpscaleQuality, UpscalerBackend,
};
pub use crate::render::config::background::{Background, BackgroundOverrides};
pub use crate::render::config::bloom::{Bloom, BloomOverrides};
pub use crate::render::config::color_grade::{ColorGrade, ColorGradeOverrides};
pub use crate::render::config::culling::{Culling, CullingOverrides};
pub use crate::render::config::display::{Display, DisplayOverrides};
pub use crate::render::config::exposure::{Exposure, ExposureOverrides};
pub use crate::render::config::frame_pacing::{FramePacing, FramePacingOverrides};
pub use crate::render::config::graphics_config::GraphicsConfig;
pub use crate::render::config::indirect_lighting::{
    IndirectLighting, IndirectLightingOverrides, IndirectTechnique,
};
pub use crate::render::config::pass_resolution::PassResolution;
pub use crate::render::config::planet_detail::{PlanetDetail, PlanetDetailOverrides};
pub use crate::render::config::reflections::{Reflections, ReflectionsOverrides};
pub use crate::render::config::relevance::{Relevance, RelevanceOverrides};
pub use crate::render::config::shadows::{ShadowUpdate, Shadows, ShadowsOverrides};
pub use crate::render::config::streaming::StreamingConfig;
pub use crate::render::config::texture_filtering::{TextureFiltering, TextureFilteringOverrides};
pub use crate::render::config::vignette::{Vignette, VignetteOverrides};
pub use crate::render::decal::Decal;
pub use crate::render::environment::atmosphere::Atmosphere;
pub use crate::render::environment::clouds::{Cloud, Weather};
pub use crate::render::environment::grass::Grass;
pub use crate::render::environment::night_sky::NightSky;
pub use crate::render::environment::volumetric_fog::VolumetricFog;
pub use crate::render::instanced_prop::{InstanceTransform, InstancedProp};
pub use crate::render::light::directional::DirectionalLight;
pub use crate::render::light::point::PointLight;
pub use crate::render::light::rect_area::RectAreaLight;
pub use crate::render::light::spot::SpotLight;
pub use crate::render::model::{Model, SubMeshRef};
pub use crate::render::particles::emitter::ParticleEmitter;
pub use crate::render::probe::prop_reflection_probe::PropReflectionProbe;
pub use crate::render::probe::reflection_probe::ReflectionProbe;
pub use crate::render::scene::{Scene, SceneTransition};
pub use crate::render::sdf::volume::SdfVolume;
pub use crate::render::shader::world_shader::{Shader, ShaderPrograms, ShaderStage};
pub use crate::render::transparent::glass_panel::GlassPanel;
pub use crate::resource::file::FileKind;
pub use crate::simulation::animation::character_shape::{
    CharacterShape, JointProportion, ResolvedSliders, ShapeSlider,
};
pub use crate::simulation::behavior::definition::{
    Behavior, BehaviorExpr, BehaviorLiteral, BehaviorLocal, BehaviorNode, BehaviorQuery,
    BehaviorSource,
};
pub use crate::simulation::behavior::variables::{VariableDecl, Variables};
pub use crate::simulation::camera::camera3d::{CameraController, FollowController, FollowDrive};
pub use crate::simulation::camera::track::{
    CameraBoom, CameraBoomKey, CameraTrack, CameraTravel, CameraTravelKey, CameraTurn,
    CameraTurnKey, Ease,
};
pub use crate::simulation::physics::buoyancy::Buoyancy;
pub use crate::simulation::physics::config::PhysicsConfig;
pub use crate::simulation::physics::drive_script::DriveKey;
pub use crate::simulation::physics::joint::{PhysicsJoint, PhysicsJointKind};
pub use crate::simulation::physics::prop_body::PropBody;
pub use crate::simulation::physics::rigid_body::RigidBody;
pub use crate::simulation::physics::rolling_drive::RollingDrive;
pub use crate::simulation::physics::trigger_volume::{TriggerFilter, TriggerVolume};
pub use crate::simulation::spawn::prop::{Prop, PropCollider, PropColliderShape};
pub use crate::story::definition::{
    Story, StoryChoice, StoryCompareOp, StoryCondition, StoryGate, StoryImage, StoryNode, StoryOp,
    StoryPage, StoryPlayback, StoryReload, StoryScaffold, StorySpeaker, StoryStage,
};
pub use crate::window::{Window, WindowMode};

pub use super::{
    Animation, AnimationBlend, AnimationBlendPoint, AnimationCondition, AnimationGraph,
    AnimationIkChain, AnimationParam, AnimationParams, AnimationState, AnimationTrack,
    AnimationTransition, AppConfig, AudioCommand, AudioOcclusionProbe, AudioTarget, BodyDynamics,
    Camera3D, CameraProbe, CharacterRig, Children, Collider, ContactEvent, ControlsCommand,
    DespawnRequest, DriveScript, EntityTarget, File, FrameInput, GamepadAction, GamepadButton,
    GamepadMap, GlobalTransform, GroundProbe, GroundProbes, Held, Hidden, Identity, InputKey,
    InteractEvent, Interactable, Keyframe, Lifetime, MeshRenderer, ModelRenderer, MorphKey,
    NavDirection, Parent, Pickup, PlayCue, PropInstance, RenderHandle, ReparentRequest,
    RollingControl, Room, RootMotionEvent, SceneCommand, SceneMember, ScreenCommand, ScreenShown,
    SettingCommand, SettingOp, SkeletonPose, SpawnRequest, SpawnedFrom, Spawner, StoryCommand,
    Transform, VisibilityRequest, VolumeEvent, WakeRequest,
};
