//! Scene-import schema.

use concinnity_engine::components::Scene;
use concinnity_engine::ecs::NameRef;

/// Imports a 3D scene file as a single declaration.
///
/// One `SceneImport` stands in for the whole asset graph a scene file
/// describes: its [Texture](#texture)s, [Material](#material)s,
/// [Mesh](#mesh)es, [Model](#model)s, and [Prop](#prop)s, plus a
/// [`SkinnedMesh`](#skinnedmesh) and its [Animation](#animation)s for each
/// rigged part. A glTF file's lights and repeated meshes become
/// [`DirectionalLight`](#directionallight)s, [`PointLight`](#pointlight)s,
/// [`SpotLight`](#spotlight)s and [`InstancedProp`](#instancedprop)s. The build
/// expands the import into those concrete assets, so the authored file stays
/// small and human-editable while the full graph lives in the lock file and
/// compiled blob. Geometry and texture pixels are never inlined into a .jsonl
/// file.
///
/// Supported `source` formats: `.fbx`, `.glb` and `.gltf`. The build warns about
/// each feature of a glTF file it leaves out.
///
/// **Generated names** are prefixed with the import's own asset `name`
/// (`<name>_mat_0`, `<name>_prim_0`, `<name>_model_0`, ...), so they never
/// clash with hand-authored assets. Because they only appear in the lock file
/// and blob, you never reference them by hand.
///
/// **Hierarchy:** each prop keeps its place under its `parent`, so moving one
/// moves everything the file hung from it. A node that only groups others becomes
/// a prop that draws nothing.
///
/// **Scene:** set `scene` to the [Scene](#scene) the imported props belong to.
/// Left empty they belong to no scene, which makes them visible in every one.
/// Imported lights and instanced props belong to no scene either way.
///
/// **Lights:** a light's `intensity` is the file's own number, in lux for a
/// directional light and candela for the others, times `light_intensity_scale`.
/// A file lit in real-world units can look far too bright; a scale below 1 dims
/// its lights and leaves the rest of the world alone. A light the file gives no
/// range reaches until it has faded to 0.01 lux, and at most twice its distance
/// to the scene's farthest corner.
///
/// **Hidden nodes:** the geometry and lights of a node a glTF file hides, and of
/// every node under it, are left out. A camera there still counts.
///
/// **Camera:** the first perspective camera of a glTF file becomes the
/// [`Camera3D`](#camera3d). For any other file the import frames one to the
/// scene's bounds, so a freshly imported scene is immediately viewable. Either
/// way the fly speed is scaled to the scene's size. The camera is suppressed when
/// the world already declares a `Camera3D` (yours wins) or when `emit_camera` is
/// set to `false`.
///
/// ```rust
/// # use concinnity_cook::authoring::registry::build_only::SceneImport;
/// SceneImport {
///     source: "assets/Bistro/BistroExterior.fbx".into(),
///     texture_max_size: 512,
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct SceneImport {
    /// Path to the scene file, relative to the root of the file holding the
    /// line. `.fbx`, `.glb` or `.gltf`.
    #[asset(file)]
    pub source: String,
    /// [Scene](#scene) the generated [Prop](#prop)s belong to. Empty leaves
    /// them unbound, which makes them visible in every scene.
    pub scene: NameRef<Scene>,
    /// Ceiling on the longest edge of each imported texture, in pixels. Large
    /// source maps (2K-4K) are box-filtered down so the compiled scene, which
    /// stores uncompressed pixels, stays within a sane memory budget. `0` keeps
    /// each texture at its source resolution.
    pub texture_max_size: u32,
    /// Emissive factor applied to a material that carries an emissive map. Scene
    /// files often ship a zero emissive factor that would cancel the map, so a
    /// textured emissive gets this punchy factor instead.
    pub emissive_map_strength: f32,
    /// Multiplies the intensity of every imported light. `0` or more; `1` keeps
    /// the file's own intensities.
    pub light_intensity_scale: f32,
    /// Whether to emit a [`Camera3D`](#camera3d): the file's own, or one framed to
    /// the scene's bounds.
    /// Suppressed automatically when the world already declares a `Camera3D`.
    pub emit_camera: bool,
}

impl Default for SceneImport {
    fn default() -> Self {
        Self {
            source: String::new(),
            scene: NameRef::default(),
            texture_max_size: 512,
            emissive_map_strength: 3.0,
            light_intensity_scale: 1.0,
            emit_camera: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_import_emits_a_camera_so_the_scene_is_viewable_immediately() {
        // `cn add foo.glb` writes one SceneImport line, so the expansion has to
        // produce something navigable without any further authoring.
        let s = SceneImport::default();
        assert!(s.emit_camera);
        assert_eq!(s.texture_max_size, 512);
        assert_eq!(s.emissive_map_strength, 3.0);
        assert_eq!(s.light_intensity_scale, 1.0);
        assert!(s.source.is_empty());
    }

    #[test]
    fn an_authored_import_parses_and_round_trips_through_postcard() {
        let s: SceneImport = serde_json::from_str(
            r#"{"source":"bistro.fbx","texture_max_size":2048,
                "emissive_map_strength":1.0,"light_intensity_scale":0.25,
                "emit_camera":false}"#,
        )
        .unwrap();
        assert_eq!(s.source, "bistro.fbx");
        assert!(!s.emit_camera);

        let bytes = postcard::to_allocvec(&s).unwrap();
        let back: SceneImport = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back.texture_max_size, 2048);
        assert_eq!(back.emissive_map_strength, 1.0);
        assert_eq!(back.light_intensity_scale, 0.25);
        assert!(!back.emit_camera);
    }
}
