// glTF material -> Concinnity Material args. Split out of the scene expansion
// so the mapping is exercised on its own; see the module header of `super` for
// the field-by-field correspondence.

use serde_json::{Map, Value};

// glTF's default `alphaCutoff` when `alphaMode` is MASK and the field is absent.
const DEFAULT_ALPHA_CUTOFF: f32 = 0.5;

// How a file's materials read each of its images, by image index. glTF encodes
// the base color and emissive textures as sRGB and every other one as linear
// data.
pub(super) struct ImageUses(Vec<ImageUse>);

#[derive(Clone, Copy, Default)]
struct ImageUse {
    color: bool,
    data: bool,
}

impl ImageUses {
    pub(super) fn of(doc: &gltf::Document) -> Self {
        let mut uses = vec![ImageUse::default(); doc.images().len()];
        for mat in doc.materials() {
            for texture in color_textures(&mat).into_iter().flatten() {
                uses[texture.texture().source().index()].color = true;
            }
            for texture in data_textures(&mat).into_iter().flatten() {
                uses[texture.source().index()].data = true;
            }
        }
        Self(uses)
    }

    // The Texture entries image `index` takes: each one's name, and whether it
    // is sRGB.
    pub(super) fn textures(
        &self,
        prefix: &str,
        index: usize,
    ) -> impl Iterator<Item = (String, bool)> {
        let ImageUse { color, data } = self.0[index];
        let second = (color && data).then(|| (self.color_name(prefix, index), true));
        std::iter::once((data_name(prefix, index), color && !data)).chain(second)
    }

    // The name of the Texture entry that holds image `index` as color.
    fn color_name(&self, prefix: &str, index: usize) -> String {
        let name = data_name(prefix, index);
        if self.0[index].data {
            format!("{name}_color")
        } else {
            name
        }
    }
}

// The name of the Texture entry that holds image `index` as data, or as color
// where nothing reads it as data.
fn data_name(prefix: &str, index: usize) -> String {
    format!("{prefix}_tex_{index}")
}

fn color_textures<'a>(mat: &gltf::Material<'a>) -> [Option<gltf::texture::Info<'a>>; 2] {
    [
        mat.pbr_metallic_roughness().base_color_texture(),
        mat.emissive_texture(),
    ]
}

fn data_textures<'a>(mat: &gltf::Material<'a>) -> [Option<gltf::Texture<'a>>; 2] {
    [
        mat.normal_texture().map(|t| t.texture()),
        mat.pbr_metallic_roughness()
            .metallic_roughness_texture()
            .map(|t| t.texture()),
    ]
}

// Each texture of the material that is imported, with the UV set it samples.
pub(super) fn imported_textures<'a>(
    mat: &gltf::Material<'a>,
) -> impl Iterator<Item = (gltf::Texture<'a>, u32)> {
    let pbr = mat.pbr_metallic_roughness();
    [
        pbr.base_color_texture()
            .map(|t| (t.texture(), t.tex_coord())),
        mat.normal_texture().map(|t| (t.texture(), t.tex_coord())),
        pbr.metallic_roughness_texture()
            .map(|t| (t.texture(), t.tex_coord())),
        mat.emissive_texture().map(|t| (t.texture(), t.tex_coord())),
    ]
    .into_iter()
    .flatten()
}

// The UV sets other than 0 that the material's imported textures sample. The
// mesh readers only fill set 0.
pub(super) fn extra_uv_sets(mat: &gltf::Material<'_>) -> Vec<u32> {
    let mut sets: Vec<u32> = imported_textures(mat)
        .map(|(_, set)| set)
        .filter(|&set| set != 0)
        .collect();
    sets.sort_unstable();
    sets.dedup();
    sets
}

// The Material args of `mat`, naming the Texture entries `images` gives the
// file's images.
pub(super) fn map_material(
    prefix: &str,
    mat: &gltf::Material<'_>,
    images: &ImageUses,
) -> Map<String, Value> {
    let pbr = mat.pbr_metallic_roughness();
    let mut args = Map::new();

    for (field, texture) in ["albedo", "emissive_map"]
        .into_iter()
        .zip(color_textures(mat))
    {
        if let Some(info) = texture {
            let index = info.texture().source().index();
            args.insert(field.into(), images.color_name(prefix, index).into());
        }
    }
    // glTF packs metallic-roughness as G = roughness, B = metalness, exactly the
    // channels `Material::orm_map` reads.
    for (field, texture) in ["normal_map", "orm_map"]
        .into_iter()
        .zip(data_textures(mat))
    {
        if let Some(texture) = texture {
            let index = texture.source().index();
            args.insert(field.into(), data_name(prefix, index).into());
        }
    }

    let base_color = pbr.base_color_factor();
    args.insert(
        "tint".to_string(),
        serde_json::json!([base_color[0], base_color[1], base_color[2]]),
    );
    args.insert(
        "metallic".to_string(),
        serde_json::json!(pbr.metallic_factor()),
    );
    args.insert(
        "roughness".to_string(),
        serde_json::json!(pbr.roughness_factor()),
    );
    let e = mat.emissive_factor();
    args.insert(
        "emissive_factor".to_string(),
        serde_json::json!([e[0], e[1], e[2]]),
    );

    // MASK is the cutout mode the opaque pass can honor with a discard. BLEND
    // stays unmapped: Concinnity's `transparent` means refracting glass, which
    // is not what a blended leaf card or decal wants.
    if mat.alpha_mode() == gltf::material::AlphaMode::Mask {
        args.insert(
            "alpha_cutoff".to_string(),
            serde_json::json!(mat.alpha_cutoff().unwrap_or(DEFAULT_ALPHA_CUTOFF)),
        );
    }

    args
}

#[cfg(test)]
mod tests {
    use super::*;

    // Four images so every consumed slot can bind a distinct one and the
    // assertions can tell them apart.
    fn material_doc(materials: &str) -> gltf::Gltf {
        let json = format!(
            r#"{{
  "asset": {{"version": "2.0"}},
  "materials": [{materials}],
  "textures": [{{"source": 0}}, {{"source": 1}}, {{"source": 2}}, {{"source": 3}}],
  "images": [{{"uri": "a.png"}}, {{"uri": "b.png"}}, {{"uri": "c.png"}}, {{"uri": "d.png"}}]
}}"#
        );
        gltf::Gltf::from_slice(json.as_bytes()).expect("parse gltf")
    }

    fn map_first(materials: &str) -> Map<String, Value> {
        let doc = material_doc(materials);
        let mat = doc.document.materials().next().expect("one material");
        map_material("scn", &mat, &ImageUses::of(&doc.document))
    }

    #[test]
    fn packed_metallic_roughness_and_emissive_textures_bind_to_their_material_fields() {
        let mapped = map_first(
            r#"{
              "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 1}
              },
              "normalTexture": {"index": 2},
              "emissiveTexture": {"index": 3},
              "emissiveFactor": [1.0, 1.0, 1.0]
            }"#,
        );
        assert_eq!(mapped["albedo"], "scn_tex_0");
        assert_eq!(mapped["orm_map"], "scn_tex_1");
        assert_eq!(mapped["normal_map"], "scn_tex_2");
        assert_eq!(mapped["emissive_map"], "scn_tex_3");
        assert_eq!(
            mapped["emissive_factor"],
            serde_json::json!([1.0, 1.0, 1.0])
        );
    }

    #[test]
    fn an_occlusion_texture_is_dropped_rather_than_packed_into_the_orm_red_channel() {
        let mapped = map_first(
            r#"{
              "pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 1}},
              "occlusionTexture": {"index": 2}
            }"#,
        );
        // The ORM map is the metallic-roughness image; occlusion never binds,
        // because ambient occlusion comes from the screen-space pass.
        assert_eq!(mapped["orm_map"], "scn_tex_1");
        assert!(!mapped.contains_key("occlusion_map"));
        assert!(
            mapped.values().all(|v| v.as_str() != Some("scn_tex_2")),
            "the occlusion image must not be bound to any field: {mapped:?}"
        );
    }

    #[test]
    fn occlusion_sharing_the_metallic_roughness_image_still_binds_only_that_image_once() {
        let mapped = map_first(
            r#"{
              "pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 1}},
              "occlusionTexture": {"index": 1}
            }"#,
        );
        assert_eq!(mapped["orm_map"], "scn_tex_1");
        assert_eq!(
            mapped
                .values()
                .filter(|v| v.as_str() == Some("scn_tex_1"))
                .count(),
            1
        );
    }

    #[test]
    fn alpha_mode_mask_carries_its_cutoff_and_falls_back_to_the_gltf_default() {
        let explicit = map_first(r#"{"alphaMode": "MASK", "alphaCutoff": 0.25}"#);
        assert_eq!(explicit["alpha_cutoff"], serde_json::json!(0.25));

        let defaulted = map_first(r#"{"alphaMode": "MASK"}"#);
        assert_eq!(defaulted["alpha_cutoff"], serde_json::json!(0.5));
    }

    #[test]
    fn opaque_and_blend_materials_leave_the_cutoff_unset_so_it_stays_disabled() {
        // No `alpha_cutoff` arg means the Material default of 0.0 applies, which
        // disables the test. BLEND is deliberately not mapped onto `transparent`:
        // that field means refracting glass.
        for materials in [
            r#"{"alphaMode": "OPAQUE"}"#,
            r#"{"alphaMode": "BLEND"}"#,
            r"{}",
        ] {
            let mapped = map_first(materials);
            assert!(
                !mapped.contains_key("alpha_cutoff"),
                "{materials} must not set a cutoff"
            );
            assert!(!mapped.contains_key("transparent"));
            assert!(!mapped.contains_key("see_through"));
        }
    }

    #[test]
    fn extra_uv_sets_lists_each_set_past_the_first_once() {
        let doc = material_doc(
            r#"{
              "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0, "texCoord": 1},
                "metallicRoughnessTexture": {"index": 1, "texCoord": 1}
              },
              "emissiveTexture": {"index": 2, "texCoord": 2},
              "normalTexture": {"index": 3}
            }"#,
        );
        let mat = doc.document.materials().next().expect("one material");
        assert_eq!(extra_uv_sets(&mat), vec![1, 2]);
    }

    #[test]
    fn scalar_factors_map_onto_the_pbr_subset() {
        let mapped = map_first(
            r#"{
              "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.25, 0.125, 1.0],
                "metallicFactor": 0.75,
                "roughnessFactor": 0.375
              },
              "emissiveFactor": [0.25, 0.5, 0.75]
            }"#,
        );
        assert_eq!(mapped["tint"], serde_json::json!([0.5, 0.25, 0.125]));
        assert_eq!(mapped["metallic"], serde_json::json!(0.75));
        assert_eq!(mapped["roughness"], serde_json::json!(0.375));
        assert_eq!(
            mapped["emissive_factor"],
            serde_json::json!([0.25, 0.5, 0.75])
        );
    }
}
