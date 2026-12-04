// How a world uses each texture, from what names it. A terrain decodes its
// heightmap and its layers' density masks into its own payload, so a texture
// only terrains name never needs a GPU copy. A Sprite or a Story stage draws
// its image flat, so a texture only those name keeps its own shape where the
// scene's textures take a fixed few. Anything else that names a texture
// samples it in the scene.

use std::collections::{HashMap, HashSet};

use concinnity_engine::resource::TextureRole;

use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;

// The role of every Texture that is not a scene texture. Any string in an
// asset's args equal to a texture's id counts as a use, so a reference the
// scan cannot place keeps the texture in the scene.
pub(in crate::pipeline) fn texture_roles(
    assets: &[WorldJsonlAsset],
) -> HashMap<String, TextureRole> {
    let textures: HashSet<&str> = assets
        .iter()
        .filter(|a| a.asset_type == RegisteredType::Texture)
        .map(|a| a.id.as_str())
        .collect();
    let mut cooked = HashSet::new();
    let mut flat = HashSet::new();
    let mut sampled = HashSet::new();
    for asset in assets {
        let into = match asset.asset_type {
            RegisteredType::Terrain => &mut cooked,
            RegisteredType::Sprite | RegisteredType::Story => &mut flat,
            _ => &mut sampled,
        };
        collect_names(&asset.args, &textures, into);
    }
    let role = |name: &str| {
        if flat.contains(name) {
            TextureRole::Flat
        } else {
            TextureRole::CookOnly
        }
    };
    cooked
        .union(&flat)
        .filter(|name| !sampled.contains(*name))
        .map(|name| (name.to_string(), role(name)))
        .collect()
}

// Every string leaf of `value` that names one of `textures`.
fn collect_names<'a>(
    value: &serde_json::Value,
    textures: &HashSet<&'a str>,
    out: &mut HashSet<&'a str>,
) {
    match value {
        serde_json::Value::String(s) => {
            if let Some(&name) = textures.get(s.as_str()) {
                out.insert(name);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_names(item, textures, out);
            }
        }
        serde_json::Value::Object(fields) => {
            for field in fields.values() {
                collect_names(field, textures, out);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::fixtures::wja;
    use serde_json::json;

    fn texture(name: &str) -> WorldJsonlAsset {
        wja(name, RegisteredType::Texture, json!({ "source": "x.png" }))
    }

    fn terrain(heightmap: &str, mask: &str) -> WorldJsonlAsset {
        wja(
            "ground",
            RegisteredType::Terrain,
            json!({
                "material": "soil",
                "heightmap": heightmap,
                "layers": [{ "grass": "meadow", "density_mask": mask }],
            }),
        )
    }

    #[test]
    fn a_terrains_heightmap_and_masks_are_cook_only() {
        let assets = vec![
            texture("hills"),
            texture("patches"),
            texture("dirt"),
            terrain("hills", "patches"),
            wja(
                "soil",
                RegisteredType::Material,
                json!({ "albedo": "dirt" }),
            ),
        ];
        assert_eq!(
            texture_roles(&assets),
            HashMap::from([
                ("hills".to_string(), TextureRole::CookOnly),
                ("patches".to_string(), TextureRole::CookOnly),
            ])
        );
    }

    // A texture a terrain cooks that something else also samples stays on
    // the GPU, wherever the other reference sits.
    #[test]
    fn a_texture_another_asset_names_stays_on_the_gpu() {
        let assets = vec![
            texture("hills"),
            texture("patches"),
            terrain("hills", "patches"),
            wja(
                "rock",
                RegisteredType::Material,
                json!({ "albedo": "patches" }),
            ),
            wja(
                "splat",
                RegisteredType::Decal,
                json!({ "nested": [{ "deep": "hills" }] }),
            ),
        ];
        assert!(texture_roles(&assets).is_empty());
    }

    // Only a Texture can be cook-only: a terrain naming its Grass or Material
    // marks nothing, and a texture no terrain names keeps its record.
    #[test]
    fn only_textures_a_terrain_names_are_considered() {
        let assets = vec![
            texture("unused"),
            terrain("missing", "also_missing"),
            wja("meadow", RegisteredType::Grass, json!({})),
        ];
        assert!(texture_roles(&assets).is_empty());
    }

    // A texture only a Sprite or a Story stage draws is flat, even where a
    // terrain also reads it; a scene use anywhere keeps it in the scene.
    #[test]
    fn a_texture_only_flat_images_draw_is_flat() {
        let assets = vec![
            texture("logo"),
            texture("backdrop"),
            texture("shared"),
            texture("hills"),
            terrain("hills", "missing"),
            wja(
                "badge",
                RegisteredType::Sprite,
                json!({ "texture": "logo" }),
            ),
            wja(
                "tale",
                RegisteredType::Story,
                json!({ "nodes": [{ "bg": "backdrop" }] }),
            ),
            wja(
                "hud",
                RegisteredType::Sprite,
                json!({ "texture": "shared" }),
            ),
            wja(
                "hud_hills",
                RegisteredType::Sprite,
                json!({ "texture": "hills" }),
            ),
            wja(
                "tile",
                RegisteredType::Material,
                json!({ "albedo": "shared" }),
            ),
        ];
        assert_eq!(
            texture_roles(&assets),
            HashMap::from([
                ("logo".to_string(), TextureRole::Flat),
                ("backdrop".to_string(), TextureRole::Flat),
                ("hills".to_string(), TextureRole::Flat),
            ])
        );
    }
}
