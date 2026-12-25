// Build-time expansion: Surface, Sand and Dirt -> a Material and its Textures.

use crate::authoring::registry::RegisteredType;
use crate::authoring::registry::build_only::{Dirt, Sand, Surface};
use crate::build_only::expand::{asset_name, registered_type, schema_args};
use crate::compile::surface::{dirt_peak, sand_peak};
use crate::world_builder::Diagnostic;
use concinnity_engine::components::{SurfaceKind, SurfaceLook, SurfaceMap, Vocabulary};

pub(crate) fn expand_surfaces(asset_values: &mut Vec<serde_json::Value>) -> Result<(), Diagnostic> {
    let mut result = Vec::with_capacity(asset_values.len());
    for value in asset_values.drain(..) {
        let name = asset_name(&value);
        let args = value.get("args");
        let entries = match registered_type(&value) {
            Some(RegisteredType::Surface) => {
                if args.and_then(|a| a.get("look")).is_none() {
                    return Err(Diagnostic::asset(
                        RegisteredType::Surface.as_str(),
                        &name,
                        format!(
                            "missing `look`: one of {}",
                            SurfaceKind::VARIANTS.join(", ")
                        ),
                    ));
                }
                let surface: Surface = schema_args(RegisteredType::Surface, &name, args)?;
                check_ranges(&name, &surface.look)?;
                look_entries(&name, &surface)?
            }
            Some(RegisteredType::Sand) => {
                let sand: Sand = schema_args(RegisteredType::Sand, &name, args)?;
                let drawn = Drawn::new(&name, "sand", &sand.look, sand.resolution)?;
                ground_entries(&drawn, sand_peak(&sand.look), sand.look.roughness)
            }
            Some(RegisteredType::Dirt) => {
                let dirt: Dirt = schema_args(RegisteredType::Dirt, &name, args)?;
                let drawn = Drawn::new(&name, "dirt", &dirt.look, dirt.resolution)?;
                ground_entries(&drawn, dirt_peak(&dirt.look), dirt.look.roughness)
            }
            _ => vec![value],
        };
        result.extend(entries);
    }
    *asset_values = result;
    Ok(())
}

fn check_ranges(name: &str, look: &SurfaceLook) -> Result<(), Diagnostic> {
    let color = look.color.unwrap_or_default();
    for (field, values, lo, hi) in [
        ("wear", &[look.wear][..], 0.0, 1.0),
        ("size", &[look.size], 0.25, 4.0),
        ("color", &color, 0.0, 1.0),
    ] {
        if let Some(value) = values.iter().find(|v| !(lo..=hi).contains(*v)) {
            return Err(Diagnostic::asset(
                RegisteredType::Surface.as_str(),
                name,
                format!("`{field}` must be from {lo} to {hi}, got {value}"),
            ));
        }
    }
    Ok(())
}

// A look the cook draws the maps of, under the Texture field that holds it.
struct Drawn<'a> {
    name: &'a str,
    field: &'static str,
    look: serde_json::Value,
    resolution: u32,
}

impl<'a> Drawn<'a> {
    fn new(
        name: &'a str,
        field: &'static str,
        look: &impl serde::Serialize,
        resolution: u32,
    ) -> Result<Self, Diagnostic> {
        Ok(Self {
            name,
            field,
            look: serde_json::to_value(look).map_err(|e| e.to_string())?,
            resolution,
        })
    }

    fn map_name(&self, map: SurfaceMap) -> String {
        format!("{}_{}", self.name, map.as_str())
    }

    fn texture(&self, map: SurfaceMap, srgb: bool) -> serde_json::Value {
        serde_json::json!({
            "type": "Texture",
            "args": {
                "$id": self.map_name(map),
                self.field: self.look.clone(),
                "surface_map": map.as_str(),
                "resolution": self.resolution,
                "srgb": srgb,
            }
        })
    }
}

// The material of a sand or dirt and its two textures; the albedo map holds
// albedo over `peak`, which the material's tint restores.
fn ground_entries(drawn: &Drawn<'_>, peak: [f32; 3], roughness: f32) -> Vec<serde_json::Value> {
    vec![
        drawn.texture(SurfaceMap::Albedo, false),
        drawn.texture(SurfaceMap::Normal, false),
        serde_json::json!({
            "type": "Material",
            "args": {
                "$id": drawn.name,
                "albedo": drawn.map_name(SurfaceMap::Albedo),
                "normal_map": drawn.map_name(SurfaceMap::Normal),
                "tint": peak,
                "roughness": roughness,
            }
        }),
    ]
}

// The material of a ready-made surface and its three textures. Its roughness
// and metalness maps are taken as drawn.
fn look_entries(name: &str, surface: &Surface) -> Result<Vec<serde_json::Value>, Diagnostic> {
    let drawn = Drawn::new(name, "surface", &surface.look, surface.resolution)?;
    let metallic = if surface.look.look == SurfaceKind::Metal {
        1.0
    } else {
        0.0
    };
    Ok(vec![
        drawn.texture(SurfaceMap::Albedo, true),
        drawn.texture(SurfaceMap::Normal, false),
        drawn.texture(SurfaceMap::Orm, false),
        serde_json::json!({
            "type": "Material",
            "args": {
                "$id": name,
                "albedo": drawn.map_name(SurfaceMap::Albedo),
                "normal_map": drawn.map_name(SurfaceMap::Normal),
                "orm_map": drawn.map_name(SurfaceMap::Orm),
                "roughness": 1.0,
                "metallic": metallic,
            }
        }),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::components::{DirtLook, SandLook, SurfaceKind, Texture};

    #[test]
    fn a_sand_becomes_its_material_and_two_textures() {
        let mut assets = vec![
            serde_json::json!({"type": "Sand", "args": {"$id": "beach", "shells": 0.4}}),
            serde_json::json!({"type": "Logger", "args": {"$id": "other"}}),
        ];
        expand_surfaces(&mut assets).unwrap();
        let ids: Vec<&str> = assets
            .iter()
            .filter_map(|v| v["args"]["$id"].as_str())
            .collect();
        assert_eq!(ids, ["beach_albedo", "beach_normal", "beach", "other"]);

        let material = &assets[2]["args"];
        assert_eq!(assets[2]["type"], "Material");
        assert_eq!(material["albedo"], "beach_albedo");
        assert_eq!(material["normal_map"], "beach_normal");
        let look = SandLook {
            shells: 0.4,
            ..SandLook::default()
        };
        assert_eq!(material["tint"], serde_json::json!(sand_peak(&look)));

        let normal: Texture = serde_json::from_value(assets[1]["args"].clone()).unwrap();
        assert_eq!(normal.surface_map, SurfaceMap::Normal);
        assert_eq!(normal.sand, Some(look));
        assert!(normal.dirt.is_none());
        assert_eq!(normal.resolution, 1024);
    }

    #[test]
    fn a_dirt_keeps_its_look_and_resolution() {
        let mut assets = vec![serde_json::json!({
            "type": "Dirt",
            "args": {"$id": "soil", "cracks": 0.5, "resolution": 256, "roughness": 0.8}
        })];
        expand_surfaces(&mut assets).unwrap();
        let albedo: Texture = serde_json::from_value(assets[0]["args"].clone()).unwrap();
        assert_eq!(albedo.surface_map, SurfaceMap::Albedo);
        assert_eq!(albedo.resolution, 256);
        assert_eq!(albedo.dirt.map(|d| d.cracks), Some(0.5));
        assert_eq!(assets[2]["args"]["roughness"], serde_json::json!(0.8_f32));
        assert_ne!(DirtLook::default().cracks, 0.5);
    }

    #[test]
    fn a_surface_becomes_its_material_and_three_textures() {
        let mut assets = vec![serde_json::json!({
            "type": "Surface",
            "args": {"$id": "crate_wood", "look": "wood", "wear": 0.6}
        })];
        expand_surfaces(&mut assets).unwrap();
        let textures: Vec<Texture> = assets[..3]
            .iter()
            .map(|v| serde_json::from_value(v["args"].clone()).unwrap())
            .collect();
        for (texture, map) in
            textures
                .iter()
                .zip([SurfaceMap::Albedo, SurfaceMap::Normal, SurfaceMap::Orm])
        {
            assert_eq!(texture.surface_map, map);
            let look = texture.surface.expect("the texture carries the look");
            assert_eq!((look.look, look.wear), (SurfaceKind::Wood, 0.6));
            // Only the color map is stored sRGB-encoded.
            assert_eq!(texture.srgb, map == SurfaceMap::Albedo);
        }
        let material = &assets[3]["args"];
        assert_eq!(material["$id"], "crate_wood");
        assert_eq!(material["orm_map"], "crate_wood_orm");
        assert_eq!(material["metallic"], serde_json::json!(0.0));
    }

    #[test]
    fn a_surface_without_a_look_lists_the_looks() {
        let mut assets = vec![serde_json::json!({"type": "Surface", "args": {"$id": "wall"}})];
        let err = expand_surfaces(&mut assets).unwrap_err().to_string();
        assert!(err.contains("wall") && err.contains("plaster"), "{err}");
    }

    #[test]
    fn a_surface_out_of_range_names_the_field() {
        for (field, value) in [
            ("wear", serde_json::json!(7)),
            ("size", serde_json::json!(-3)),
            ("color", serde_json::json!([0.2, 1.5, 0.2])),
        ] {
            let mut assets = vec![serde_json::json!({
                "type": "Surface",
                "args": {"$id": "wall", "look": "stone", field: value}
            })];
            let err = expand_surfaces(&mut assets).unwrap_err().to_string();
            assert!(err.contains("wall") && err.contains(field), "{err}");
        }
    }

    #[test]
    fn a_misspelled_field_names_the_asset() {
        let mut assets =
            vec![serde_json::json!({"type": "Sand", "args": {"$id": "beach", "shells": "lots"}})];
        let err = expand_surfaces(&mut assets).unwrap_err().to_string();
        assert!(err.contains("beach"), "{err}");
    }
}
