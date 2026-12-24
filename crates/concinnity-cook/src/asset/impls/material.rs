// A Material is a pure data resource: its baked bytes ride inline in its
// record rather than in a payload section.

use concinnity_engine::components::{Material, MaterialParams};
use serde::Deserialize;
use serde_json::Value;

use crate::asset::{BuildAsset, BuildCtx};
use crate::authoring::material_params;
use crate::authoring::world::WorldJsonlAsset;

impl BuildAsset for Material {
    fn compile_payload(args: &Value, ctx: &BuildCtx<'_>) -> std::io::Result<Vec<u8>> {
        compile_material_data(args, ctx.all_assets)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    // The Shader's `params` say which slot each of the material's names fills.
    fn dependency_args(args: &Value, ctx: &BuildCtx<'_>) -> Vec<Value> {
        if args.get("params").is_none() {
            return Vec::new();
        }
        material_params::shader_of(args, ctx.all_assets)
            .map(|shader| serde_json::json!({"params": material_params::names(&shader.args)}))
            .into_iter()
            .collect()
    }
}

// Bake a Material into its resource `data_bytes`: resolve its texture references
// to handles (the texture-handle resolver is installed before this runs) and its
// named `params` to the slots of its Shader among `assets`, apply
// the runtime validation clamps -- which no longer run via a generated `from_args`
// now that Material is a resource -- and serialize. The runtime deserializes these
// bytes straight back into a `Material` to build its material map.
fn compile_material_data(args: &Value, assets: &[WorldJsonlAsset]) -> Result<Vec<u8>, String> {
    let slots = material_params::slots(args, assets).map_err(|e| e.join("\n"))?;
    let mut mat: Material =
        Deserialize::deserialize(args).map_err(|e| format!("Material args: {e}"))?;
    mat.params = MaterialParams::Slots(slots);
    let mat = crate::authoring::validate::material(mat);
    postcard::to_allocvec(&mat).map_err(|e| format!("Material serialize: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::registry::RegisteredType;
    use crate::test_support::asset;
    use concinnity_core::platform::{Platform, PlatformSet};
    use serde_json::json;

    // Two Shaders listing the same names in another order bake one material to
    // different bytes, so they key it apart too.
    #[test]
    fn a_material_bakes_and_caches_by_its_shaders_order() {
        let shader = |names: Value| {
            let args = json!({"fragment": "x.hlsl", "params": names});
            [asset("neon", RegisteredType::Shader, args)]
        };
        let args = json!({"params": {"glow": 2.0, "speed": 3.0}});
        let bake = |assets: &[WorldJsonlAsset]| {
            let ctx = BuildCtx::new("sign", PlatformSet::single(Platform::Metal), None, assets);
            let bytes = Material::compile_payload(&args, &ctx).unwrap();
            let material: Material = postcard::from_bytes(&bytes).unwrap();
            (
                material.params.slots(),
                Material::dependency_args(&args, &ctx),
            )
        };
        let (glow_first, key) = bake(&shader(json!(["glow", "speed"])));
        let (speed_first, other_key) = bake(&shader(json!(["speed", "glow"])));
        assert_eq!(glow_first[..3], [2.0, 3.0, 0.0]);
        assert_eq!(speed_first[..3], [3.0, 2.0, 0.0]);
        assert_ne!(key, other_key);
    }
}
