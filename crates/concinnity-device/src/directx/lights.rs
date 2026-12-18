//! The per-light tables DirectX's passes read: the local-light, area-light and
//! spot-shadow tables and the spot slice CBVs, single UPLOAD buffers rewritten
//! in place when the lights change.

use concinnity_engine::render::backend::LightTables;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::light::lights::LightData;

use super::context::DxContext;

impl LightTables for DxContext {
    fn rewrite_light_tables(&mut self, data: &LightData) -> RenderResult<()> {
        super::draw::upload_static_records(
            &self.uniforms.local_light_buffer,
            &data.lights,
            "local-light",
        )?;
        super::draw::upload_static_records(
            &self.scene.area_light.buffer,
            &data.area_lights,
            "area-light",
        )?;
        self.spot_shadow.rewrite(&data.spot_shadows)
    }
}
