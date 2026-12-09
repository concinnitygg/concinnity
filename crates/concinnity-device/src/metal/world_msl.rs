// The metallibs an export ships for a world's own programs. The cook stores a
// `Shader` or `SdfVolume` program as MSL text, so each metallib is named by the
// text it was compiled from, whichever asset carries it.

use std::collections::BTreeMap;

use concinnity_core::platform::Platform;
use concinnity_engine::components::ShaderPrograms;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::shader::programs::{raymarch, surface};
use concinnity_engine::render::shader::source::source_digest;

use super::msl_cache::msl_text;
use super::pipeline::gated_entry;
use crate::shader::shipped::{Compile, Planned, Shipped, lookup};
use crate::shader::world_programs::{WorldField, WorldPrograms};

fn artifact_name(msl: &str) -> String {
    format!("world/{:016x}", source_digest(msl))
}

// The metallib an export shipped for the cooked text `msl`, if any.
pub(super) fn shipped(msl: &str) -> Option<Shipped<'static>> {
    lookup(Platform::Metal, &artifact_name(msl))
}

// Every Metal program `world` stores, once each, for an export to ship. Errors
// name text several assets share by the first of them.
pub(crate) fn shipped_plan(world: &WorldPrograms) -> RenderResult<Vec<Planned>> {
    let mut plan = BTreeMap::new();
    let shaders = world.shaders.iter().flat_map(shader_artifacts);
    let fields = world.fields.iter().flat_map(field_artifacts);
    for (label, artifact) in shaders.chain(fields) {
        let source = msl_text(artifact, &label)?;
        plan.entry(artifact_name(source))
            .or_insert_with(|| (label, source.to_string()));
    }
    Ok(plan
        .into_iter()
        .map(|(name, (label, source))| Planned {
            name,
            label,
            source,
            compile: Compile::Msl,
        })
        .collect())
}

// The stored artifacts a Metal player takes from `shader`, each labeled by asset
// and entry. A payload can hold other platforms' artifacts too, which digest
// differently.
fn shader_artifacts(shader: &ShaderPrograms) -> impl Iterator<Item = (String, &[u8])> {
    surface::ALL.iter().filter_map(|program| {
        let source = surface::source(program, Platform::Metal, &shader.sources());
        let artifact = shader.artifact(program.entry, source_digest(&source))?;
        let label = format!("Shader '{}' {}", shader.name, gated_entry(program));
        Some((label, artifact))
    })
}

fn field_artifacts(field: &WorldField) -> impl Iterator<Item = (String, &[u8])> {
    let programs = &field.programs;
    raymarch::ALL.iter().filter_map(|program| {
        let source = raymarch::source(program.family, Platform::Metal, programs.field.as_file());
        let artifact = programs.artifact(program.entry, source_digest(&source))?;
        let label = format!("SdfVolume '{}' {}", field.name, program.entry);
        Some((label, artifact))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    use concinnity_engine::components::ShaderSource;
    use concinnity_engine::render::sdf::programs::SdfPrograms;
    use concinnity_engine::render::shader::compiled::CompiledProgram;

    use crate::shader::shipped::{ShippedSet, use_shipped_shader_bytes};

    fn file(text: &str) -> ShaderSource {
        ShaderSource {
            path: "shaders/own.hlsl".to_string(),
            text: text.to_string(),
        }
    }

    // A Shader cooked for `platforms`, each artifact naming its platform and program.
    fn shader(platforms: &[Platform]) -> ShaderPrograms {
        let mut shader = ShaderPrograms {
            name: "wall".to_string(),
            fragment: file("// shade"),
            ..ShaderPrograms::default()
        };
        for &platform in platforms {
            for (i, program) in surface::ALL.iter().enumerate() {
                let source = surface::source(program, platform, &shader.sources());
                shader.programs.push(CompiledProgram {
                    entry: program.entry.to_string(),
                    source_digest: source_digest(&source),
                    artifact: format!("{} shader {i}", platform.key()).into_bytes(),
                });
            }
        }
        shader
    }

    // A volume that stores only its surface family, for Metal.
    fn field() -> WorldField {
        let mut field = SdfPrograms {
            field: file("// map"),
            programs: Vec::new(),
        };
        let family = raymarch::Family::Surface;
        let source = raymarch::source(family, Platform::Metal, field.field.as_file());
        for program in raymarch::ALL.iter().filter(|p| p.family == family) {
            field.programs.push(CompiledProgram {
                entry: program.entry.to_string(),
                source_digest: source_digest(&source),
                artifact: format!("metal field {}", program.entry).into_bytes(),
            });
        }
        WorldField {
            name: "blob".to_string(),
            programs: field,
        }
    }

    fn sources(plan: &[Planned]) -> Vec<&str> {
        let mut sources: Vec<&str> = plan.iter().map(|p| p.source.as_str()).collect();
        sources.sort_unstable();
        sources
    }

    #[test]
    fn the_plan_is_every_metal_program_the_world_stores() {
        let world = WorldPrograms {
            shaders: vec![shader(&[Platform::Vulkan, Platform::Metal])],
            fields: vec![field()],
        };
        let plan = shipped_plan(&world).expect("the artifacts are text");
        let mut expected: Vec<String> = (0..surface::ALL.len())
            .map(|i| format!("metal shader {i}"))
            .chain(
                field()
                    .programs
                    .programs
                    .iter()
                    .map(|p| format!("metal field {}", p.entry)),
            )
            .collect();
        expected.sort_unstable();
        assert_eq!(sources(&plan), expected);
        for planned in &plan {
            assert_eq!(planned.name, artifact_name(&planned.source));
            assert!(matches!(planned.compile, Compile::Msl));
        }
        let labels: BTreeSet<&str> = plan.iter().map(|p| p.label.as_str()).collect();
        assert_eq!(labels.len(), plan.len(), "two programs share a label");
        let canopy = surface::MAIN_FRAGMENT_CANOPY_DAYLIGHT;
        let gated = format!("Shader 'wall' {} {}", canopy.entry, canopy.gates.join(" "));
        for label in [
            "Shader 'wall' vertex_main_bindless",
            "SdfVolume 'blob' raymarch_vertex",
            &gated,
        ] {
            assert!(labels.contains(label), "{label} not in {labels:?}");
        }
    }

    #[test]
    fn text_two_assets_share_ships_once() {
        let one = WorldPrograms {
            shaders: vec![shader(&[Platform::Metal])],
            fields: Vec::new(),
        };
        let two = WorldPrograms {
            shaders: vec![shader(&[Platform::Metal]), shader(&[Platform::Metal])],
            fields: Vec::new(),
        };
        let plan = |world| shipped_plan(world).expect("the artifacts are text");
        assert_eq!(sources(&plan(&two)), sources(&plan(&one)));
    }

    #[test]
    fn a_world_with_no_shaders_of_its_own_plans_nothing() {
        let plan = shipped_plan(&WorldPrograms::default()).expect("nothing to refuse");
        assert!(plan.is_empty());
    }

    #[test]
    fn an_artifact_that_is_not_text_is_refused_by_asset_and_entry() {
        let mut shader = shader(&[Platform::Metal]);
        shader.programs[0].artifact = vec![0xff, 0xfe];
        let world = WorldPrograms {
            shaders: vec![shader],
            fields: Vec::new(),
        };
        let Err(err) = shipped_plan(&world) else {
            panic!("bytes that are not UTF-8 were planned");
        };
        let label = format!("Shader 'wall' {}", surface::ALL[0].entry);
        assert!(err.to_string().contains(&label), "{err}");
    }

    // A player finds each planned program by its text alone, and edited text
    // finds nothing.
    #[test]
    fn a_shipped_metallib_is_found_by_its_exact_text() {
        concinnity_testing::own_process();
        let world = WorldPrograms {
            shaders: vec![shader(&[Platform::Metal])],
            fields: vec![field()],
        };
        let plan = shipped_plan(&world).expect("the artifacts are text");
        let metallib = |source: &str| format!("metallib of {source}").into_bytes();
        let mut set = ShippedSet::default();
        for planned in &plan {
            set.insert(
                Platform::Metal,
                planned.name.clone(),
                source_digest(&planned.source),
                metallib(&planned.source),
            );
        }
        use_shipped_shader_bytes(&set.encode());

        for planned in &plan {
            let msl = planned.source.as_str();
            let expected = metallib(msl);
            assert_eq!(
                shipped(msl),
                Some((source_digest(msl), expected.as_slice()))
            );
            assert_eq!(shipped(&format!("{msl} edited")), None);
        }
    }
}
