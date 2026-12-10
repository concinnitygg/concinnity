//! Every engine program that rules out screen derivatives, checked on the
//! SPIR-V each backend's source compiles to, so one taken by an included helper,
//! by one backend's branch or by an implicit-level sample is caught as well.

use concinnity_core::platform::Platform;
use concinnity_engine::render::shader::programs::ENGINE;
use concinnity_shader::derivatives::screen_derivatives;

use super::programs::{self, Program};

#[test]
fn a_program_without_screen_derivatives_compiles_to_none() {
    use rayon::prelude::*;
    concinnity_shader::require_dxc!();
    let ruled_out: Vec<_> = ENGINE
        .iter()
        .copied()
        .flatten()
        .filter(|row| !row.screen_derivatives)
        .map(|row| Program { row, splices: &[] })
        .collect();
    assert!(!ruled_out.is_empty(), "no program rules them out");
    let jobs: Vec<_> = ruled_out
        .iter()
        .flat_map(|program| {
            Platform::ALL
                .into_iter()
                .filter(|platform| super::compiles_for(program, *platform))
                .map(move |platform| (program, platform))
        })
        .collect();
    let failures: Vec<String> = jobs
        .par_iter()
        .filter_map(|&(program, platform)| {
            let target = programs::layout_target(platform);
            let found = programs::compiled(program, platform, target)
                .and_then(|spirv| screen_derivatives(&spirv));
            let at = format!("{} ({})", program.row.label, platform.key());
            match found {
                Ok(found) if found.is_empty() => None,
                Ok(found) => Some(format!("{at}: {}", found.join(", "))),
                Err(e) => Some(format!("{at}: {e}")),
            }
        })
        .collect();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
