//! Every engine program that rules out screen derivatives, checked on the
//! SPIR-V each backend's source compiles to, so one taken by an included helper,
//! by one backend's branch or by an implicit-level sample is caught as well.

use concinnity_core::platform::Platform;
use concinnity_engine::render::shader::programs::ENGINE;
use concinnity_shader::derivatives::screen_derivatives;

use super::programs::{self, Program};

#[test]
fn a_program_without_screen_derivatives_compiles_to_none() {
    concinnity_shader::require_dxc!();
    let rows: Vec<_> = ENGINE
        .iter()
        .copied()
        .flatten()
        .filter(|row| !row.screen_derivatives)
        .collect();
    assert!(!rows.is_empty(), "no program rules them out");
    let mut failures = Vec::new();
    for row in rows {
        let program = Program { row, splices: &[] };
        for platform in Platform::ALL
            .into_iter()
            .filter(|platform| super::compiles_for(&program, *platform))
        {
            let target = programs::layout_target(platform);
            let found = programs::compiled(&program, platform, target)
                .and_then(|spirv| screen_derivatives(&spirv));
            let at = format!("{} ({})", row.label, platform.key());
            match found {
                Ok(found) if found.is_empty() => {}
                Ok(found) => failures.push(format!("{at}: {}", found.join(", "))),
                Err(e) => failures.push(format!("{at}: {e}")),
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
