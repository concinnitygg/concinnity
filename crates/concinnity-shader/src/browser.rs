//! What WGSL text carries that a browser refuses on a device with no optional
//! features: immediates, an `enable` extension, a pointer into a uniform buffer
//! passed to a function (which Firefox refuses), a bind group past the four a
//! device offers, a binding sharing the push group with the push constants, an
//! array of bindings, a workgroup past 256 invocations, or more resources of
//! one kind than a stage may bind.
//! The WGSL leg refuses such output itself, so the failure names the program
//! when it compiles rather than when a page creates its pipeline.

use crate::PUSH_CONSTANT_GROUP;

// A device's bind groups without optional limits.
const BIND_GROUPS: u32 = 4;

// The invocations one workgroup may hold without optional limits.
const MAX_INVOCATIONS: u32 = 256;

// What a binding holds, as a stage's binding limits count it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Uniform,
    Storage,
    SampledTexture,
    StorageTexture,
    Sampler,
}

// The most of each kind one stage may bind without optional limits, and the
// limit's name.
const STAGE_LIMITS: [(Kind, usize, &str); 5] = [
    (
        Kind::Uniform,
        12,
        "more than 12 uniform buffers in one stage",
    ),
    (Kind::Storage, 8, "more than 8 storage buffers in one stage"),
    (
        Kind::SampledTexture,
        16,
        "more than 16 sampled textures in one stage",
    ),
    (
        Kind::StorageTexture,
        4,
        "more than 4 storage textures in one stage",
    ),
    (Kind::Sampler, 16, "more than 16 samplers in one stage"),
];

/// Why a browser would refuse `wgsl`, or `None` when none would.
pub(crate) fn refusal(wgsl: &str) -> Option<&'static str> {
    if wgsl.contains("var<immediate>") {
        Some("an immediate, which a browser takes only behind a feature")
    } else if wgsl
        .lines()
        .any(|line| line.trim_start().starts_with("enable "))
    {
        Some("an extension, which needs a device feature")
    } else if wgsl.contains("ptr<uniform") {
        Some("a pointer to a uniform buffer passed to a function, which Firefox refuses")
    } else if wgsl.contains("binding_array<") {
        Some("an array of bindings, which a browser does not offer")
    } else if invocations(wgsl).is_some_and(|n| n > MAX_INVOCATIONS) {
        Some("more than 256 invocations in one workgroup")
    } else if bindings(wgsl).any(|(group, _, _)| group >= BIND_GROUPS) {
        Some("a bind group past the four a device offers")
    } else if bindings(wgsl).any(|(group, binding, _)| group == PUSH_CONSTANT_GROUP && binding != 0)
    {
        Some("a binding in the push group beside the push constants")
    } else {
        // The text holds one entry point, so its every binding is that stage's.
        STAGE_LIMITS
            .iter()
            .find(|&&(kind, most, _)| bindings(wgsl).filter(|b| b.2 == Some(kind)).count() > most)
            .map(|&(_, _, why)| why)
    }
}

// Every `@group(g) @binding(b)` the text declares, with what it holds where
// that is a kind the limits count.
fn bindings(wgsl: &str) -> impl Iterator<Item = (u32, u32, Option<Kind>)> + '_ {
    wgsl.split("@group(").skip(1).filter_map(|rest| {
        let (group, rest) = rest.split_once(')')?;
        let (binding, rest) = rest
            .trim_start()
            .strip_prefix("@binding(")?
            .split_once(')')?;
        Some((index(group)?, index(binding)?, kind(rest)))
    })
}

// An unsigned literal, written plain or with a `u` suffix.
fn index(text: &str) -> Option<u32> {
    text.strip_suffix('u').unwrap_or(text).parse().ok()
}

// The invocations of the compute entry's workgroup, where the text has one.
fn invocations(wgsl: &str) -> Option<u32> {
    let (_, rest) = wgsl.split_once("@workgroup_size(")?;
    let (sizes, _) = rest.split_once(')')?;
    sizes
        .split(',')
        .map(|size| index(size.trim()))
        .try_fold(1u32, |total, size| total.checked_mul(size?))
}

// The kind of the `var` declaration that starts `declaration`.
fn kind(declaration: &str) -> Option<Kind> {
    let declaration = declaration.trim_start().strip_prefix("var")?;
    if declaration.starts_with("<uniform") {
        return Some(Kind::Uniform);
    }
    if declaration.starts_with("<storage") {
        return Some(Kind::Storage);
    }
    let (_, ty) = declaration.split_once(':')?;
    let ty = ty.trim_start();
    if ty.starts_with("texture_storage") {
        Some(Kind::StorageTexture)
    } else if ty.starts_with("texture_") {
        Some(Kind::SampledTexture)
    } else if ty.starts_with("sampler") {
        Some(Kind::Sampler)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_browser_refuses_is_named() {
        assert!(refusal("var<immediate> p : P;").is_some());
        assert!(refusal("enable subgroups;\nfn f() {}").is_some());
        assert!(refusal("enable f16;").is_some());
        assert!(refusal("fn f(m : ptr<uniform, mat4x4<f32>>) {}").is_some());
        assert!(refusal("@group(4) @binding(0) var t : texture_2d<f32>;").is_some());
        assert!(refusal("@group(3) @binding(1) var t : texture_2d<f32>;").is_some());
        assert!(refusal("@group(4u) @binding(0u) var t : texture_2d<f32>;").is_some());
        assert!(refusal("@group(0) @binding(0) var t : binding_array<texture_2d<f32>>;").is_some());
        assert!(refusal("@compute @workgroup_size(16u, 32u, 1u) fn main() {}").is_some());
    }

    // `declaration` at each binding of group 0 up to `count`.
    fn declared(count: u32, declaration: &str) -> String {
        (0..count)
            .map(|b| format!("@group(0) @binding({b}) {declaration}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn each_kind_is_held_to_its_stage_limit() {
        for (declaration, most) in [
            ("var<uniform> u : U;", 12),
            ("var<storage, read> s : array<u32>;", 8),
            ("var t : texture_2d_array<f32>;", 16),
            ("var t : texture_depth_2d;", 16),
            ("var t : texture_storage_2d<rgba8unorm, write>;", 4),
            ("var s : sampler_comparison;", 16),
        ] {
            assert_eq!(refusal(&declared(most, declaration)), None, "{declaration}");
            assert!(
                refusal(&declared(most + 1, declaration)).is_some(),
                "{declaration}"
            );
        }
    }

    #[test]
    fn kinds_are_counted_apart() {
        let wgsl = declared(8, "var<storage, read> s : array<u32>;")
            + &declared(12, "var<uniform> u : U;");
        assert_eq!(refusal(&wgsl), None);
    }

    #[test]
    fn what_every_browser_takes_passes() {
        assert_eq!(refusal("struct F { fog_enable : u32 }"), None);
        assert_eq!(
            refusal("@compute @workgroup_size(16u, 16u, 1u) fn main() {}"),
            None
        );
        assert_eq!(refusal("@compute @workgroup_size(64) fn main() {}"), None);
        assert_eq!(refusal("@group(3) @binding(0) var<uniform> p : P;"), None);
        assert_eq!(
            refusal("@group(0) @binding(7) var t : texture_2d<f32>;"),
            None
        );
    }
}
