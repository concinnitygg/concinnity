//! The Rust half of a shader-struct layout check, and the comparison itself.
//!
//! A `#[repr(C)]` mirror rarely names its fields the way the shader does: the
//! shader packs `cam_pos` and `z_near` into one `float4` lane because MSL sizes a
//! `float3` at 16 bytes, while the CPU keeps them as separate members. So a
//! mirror is described as a list of lanes, each pairing a run of Rust fields
//! with the run of shader fields covering the same bytes. Both runs
//! must start at the same offset and span the same number of bytes; the Rust
//! lanes together must tile the whole struct.
//!
//! Nothing here is a hand-written number. Every expected value comes from the
//! compiled module of the shader that actually ships.

use concinnity_core::platform::Platform;
use concinnity_shader::layout::StructLayout;

// One Rust field: where `#[repr(C)]` puts it and how wide it is.
pub(super) struct RustField {
    pub name: &'static str,
    pub offset: usize,
    pub size: usize,
}

// A run of Rust fields and the run of shader fields occupying the same bytes.
// An empty `shader` run marks Rust bytes this declaration does not cover -- tail
// padding, or a field a partial view leaves out, like the bloom prefilter's
// six-float prefix of the nine-float post block. Those bytes must lie beyond
// every field the shader does declare.
pub(super) struct Lane {
    pub(crate) rust: Vec<RustField>,
    pub shader: Vec<&'static str>,
}

// One `#[repr(C)]` struct and the shader struct it must match.
pub(super) struct Mirror {
    pub(crate) rust_name: &'static str,
    pub(crate) rust_size: usize,
    pub(crate) shader_name: &'static str,
    pub lanes: Vec<Lane>,
}

// A Rust field's name, offset and width, read from the type itself. The name may
// be a path (`post.exposure`) so a mirror can reach into a nested block the
// shader declares flat.
macro_rules! rust_field {
    ($ty:ty, $($field:ident).+) => {{
        fn width<F>(_: fn(&$ty) -> &F) -> usize {
            ::core::mem::size_of::<F>()
        }
        $crate::shader_layout::mirror::RustField {
            name: stringify!($($field).+),
            offset: ::core::mem::offset_of!($ty, $($field).+),
            size: width(|v| &v.$($field).+),
        }
    }};
}

// The lane list. `field,` is the shorthand for a lane whose Rust and shader
// names match; `[a, b] => ["x"],` spells out a packed lane, and `[p] => [],`
// marks Rust-only tail padding.
macro_rules! lanes {
    ($out:ident, $ty:ty,) => {};
    ($out:ident, $ty:ty, [$($($r:ident).+),+] => [$($s:literal),*], $($rest:tt)*) => {
        $out.push($crate::shader_layout::mirror::Lane {
            rust: vec![$($crate::shader_layout::mirror::rust_field!($ty, $($r).+)),+],
            shader: vec![$($s),*],
        });
        $crate::shader_layout::mirror::lanes!($out, $ty, $($rest)*);
    };
    ($out:ident, $ty:ty, $r:ident, $($rest:tt)*) => {
        $out.push($crate::shader_layout::mirror::Lane {
            rust: vec![$crate::shader_layout::mirror::rust_field!($ty, $r)],
            shader: vec![stringify!($r)],
        });
        $crate::shader_layout::mirror::lanes!($out, $ty, $($rest)*);
    };
}

// One mirror: the Rust type, the shader struct name, and the lane list.
macro_rules! mirror {
    ($ty:ty => $shader:literal { $($lanes:tt)* }) => {{
        let mut lanes = Vec::new();
        $crate::shader_layout::mirror::lanes!(lanes, $ty, $($lanes)*);
        $crate::shader_layout::mirror::Mirror {
            rust_name: stringify!($ty),
            rust_size: ::core::mem::size_of::<$ty>(),
            shader_name: $shader,
            lanes,
        }
    }};
}

pub(super) use {lanes, mirror, rust_field};

// Every way `mirror` disagrees with the layout the compiler gave `shader`. Empty means
// the CPU struct and the compiled shader struct describe the same bytes.
pub(super) fn drift(mirror: &Mirror, shader: &StructLayout) -> Vec<String> {
    let mut out = Vec::new();
    check_tiling(mirror, &mut out);
    check_lanes(mirror, shader, &mut out);
    check_coverage(mirror, shader, &mut out);
    check_size(mirror, shader, &mut out);
    out
}

// The Rust fields the lanes name must tile the struct: no gap (an unlisted
// field, so an unchecked one), no overlap, nothing past the end.
fn check_tiling(mirror: &Mirror, out: &mut Vec<String>) {
    let mut cursor = 0;
    for field in mirror.lanes.iter().flat_map(|lane| &lane.rust) {
        if field.offset != cursor {
            out.push(format!(
                "{}.{} sits at {} but the previous field ends at {cursor}: the lane list \
                 must name every field in order",
                mirror.rust_name, field.name, field.offset,
            ));
        }
        cursor = field.offset + field.size;
    }
    if cursor != mirror.rust_size {
        out.push(format!(
            "{} is {} bytes but its lanes account for {cursor}",
            mirror.rust_name, mirror.rust_size,
        ));
    }
}

// Each lane's Rust run and shader run must start together and span the same
// bytes. This is where a shader-side move or resize surfaces.
fn check_lanes(mirror: &Mirror, shader: &StructLayout, out: &mut Vec<String>) {
    let declared = shader.extent();
    for lane in &mirror.lanes {
        let rust_offset = lane.rust[0].offset;
        let rust_size: usize = lane.rust.iter().map(|f| f.size).sum();
        let names = lane
            .rust
            .iter()
            .map(|f| f.name)
            .collect::<Vec<_>>()
            .join(" + ");
        let Some(first) = lane.shader.first() else {
            if rust_offset < declared {
                out.push(format!(
                    "{}.{names} is marked as bytes the shader does not cover, but {} declares \
                     members through byte {declared}",
                    mirror.rust_name, mirror.shader_name,
                ));
            }
            continue;
        };
        let mut shader_offset = None;
        let mut shader_size = 0;
        let mut cursor = None;
        for name in &lane.shader {
            let Some(field) = shader.fields.iter().find(|f| f.name == *name) else {
                out.push(format!(
                    "{}.{names} maps to `{name}`, which {} does not declare",
                    mirror.rust_name, mirror.shader_name,
                ));
                continue;
            };
            if let Some(end) = cursor
                && field.offset != end
            {
                out.push(format!(
                    "{} members `{first}`..`{name}` are not contiguous: `{name}` sits at {} \
                     after byte {end}",
                    mirror.shader_name, field.offset,
                ));
            }
            shader_offset.get_or_insert(field.offset);
            shader_size += field.size;
            cursor = Some(field.offset + field.size);
        }
        let Some(shader_offset) = shader_offset else {
            continue;
        };
        if shader_offset != rust_offset || shader_size != rust_size {
            out.push(format!(
                "{}.{names} covers bytes {rust_offset}..{} but {}.{} covers {shader_offset}..{}",
                mirror.rust_name,
                rust_offset + rust_size,
                mirror.shader_name,
                lane.shader.join(" + "),
                shader_offset + shader_size,
            ));
        }
    }
}

// Every shader member must be claimed by a lane, or a field added shader-side
// would go unchecked.
fn check_coverage(mirror: &Mirror, shader: &StructLayout, out: &mut Vec<String>) {
    for field in &shader.fields {
        if !mirror
            .lanes
            .iter()
            .any(|lane| lane.shader.contains(&field.name.as_str()))
        {
            out.push(format!(
                "{}.{} is declared in the shader but no {} field claims it",
                mirror.shader_name, field.name, mirror.rust_name,
            ));
        }
    }
}

// The CPU upload must cover the block the shader binds. Besides an exact match,
// the shader's extent may stop short of a longer Rust struct, or round up to 16
// bytes over one that is exactly the members' extent.
fn check_size(mirror: &Mirror, shader: &StructLayout, out: &mut Vec<String>) {
    let block = shader.size;
    let extent = shader.extent();
    let rounds_up = block == extent && mirror.rust_size > block;
    let block_padded = block == extent.next_multiple_of(16) && mirror.rust_size == extent;
    if mirror.rust_size != block && !rounds_up && !block_padded {
        out.push(format!(
            "{} is {} bytes but the shader binds {} as a {block}-byte block",
            mirror.rust_name, mirror.rust_size, mirror.shader_name,
        ));
    }
}

// One mirror and the targets whose reflection declares its shader struct. Every
// target unless the declaration sits behind one backend's host-shape gate: the
// G-buffer model pair is a constant buffer on Metal and DirectX and a push
// constant on Vulkan, so each leg mirrors a different struct.
pub(super) struct Case {
    pub mirror: Mirror,
    pub targets: &'static [Platform],
}

// A mirror every backend declares. WebGPU checks it only for the programs its
// own table compiles (`compiles_for`).
pub(super) fn everywhere(mirror: Mirror) -> Case {
    Case {
        mirror,
        targets: &Platform::ALL,
    }
}

// A mirror only some backends declare.
pub(super) fn on(targets: &'static [Platform], mirror: Mirror) -> Case {
    Case { mirror, targets }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_shader::layout::{Field, StructLayout};

    fn rust(size: usize) -> Mirror {
        Mirror {
            rust_name: "T",
            rust_size: size,
            shader_name: "T",
            lanes: Vec::new(),
        }
    }

    fn shader(extent: usize, block: usize) -> StructLayout {
        StructLayout {
            fields: vec![Field {
                name: "a".to_string(),
                offset: 0,
                size: extent,
            }],
            size: block,
        }
    }

    fn size_findings(rust_size: usize, extent: usize, block: usize) -> Vec<String> {
        let mut out = Vec::new();
        check_size(&rust(rust_size), &shader(extent, block), &mut out);
        out
    }

    // A block rounded to 128 over 120 bytes of members, and a host that uploads
    // exactly the 120-byte Rust struct.
    #[test]
    fn a_block_rounded_over_an_exact_rust_struct_passes() {
        assert!(size_findings(120, 120, 128).is_empty());
        assert!(size_findings(128, 128, 128).is_empty());
    }

    // The rounding is trailing pad, not license for the Rust side to drift:
    // short of the members, or between the members and the block, both fail.
    #[test]
    fn a_rust_struct_that_does_not_end_at_the_members_fails() {
        assert_eq!(size_findings(116, 120, 128).len(), 1);
        assert_eq!(size_findings(124, 120, 128).len(), 1);
    }

    // A Rust struct longer than what the shader declares is a partial view.
    #[test]
    fn a_shader_that_stops_short_of_the_rust_struct_passes() {
        assert!(size_findings(288, 276, 276).is_empty());
    }

    // The CPU side keeps `pos` and `near` apart where the shader packs them
    // into one float4, and carries a tail the shader never reads.
    #[repr(C)]
    struct Probe {
        pos: [f32; 3],
        near: f32,
        color: [f32; 4],
        tail: [f32; 4],
    }

    fn declared(fields: &[(&str, usize, usize)]) -> StructLayout {
        StructLayout {
            fields: fields
                .iter()
                .map(|&(name, offset, size)| Field {
                    name: name.to_string(),
                    offset,
                    size,
                })
                .collect(),
            size: fields.iter().map(|&(_, o, s)| o + s).max().unwrap_or(0),
        }
    }

    fn packed() -> StructLayout {
        declared(&[("pos_near", 0, 16), ("color", 16, 16)])
    }

    // One finding, containing `needle`.
    fn assert_finds(findings: &[String], needle: &str) {
        assert!(
            findings.iter().any(|f| f.contains(needle)),
            "no finding mentions `{needle}`: {findings:?}"
        );
    }

    #[test]
    fn a_packed_mirror_with_an_unread_tail_matches() {
        let m = mirror!(Probe => "Probe" { [pos, near] => ["pos_near"], color, [tail] => [], });
        assert_eq!(drift(&m, &packed()), Vec::<String>::new());
    }

    // A lane list that skips a field leaves those bytes unchecked, and one that
    // stops early leaves the struct's tail unaccounted for.
    #[test]
    fn lanes_that_do_not_tile_the_struct_are_reported() {
        let skips = mirror!(Probe => "Probe" { [pos, near] => ["pos_near"], [tail] => [], });
        let findings = drift(&skips, &packed());
        assert_finds(
            &findings,
            "Probe.tail sits at 32 but the previous field ends at 16",
        );
        assert_finds(
            &findings,
            "Probe.color is declared in the shader but no Probe field",
        );

        let short = mirror!(Probe => "Probe" { [pos, near] => ["pos_near"], color, });
        let findings = drift(&short, &packed());
        assert_eq!(
            findings,
            vec!["Probe is 48 bytes but its lanes account for 32".to_string()]
        );
    }

    // Bytes marked as beyond the shader must really be beyond every member it
    // declares, or a shader-side addition there would go unchecked.
    #[test]
    fn an_unread_tail_the_shader_now_declares_is_reported() {
        let m = mirror!(Probe => "Probe" { [pos, near] => ["pos_near"], color, [tail] => [], });
        let grown = declared(&[("pos_near", 0, 16), ("color", 16, 16), ("extra", 32, 16)]);
        let findings = drift(&m, &grown);
        assert_finds(
            &findings,
            "Probe.tail is marked as bytes the shader does not cover",
        );
        assert_finds(
            &findings,
            "Probe.extra is declared in the shader but no Probe field",
        );
    }

    #[test]
    fn a_lane_naming_an_undeclared_member_is_reported() {
        let m = mirror!(Probe => "Probe" { [pos, near] => ["pos_near"], color, [tail] => [], });
        let renamed = declared(&[("pos_near", 0, 16), ("tint", 16, 16)]);
        let findings = drift(&m, &renamed);
        assert_finds(
            &findings,
            "Probe.color maps to `color`, which Probe does not declare",
        );
        assert_finds(
            &findings,
            "Probe.tint is declared in the shader but no Probe field",
        );
    }

    // A lane's shader run must be one contiguous span of members.
    #[test]
    fn a_shader_run_with_a_gap_is_reported() {
        let m = mirror!(Probe => "Probe" {
            [pos, near] => ["pos", "near"],
            color,
            [tail] => [],
        });
        let gapped = declared(&[("pos", 0, 12), ("near", 16, 4), ("color", 20, 12)]);
        let findings = drift(&m, &gapped);
        assert_finds(
            &findings,
            "Probe members `pos`..`near` are not contiguous: `near` sits at 16 after byte 12",
        );
        assert_finds(
            &findings,
            "Probe.color covers bytes 16..32 but Probe.color covers 20..32",
        );
    }
}
