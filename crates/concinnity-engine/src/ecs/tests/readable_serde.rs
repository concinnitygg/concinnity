// `ReadableSerde` on shapes the engine's own types do not cover.

use alloc::string::{String, ToString};

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
struct Tint {
    hue: f32,
}

// Named like a serde format parameter, defaulted as a whole, with a field
// flattened beside its own.
#[derive(Debug, Clone, PartialEq, crate::ecs::ReadableSerde)]
#[serde(default)]
struct D {
    name: String,
    #[serde(flatten)]
    tint: Tint,
}

impl Default for D {
    fn default() -> Self {
        Self {
            name: "unnamed".into(),
            tint: Tint { hue: 0.25 },
        }
    }
}

#[test]
fn a_defaulted_container_fills_missing_keys_from_its_default() {
    let d: D = serde_json::from_value(serde_json::json!({ "hue": 0.5 })).unwrap();
    assert_eq!(d.name, "unnamed");
    assert_eq!(d.tint.hue, 0.5);
    let bytes = postcard::to_allocvec(&d).unwrap();
    assert_eq!(postcard::from_bytes::<D>(&bytes).unwrap(), d);
}

#[test]
fn a_mismatched_value_is_reported_under_the_types_name() {
    let err = serde_json::from_value::<D>(serde_json::json!([1])).unwrap_err();
    assert!(err.to_string().contains("struct D"), "{err}");
    assert!(!err.to_string().contains("Readable"), "{err}");
}

#[derive(Debug, Clone, PartialEq, crate::ecs::ReadableSerde)]
enum E {
    A(u32, u32),
}

#[test]
fn a_variant_is_reported_under_the_types_name() {
    let err = serde_json::from_value::<E>(serde_json::json!({ "A": [1] })).unwrap_err();
    assert_eq!(
        err.to_string(),
        "invalid length 1, expected tuple variant E::A with 2 elements"
    );
}
