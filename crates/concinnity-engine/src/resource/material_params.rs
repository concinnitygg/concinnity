//! The numbers a Material gives its Shader: a name for each in a world file,
//! and the Shader's slots once cooked.

use alloc::collections::BTreeMap;
use alloc::string::String;

use serde::ser::SerializeMap as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::blob::{BlobForm, FormHasher};
use crate::gfx::render_types::MATERIAL_PARAM_COUNT;

/// The numbers a [`Material`](crate::components::Material) gives its Shader.
///
/// A world file names each one, as [`Named`](Self::Named). Which slot a name
/// fills is up to the Shader's `params`, so the cook, which sees both, turns
/// the names into [`Slots`](Self::Slots). A Material added with
/// [`World::add_material`](crate::ecs::World::add_material), which has no cook,
/// states its slots itself.
#[derive(Debug, Clone, PartialEq)]
pub enum MaterialParams {
    /// Each number by the name the Shader's `params` lists.
    Named(BTreeMap<String, f32>),
    /// Each number by its place in the Shader's `params`.
    Slots([f32; MATERIAL_PARAM_COUNT]),
}

impl MaterialParams {
    /// The number in each of the Shader's slots; names have none until cooked.
    pub fn slots(&self) -> [f32; MATERIAL_PARAM_COUNT] {
        match self {
            Self::Named(_) => [0.0; MATERIAL_PARAM_COUNT],
            Self::Slots(slots) => *slots,
        }
    }
}

impl Default for MaterialParams {
    fn default() -> Self {
        Self::Slots([0.0; MATERIAL_PARAM_COUNT])
    }
}

impl Serialize for MaterialParams {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if !s.is_human_readable() {
            return self.slots().serialize(s);
        }
        match self {
            Self::Named(named) => named.serialize(s),
            Self::Slots(slots) if slots.iter().all(|v| *v == 0.0) => {
                s.serialize_map(Some(0))?.end()
            }
            // No world file states slots, so the cook refuses this by its shape.
            Self::Slots(slots) => slots.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for MaterialParams {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        if d.is_human_readable() {
            BTreeMap::deserialize(d).map(Self::Named)
        } else {
            <[f32; MATERIAL_PARAM_COUNT]>::deserialize(d).map(Self::Slots)
        }
    }
}

impl BlobForm for MaterialParams {
    fn describe(form: &mut FormHasher) {
        <[f32; MATERIAL_PARAM_COUNT]>::describe(form);
    }
}

#[cfg(feature = "schema")]
impl crate::ecs::schema::Described for MaterialParams {
    const TYPE: crate::ecs::schema::FieldType = crate::ecs::schema::FieldType::Object;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_world_file_names_each_number_and_a_blob_holds_the_slots() {
        let named: MaterialParams = serde_json::from_str(r#"{"glow":2.0}"#).unwrap();
        assert_eq!(
            named,
            MaterialParams::Named([(String::from("glow"), 2.0)].into())
        );
        assert_eq!(serde_json::to_string(&named).unwrap(), r#"{"glow":2.0}"#);
        assert!(serde_json::from_str::<MaterialParams>("[1.0]").is_err());

        let slots = MaterialParams::Slots([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let bytes = postcard::to_allocvec(&slots).unwrap();
        assert_eq!(
            postcard::from_bytes::<MaterialParams>(&bytes).unwrap(),
            slots
        );
    }

    #[test]
    fn no_params_is_an_empty_object() {
        assert_eq!(
            serde_json::to_string(&MaterialParams::default()).unwrap(),
            "{}"
        );
    }
}
