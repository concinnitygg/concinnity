// Trigger-volume schema: a spatial sensor region.

use crate::components::{PropCollider, Vocabulary};

/// An invisible sensor region that reports when something enters or leaves it.
///
/// A trigger volume senses overlap and never collides: nothing bounces off
/// it and it blocks no movement. [Behavior](#behavior)s listen for its
/// crossings with an `enter` or `exit` source, so "when the player steps into
/// this area, open that door" is two declared assets. `detects` filters what
/// sets it off: the player character, dynamic props, or anything. Volumes
/// sense at their authored position; they do not move at runtime.
///
/// ```rust
/// # use concinnity_engine::components::TriggerVolume;
/// TriggerVolume {
///     position: [4.0, 1.0, -2.0],
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Clone,
    Default,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct TriggerVolume {
    /// World-space position of the volume's center.
    pub position: [f32; 3],
    /// Euler rotation of the volume in degrees.
    pub rotation_deg: [f32; 3],
    /// The sensed region, in the same shape vocabulary as a
    /// [`PropCollider`](#propcollider): a `cuboid` with `half_extents`, a `ball`
    /// with `radius`, or a `capsule`.
    pub collider: PropCollider,
    /// What sets the volume off: the `player` character, dynamic `props`, or
    /// `any` of them.
    pub detects: TriggerFilter,
}

/// What a [`TriggerVolume`](#triggervolume) senses.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    serde::Serialize,
    serde::Deserialize,
    Vocabulary,
    crate::blob::BlobForm,
)]
#[serde(rename_all = "lowercase")]
pub enum TriggerFilter {
    /// Only the player character (the controlled camera capsule or the
    /// followed character).
    #[default]
    #[vocab("player")]
    Player,
    /// Only dynamic props (a `Prop` with a `PropBody`).
    #[vocab("props")]
    Props,
    /// Anything the physics simulation moves.
    #[vocab("any")]
    Any,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_names_parse() {
        let v: TriggerVolume = serde_json::from_str(r#"{"detects":"props"}"#).unwrap();
        assert_eq!(v.detects, TriggerFilter::Props);
        let v: TriggerVolume = serde_json::from_str(r#"{"detects":"any"}"#).unwrap();
        assert_eq!(v.detects, TriggerFilter::Any);
    }
}
