// Dynamic physics body schema for a companion Prop.

use crate::components::{BodyDynamics, Prop};
use crate::ecs::Ref;

/// Makes a companion [Prop](#prop) a dynamic physics body.
///
/// Attach a `PropBody` to give a [Prop](#prop) real physics: it falls, collides,
/// stacks, tumbles, and (with `pickup: true` on the prop) can be carried and
/// thrown. A Prop with a `collider` but no `PropBody` is a static, immovable
/// obstacle.
///
/// ```json
/// ["PropBody", { "prop_name": "crate_a", "mass": 4.0, "friction": 0.6 }]
/// ```
#[derive(
    Debug,
    Clone,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::ecs::ReadableSerde,
    crate::blob::BlobForm,
)]
pub struct PropBody {
    /// The [Prop](#prop) this body drives. Must match a Prop declared in the
    /// same world.
    pub prop_name: Option<Ref<Prop>>,
    /// The body's physical parameters, authored beside `prop_name`.
    #[serde(flatten)]
    pub dynamics: BodyDynamics,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::Buoyancy;
    use crate::ecs::asset_id::AssetId;
    use alloc::format;

    fn authored() -> PropBody {
        PropBody {
            prop_name: Some(Ref::new(AssetId(7))),
            dynamics: BodyDynamics {
                mass: 4.0,
                friction: 0.6,
                asleep: true,
                buoyancy: Some(Buoyancy::default()),
                ..Default::default()
            },
        }
    }

    // The authored JSON keeps every dynamics key beside `prop_name`.
    #[test]
    fn json_authors_the_dynamics_beside_the_prop_name() {
        let body: PropBody = serde_json::from_value(serde_json::json!({
            "mass": 4.0,
            "friction": 0.6,
        }))
        .expect("flat json");
        assert_eq!(body.dynamics.mass, 4.0);
        assert_eq!(body.dynamics.friction, 0.6);
        assert_eq!(body.dynamics.gravity_scale, 1.0);

        let json = serde_json::to_value(authored()).expect("serialize");
        assert_eq!(json["mass"], 4.0);
        assert_eq!(json["asleep"], true);
        assert!(json.get("dynamics").is_none());
    }

    #[test]
    fn json_round_trips() {
        let json = serde_json::to_string(&authored()).expect("serialize");
        let back: PropBody = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(format!("{back:?}"), format!("{:?}", authored()));
    }

    #[test]
    fn binary_round_trips() {
        let bytes = postcard::to_allocvec(&authored()).expect("serialize");
        let back: PropBody = postcard::from_bytes(&bytes).expect("deserialize");
        assert_eq!(format!("{back:?}"), format!("{:?}", authored()));
    }

    // The binary form is the plain fields in declaration order.
    #[test]
    fn binary_nests_the_dynamics_after_the_prop_name() {
        let body = authored();
        let plain = postcard::to_allocvec(&(body.prop_name, body.dynamics)).expect("serialize");
        assert_eq!(postcard::to_allocvec(&body).expect("serialize"), plain);
    }

    // A body authored with no dynamics keys takes BodyDynamics' own defaults.
    #[test]
    fn defaults_are_the_dynamics_defaults() {
        let body: PropBody = serde_json::from_str("{}").expect("empty body");
        assert_eq!(
            format!("{:?}", body.dynamics),
            format!("{:?}", BodyDynamics::default())
        );
        assert_eq!(
            format!("{:?}", PropBody::default().dynamics),
            format!("{:?}", BodyDynamics::default())
        );
    }
}
