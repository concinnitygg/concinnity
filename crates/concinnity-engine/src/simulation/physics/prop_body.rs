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
// The `flatten` states the authored shape the hand-written serde impls below
// read, for the derived schema.
#[derive(Debug, Clone, crate::ecs::AssetFields, crate::ecs::AssetDefault)]
pub struct PropBody {
    /// The [Prop](#prop) this body drives. Must match a Prop declared in the
    /// same world.
    pub prop_name: Option<Ref<Prop>>,
    /// The body's physical parameters, authored beside `prop_name`.
    #[serde(flatten)]
    pub dynamics: BodyDynamics,
}

// The JSON form flattens the dynamics onto the body, which postcard cannot
// read, so binary nests them as a plain field.
#[derive(serde::Serialize, serde::Deserialize)]
struct PropBodyFlat {
    prop_name: Option<Ref<Prop>>,
    #[serde(flatten)]
    dynamics: BodyDynamics,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct PropBodyPlain {
    prop_name: Option<Ref<Prop>>,
    dynamics: BodyDynamics,
}

impl serde::Serialize for PropBody {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let (prop_name, dynamics) = (self.prop_name, self.dynamics);
        if s.is_human_readable() {
            PropBodyFlat {
                prop_name,
                dynamics,
            }
            .serialize(s)
        } else {
            PropBodyPlain {
                prop_name,
                dynamics,
            }
            .serialize(s)
        }
    }
}

impl<'de> serde::Deserialize<'de> for PropBody {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        if d.is_human_readable() {
            let b = PropBodyFlat::deserialize(d)?;
            Ok(Self {
                prop_name: b.prop_name,
                dynamics: b.dynamics,
            })
        } else {
            let b = PropBodyPlain::deserialize(d)?;
            Ok(Self {
                prop_name: b.prop_name,
                dynamics: b.dynamics,
            })
        }
    }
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
