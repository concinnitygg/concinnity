//! Character-schema: the declarative contract a body conforms to, read by the
//! cook (validation, synthesized targets) and the editor (panel layout).

use concinnity_engine::components::{JointProportion, ShapeSlider};

/// Whether a shape key is one target or a `+` / `-` pair.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::components::Vocabulary,
)]
#[serde(rename_all = "lowercase")]
pub enum KeyPolarity {
    /// One target named exactly `name`; the slider runs `[0, 1]`.
    #[default]
    #[vocab("unipolar")]
    Unipolar,
    /// Two targets `name+` / `name-`; the slider runs `[-1, 1]`.
    #[vocab("bipolar")]
    Bipolar,
}

/// One joint the schema expects in a conforming skeleton.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct SchemaJoint {
    /// Joint name.
    pub name: String,
    /// Parent joint name; empty for a root.
    pub parent: String,
    /// A source may omit this joint.
    pub optional: bool,
}

/// One shape key the schema knows, authored on the source or synthesized.
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct SchemaKey {
    /// Slider name; the target is `name` or the `name+` / `name-` pair.
    pub name: String,
    /// One target or a pair.
    pub polarity: KeyPolarity,
    /// Panel caption; the name when empty.
    pub caption: String,
    /// The region the key belongs to (panel grouping).
    pub region: String,
}

impl Default for SchemaKey {
    fn default() -> Self {
        Self {
            name: String::new(),
            polarity: KeyPolarity::Unipolar,
            caption: String::new(),
            region: String::new(),
        }
    }
}

impl SchemaKey {
    /// The caption, falling back to the name.
    pub fn caption(&self) -> &str {
        if self.caption.is_empty() {
            &self.name
        } else {
            &self.caption
        }
    }
}

/// A named group of joints. A vertex belongs to a region by the skin weight
/// it gives the region's joints.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct SchemaRegion {
    /// Region name.
    pub name: String,
    /// Member joints.
    pub joints: Vec<String>,
}

/// A named point on the body, such as the tip of the nose or a corner of the
/// mouth, that a `landmark` target shapes the surface around. It is placed
/// relative to a joint, so it follows any body whose skeleton conforms.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct SchemaLandmark {
    /// Landmark name.
    pub name: String,
    /// The joint the landmark is placed from.
    pub joint: String,
    /// Offset from the joint's bind-pose position, in model units.
    pub offset: [f32; 3],
}

/// A proportion slider: one value in `[-1, 1]` written as a scale and / or
/// length change on every listed joint.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct ProportionGroup {
    /// Group name (the panel row).
    pub name: String,
    /// Panel caption; the name when empty.
    pub caption: String,
    /// The region the row belongs to (panel grouping).
    pub region: String,
    /// Joints the row writes; only those the skeleton has are written.
    pub joints: Vec<String>,
    /// Scale change at full deflection (`0` leaves scale alone).
    pub scale: f32,
    /// Length change at full deflection, in model units (`0` leaves it alone).
    pub length: f32,
}

impl ProportionGroup {
    /// The caption, falling back to the name.
    pub fn caption(&self) -> &str {
        if self.caption.is_empty() {
            &self.name
        } else {
            &self.caption
        }
    }
}

/// Generator parameters for a synthesized target. Each generator reads the
/// fields it needs and ignores the rest.
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct SynthParams {
    /// Displacement at full weight, in model units.
    pub amplitude: f32,
    /// `bulge`: center along the bone, as a fraction of its length.
    pub along: f32,
    /// `bulge`: width of the lobe along the bone, as a fraction of its length.
    pub sigma: f32,
    /// `bulge`: model-space direction of the lobe; zero means radially away
    /// from the bone.
    pub direction: [f32; 3],
    /// `taper`: ramp from the distal end toward the proximal end instead.
    pub reverse: bool,
    /// `mirror` / `blend_mask`: the authored target to derive from.
    pub source: String,
    /// `surface_offset`: the window along the region's first bone, as
    /// fractions of its length, outside which the offset fades to nothing.
    pub span: [f32; 2],
    /// `surface_offset`: width of the fade at each end of `span`.
    pub falloff: f32,
    /// `landmark`: the schema landmark the change is centered on.
    pub landmark: String,
    /// `landmark`: distance from the landmark at which the change has faded
    /// to nothing, in model units.
    pub radius: f32,
    /// `landmark`: how far the surface moves per unit of amount, in model
    /// units.
    pub translate: [f32; 3],
    /// `landmark`: how much the surface grows away from the landmark along
    /// each axis per unit of amount (`0.1` is 10 percent).
    pub scale: [f32; 3],
    /// `landmark`: the turn about the landmark per unit of amount, as an
    /// axis whose length is the angle in degrees.
    pub turn_deg: [f32; 3],
    /// `landmark`: the amounts at the two ends of the slider. A unipolar
    /// target is built at `range[1]`; a bipolar pair at `range[0]` (`name-`)
    /// and `range[1]` (`name+`), so the slider cannot leave the range.
    pub range: [f32; 2],
    /// `landmark`: also make the change reflected across X at the landmark's
    /// reflection, so one slider shapes the left and the right alike.
    pub mirrored: bool,
}

impl Default for SynthParams {
    fn default() -> Self {
        Self {
            amplitude: 0.02,
            along: 0.5,
            sigma: 0.15,
            direction: [0.0, 0.0, 0.0],
            reverse: false,
            source: String::new(),
            span: [0.0, 1.0],
            falloff: 0.1,
            landmark: String::new(),
            radius: 0.03,
            translate: [0.0, 0.0, 0.0],
            scale: [0.0, 0.0, 0.0],
            turn_deg: [0.0, 0.0, 0.0],
            range: [-1.0, 1.0],
            mirrored: false,
        }
    }
}

/// A morph target the build generates from the mesh instead of reading from
/// the source.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct SynthesizedTarget {
    /// Slider name. A bipolar target emits `name+` and `name-`.
    pub name: String,
    /// Generator: `girth`, `taper`, `bulge`, `mirror`, `blend_mask`,
    /// `surface_offset`, or `landmark`.
    pub generator: String,
    /// The region the generator works in and the key is grouped under.
    pub region: String,
    /// One target or a pair.
    pub polarity: KeyPolarity,
    /// Panel caption; the name when empty.
    pub caption: String,
    /// Generator parameters.
    pub params: SynthParams,
}

impl SynthesizedTarget {
    /// The key entry this target presents to the panel.
    pub(crate) fn key(&self) -> SchemaKey {
        SchemaKey {
            name: self.name.clone(),
            polarity: self.polarity,
            caption: self.caption.clone(),
            region: self.region.clone(),
        }
    }
}

/// One panel section: a caption over the rows of the listed regions.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct PanelSection {
    /// Section caption.
    pub caption: String,
    /// Regions whose keys and proportion groups the section shows, in order.
    pub regions: Vec<String>,
}

/// A named slider vector the panel offers as a button.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct ShapePreset {
    /// Preset name (the button caption).
    pub name: String,
    /// Slider values the preset sets; every other slider resets to 0.
    pub sliders: Vec<ShapeSlider>,
    /// Proportions the preset sets; every other joint resets to identity.
    pub proportions: Vec<JointProportion>,
}

/// The contract between a character body and everything that uses it.
///
/// A schema names the joints a conforming skeleton must have (with their
/// parents), the shape keys a conforming mesh carries, the regions those keys
/// group by, the proportion rows a shape panel offers, the morph targets the
/// build synthesizes from the mesh, the panel's section order, and the presets
/// it offers. A [`CharacterModel`](#charactermodel) names one
/// schema and is validated against it at build time, so any conforming body
/// gets the same sliders, panel, and animations.
///
/// **Regions** are joint groups. A vertex belongs to a region by the skin
/// weight it gives the region's joints, which needs no authoring and holds
/// at any vertex count. Regions scope every synthesized target and group the
/// panel.
///
/// **Synthesized targets** are ordinary morph targets the build generates:
/// `girth` pushes a region's vertices away from its bone axes, `taper` ramps
/// that push along each bone, `bulge` raises a gaussian lobe at a point along
/// a bone, `mirror` reflects an authored target across X, `blend_mask`
/// restricts an authored whole-body target to a region, `surface_offset`
/// pushes along the vertex normal, and `landmark` moves, scales or turns the
/// surface around a named landmark, fading smoothly to nothing at its
/// `radius`, on both sides of the body at once when `mirrored`. Normals are
/// recomputed from the displaced mesh. At runtime they are indistinguishable
/// from sculpted keys.
///
/// **Landmarks** are named points placed from a joint: the tip of the nose,
/// the chin, the corners of the eyes and the mouth. A `landmark` target names
/// one and a `range`, and the build makes its targets at the ends of that
/// range, so a slider at full deflection is exactly the range's limit.
///
/// The reserved name `builtin:humanoid` is the schema of the humanoid body
/// bundled with the build, which a [`CharacterModel`](#charactermodel) gets
/// when it names this schema and no `source`. Any body with the same 21
/// required joints and 22 shape keys conforms to it; thumb, finger and toe
/// joints are optional.
///
/// ```rust
/// # use concinnity_cook::authoring::registry::build_only::{CharacterSchema, SchemaJoint, SchemaRegion};
/// CharacterSchema {
///     joints: vec![
///         SchemaJoint { name: "root".into(), ..Default::default() },
///         SchemaJoint { name: "spine".into(), parent: "root".into(), optional: false },
///     ],
///     regions: vec![SchemaRegion { name: "torso".into(), joints: vec!["spine".into()] }],
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Default,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    concinnity_engine::ecs::AssetFields,
)]
#[serde(default)]
pub struct CharacterSchema {
    /// Required (and optional) joints with their parents.
    pub joints: Vec<SchemaJoint>,
    /// Shape keys a conforming source carries.
    pub keys: Vec<SchemaKey>,
    /// Named joint groups.
    pub regions: Vec<SchemaRegion>,
    /// Named points on the body that `landmark` targets work around.
    pub landmarks: Vec<SchemaLandmark>,
    /// Proportion rows.
    pub proportion_groups: Vec<ProportionGroup>,
    /// Targets the build generates from the mesh.
    pub synthesized: Vec<SynthesizedTarget>,
    /// Panel sections in display order. Regions no section lists, and keys
    /// the schema does not know, show under a trailing "Other" section.
    pub panel: Vec<PanelSection>,
    /// Named slider vectors offered as buttons.
    pub presets: Vec<ShapePreset>,
}

impl CharacterSchema {
    /// The region named `name`.
    pub(crate) fn region(&self, name: &str) -> Option<&SchemaRegion> {
        self.regions.iter().find(|r| r.name == name)
    }

    /// The landmark named `name`.
    pub(crate) fn landmark(&self, name: &str) -> Option<&SchemaLandmark> {
        self.landmarks.iter().find(|l| l.name == name)
    }

    /// Every key the panel shows: the authored keys followed by the
    /// synthesized ones.
    pub fn all_keys(&self) -> Vec<SchemaKey> {
        self.keys
            .iter()
            .cloned()
            .chain(self.synthesized.iter().map(SynthesizedTarget::key))
            .collect()
    }

    /// The morph-target names a conforming source must carry: one per
    /// unipolar key, `name+` / `name-` per bipolar key.
    pub fn required_target_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for key in &self.keys {
            match key.polarity {
                KeyPolarity::Unipolar => out.push(key.name.clone()),
                KeyPolarity::Bipolar => {
                    out.push(std::format!("{}+", key.name));
                    out.push(std::format!("{}-", key.name));
                }
            }
        }
        out
    }

    /// Problems in the schema itself: regions and landmarks naming unknown
    /// joints, keys and groups naming unknown regions, generators naming
    /// unknown sources or landmarks, duplicate names. Empty when the schema
    /// is consistent.
    pub(crate) fn consistency_errors(&self) -> Vec<String> {
        let mut errors = Vec::new();
        let joint_known = |name: &str| self.joints.iter().any(|j| j.name == name);
        let region_known = |name: &str| self.regions.iter().any(|r| r.name == name);
        for joint in &self.joints {
            if !joint.parent.is_empty() && !joint_known(&joint.parent) {
                errors.push(std::format!(
                    "joint '{}' names unknown parent '{}'",
                    joint.name,
                    joint.parent
                ));
            }
        }
        for region in &self.regions {
            for joint in &region.joints {
                if !joint_known(joint) {
                    errors.push(std::format!(
                        "region '{}' lists unknown joint '{}'",
                        region.name,
                        joint
                    ));
                }
            }
        }
        for (i, landmark) in self.landmarks.iter().enumerate() {
            if !joint_known(&landmark.joint) {
                errors.push(std::format!(
                    "landmark '{}' names unknown joint '{}'",
                    landmark.name,
                    landmark.joint
                ));
            }
            if self.landmarks[..i].iter().any(|l| l.name == landmark.name) {
                errors.push(std::format!(
                    "landmark '{}' is declared twice",
                    landmark.name
                ));
            }
        }
        let mut seen: Vec<String> = Vec::new();
        for key in self.all_keys() {
            if !key.region.is_empty() && !region_known(&key.region) {
                errors.push(std::format!(
                    "key '{}' names unknown region '{}'",
                    key.name,
                    key.region
                ));
            }
            if seen.contains(&key.name) {
                errors.push(std::format!("key '{}' is declared twice", key.name));
            }
            seen.push(key.name);
        }
        for group in &self.proportion_groups {
            if !group.region.is_empty() && !region_known(&group.region) {
                errors.push(std::format!(
                    "proportion group '{}' names unknown region '{}'",
                    group.name,
                    group.region
                ));
            }
            for joint in &group.joints {
                if !joint_known(joint) {
                    errors.push(std::format!(
                        "proportion group '{}' lists unknown joint '{}'",
                        group.name,
                        joint
                    ));
                }
            }
        }
        for target in &self.synthesized {
            if !region_known(&target.region) {
                errors.push(std::format!(
                    "synthesized '{}' names unknown region '{}'",
                    target.name,
                    target.region
                ));
            }
            let needs_source = matches!(target.generator.as_str(), "mirror" | "blend_mask");
            if needs_source && target.params.source.is_empty() {
                errors.push(std::format!(
                    "synthesized '{}': generator '{}' needs a source key",
                    target.name,
                    target.generator
                ));
            }
            if target.generator == "landmark" {
                let p = &target.params;
                if self.landmark(&p.landmark).is_none() {
                    errors.push(std::format!(
                        "synthesized '{}' names unknown landmark '{}'",
                        target.name,
                        p.landmark
                    ));
                }
                if p.range[0] > p.range[1] {
                    errors.push(std::format!(
                        "synthesized '{}': range {:?} runs backward",
                        target.name,
                        p.range
                    ));
                }
            }
        }
        for section in &self.panel {
            for region in &section.regions {
                if !region_known(region) {
                    errors.push(std::format!(
                        "panel section '{}' lists unknown region '{}'",
                        section.caption,
                        region
                    ));
                }
            }
        }
        errors
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;

    fn schema() -> CharacterSchema {
        serde_json::from_str(
            r#"{
            "joints": [{"name": "root"}, {"name": "spine", "parent": "root"},
                       {"name": "head", "parent": "spine"}, {"name": "tail", "parent": "root", "optional": true}],
            "keys": [{"name": "weight", "polarity": "bipolar", "region": "torso"},
                     {"name": "brow", "caption": "Brow ridge", "region": "face"}],
            "regions": [{"name": "torso", "joints": ["spine"]}, {"name": "face", "joints": ["head"]}],
            "landmarks": [{"name": "nose_tip", "joint": "head", "offset": [0.0, 0.1, 0.12]}],
            "proportion_groups": [{"name": "height", "region": "torso", "joints": ["spine"], "scale": 0.08}],
            "synthesized": [{"name": "neck_girth", "generator": "girth", "region": "torso",
                             "polarity": "bipolar", "params": {"amplitude": 0.03}},
                            {"name": "nose_length", "generator": "landmark", "region": "face",
                             "polarity": "bipolar",
                             "params": {"landmark": "nose_tip", "translate": [0.0, 0.0, 0.001],
                                        "range": [-3.0, 5.0]}}],
            "panel": [{"caption": "Face", "regions": ["face"]}, {"caption": "Body", "regions": ["torso"]}],
            "presets": [{"name": "heavy", "sliders": [{"name": "weight", "value": 0.8}]}]
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn polarity_sets_the_required_targets() {
        let s = schema();
        assert_eq!(s.required_target_names(), ["weight+", "weight-", "brow"]);
    }

    #[test]
    fn regions_resolve_by_name_and_captions_fall_back_to_names() {
        let s = schema();
        assert_eq!(s.region("torso").unwrap().joints, ["spine"]);
        let keys = s.all_keys();
        assert_eq!(keys.len(), 4, "authored keys then synthesized");
        assert_eq!(s.landmark("nose_tip").unwrap().joint, "head");
        assert_eq!(s.synthesized[1].params.range, [-3.0, 5.0]);
        assert_eq!(s.synthesized[1].params.radius, 0.03);
        assert_eq!(keys[0].caption(), "weight");
        assert_eq!(keys[1].caption(), "Brow ridge");
        assert_eq!(keys[2].name, "neck_girth");
        assert_eq!(keys[2].polarity, KeyPolarity::Bipolar);
        assert_eq!(s.proportion_groups[0].caption(), "height");
        assert_eq!(s.synthesized[0].params.amplitude, 0.03);
        assert_eq!(
            s.synthesized[0].params.sigma, 0.15,
            "unset params keep their defaults"
        );
    }

    #[test]
    fn a_consistent_schema_reports_nothing() {
        assert!(schema().consistency_errors().is_empty());
    }

    #[test]
    fn inconsistencies_are_all_reported() {
        let mut s = schema();
        s.joints[1].parent = "pelvis".into();
        s.regions[0].joints.push("wing".into());
        s.keys[0].region = "arms".into();
        s.keys.push(s.keys[1].clone());
        s.proportion_groups[0].joints.push("wing".into());
        s.synthesized.push(SynthesizedTarget {
            name: "brow_r".into(),
            generator: "mirror".into(),
            region: "face".into(),
            ..Default::default()
        });
        s.panel[0].regions.push("hair".into());
        s.landmarks.push(SchemaLandmark {
            name: "nose_tip".into(),
            joint: "snout".into(),
            ..Default::default()
        });
        s.synthesized[1].params.range = [2.0, 1.0];
        s.synthesized.push(SynthesizedTarget {
            name: "chin_width".into(),
            generator: "landmark".into(),
            region: "face".into(),
            params: SynthParams {
                landmark: "chin".into(),
                ..Default::default()
            },
            ..Default::default()
        });
        let errors = s.consistency_errors();
        let has = |needle: &str| errors.iter().any(|e| e.contains(needle));
        assert!(has("unknown parent 'pelvis'"), "{errors:?}");
        assert!(
            has("region 'torso' lists unknown joint 'wing'"),
            "{errors:?}"
        );
        assert!(
            has("key 'weight' names unknown region 'arms'"),
            "{errors:?}"
        );
        assert!(has("key 'brow' is declared twice"), "{errors:?}");
        assert!(
            has("proportion group 'height' lists unknown joint 'wing'"),
            "{errors:?}"
        );
        assert!(has("generator 'mirror' needs a source key"), "{errors:?}");
        assert!(
            has("landmark 'nose_tip' names unknown joint 'snout'"),
            "{errors:?}"
        );
        assert!(has("landmark 'nose_tip' is declared twice"), "{errors:?}");
        assert!(
            has("'chin_width' names unknown landmark 'chin'"),
            "{errors:?}"
        );
        assert!(
            has("'nose_length': range [2.0, 1.0] runs backward"),
            "{errors:?}"
        );
        assert!(
            has("panel section 'Face' lists unknown region 'hair'"),
            "{errors:?}"
        );
    }

    #[test]
    fn a_schema_round_trips_through_postcard() {
        let s = schema();
        let bytes = postcard::to_allocvec(&s).unwrap();
        let back: CharacterSchema = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.presets[0].sliders[0].value, 0.8);
        let blank = CharacterSchema::default();
        assert!(blank.joints.is_empty() && blank.panel.is_empty());
        assert_eq!(SynthParams::default().span, [0.0, 1.0]);
        assert_eq!(vec![SchemaKey::default().polarity], [KeyPolarity::Unipolar]);
    }
}
