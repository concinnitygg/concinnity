//! The authoring metadata an asset's field types carry: which fields reference
//! other assets, and which accept a closed vocabulary.
//!
//! `#[derive(AssetFields)]` generates the [`AssetFields`] impl from the struct's
//! field types, so the tables cannot drift from the schema. A field counts as
//! a reference when its type is a [`ReferenceField`] ([`Ref<T>`](super::Ref),
//! a per-kind resource handle, or an `Option` / `Vec` of one), as a vocabulary
//! when its type is a [`Vocabulary`], and as a nested schema when its type
//! derives `AssetFields` itself, whose fields then appear under dotted paths
//! (`collider.shape`). Every other field is plain data.
//!
//! The derive also renames every asset id a schema's references hold
//! ([`AssetFields::remap_ids`]), for a value carried into a world whose ids
//! differ from the one it was built in.
//!
//! A field marked `#[asset(file)]` holds a path to a file, which a reader of the
//! world resolves the way it resolves every path. `#[asset(owned_file)]` marks
//! one the asset also owns: its authored source, as opposed to content other
//! assets share.
//! A field declaring `#[asset(min = ..., max = ..., apply = ...)]` is recorded
//! as a parameter ([`ParamField`]): its range, and when a change to it takes
//! effect.
//!
//! Paths are the authored keys: a field's serde `rename` replaces its name, a
//! `flatten` field contributes its fields at the parent's level, and a `skip`
//! field is not authored at all.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::components::Vocabulary;
use crate::ecs::asset_id::AssetId;
use crate::ecs::reference::{Ref, RefTarget};

pub use crate::ecs::param_meta::{
    ApplyClass, ClampedParam, ClampedParams, ParamChange, ParamChanges, ParamField, ParamMeta,
    ParamRange, clamp_param,
};

/// One reference field: its dotted path and the asset types it may name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefField {
    /// The field's authored key, dotted through nested objects.
    pub path: String,
    /// The registry names of the asset types the field may name; empty for
    /// any declared asset.
    pub targets: &'static [&'static str],
}

/// One closed-vocabulary field: its dotted path and the names it accepts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumField {
    /// The field's authored key, dotted through nested objects.
    pub path: String,
    /// Every name the field accepts, in picker order.
    pub variants: &'static [&'static str],
}

/// One field holding an action: its dotted path, and the names it accepts
/// beyond the action vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionField {
    /// The field's authored key, dotted through nested objects.
    pub path: String,
    /// Names the field takes besides an action, each written as a bare string.
    pub extras: &'static [&'static str],
}

/// The reference, vocabulary, action, owned-file and parameter fields one
/// schema declares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FieldTable {
    /// Every reference field, in declaration order.
    pub refs: Vec<RefField>,
    /// Every closed-vocabulary field, in declaration order.
    pub enums: Vec<EnumField>,
    /// Every field holding an action, in declaration order.
    pub actions: Vec<ActionField>,
    /// The dotted path of every field holding a path to a file, owned or not,
    /// in declaration order.
    pub files: Vec<String>,
    /// The dotted path of every field holding a file the asset owns, in
    /// declaration order.
    pub owned_files: Vec<String>,
    /// Every field declaring a range or an apply class, in declaration order.
    pub params: Vec<ParamField>,
}

/// An authored schema's reference and vocabulary fields, derived from its
/// field types with `#[derive(AssetFields)]`.
pub trait AssetFields {
    /// This schema's own parameters: each field declaring a range or an apply
    /// class, by authored key, in declaration order.
    const PARAMS: &'static [(&'static str, ParamMeta)] = &[];

    /// The authored keys of this schema's live parameters, in declaration order.
    const LIVE_PARAMS: &'static [&'static str] = &[];

    /// Append this schema's fields to `out`, each path under `prefix` (empty
    /// at the top level).
    fn collect_fields(prefix: &str, out: &mut FieldTable);

    /// Clamp every ranged field into its range, recording each value that
    /// moved.
    fn clamp_params(&mut self, out: &mut ClampedParams) {
        let _ = out;
    }

    /// Record every field with an apply class whose value differs from
    /// `other`'s.
    fn changed_params(&self, other: &Self, out: &mut ParamChanges)
    where
        Self: Sized,
    {
        let _ = (other, out);
    }

    /// Copy every live parameter of `src` that differs onto `self`; whether
    /// any moved.
    fn copy_live(&mut self, src: &Self) -> bool
    where
        Self: Sized,
    {
        let _ = src;
        false
    }

    /// Rename the asset id every reference field holds through `map`,
    /// nested schemas included.
    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        let _ = map;
    }

    /// The parameter metadata of the field at authored key `key`, if it
    /// declares any.
    fn param(key: &str) -> Option<ParamMeta>
    where
        Self: Sized,
    {
        Self::PARAMS
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, meta)| *meta)
    }

    /// Both tables at once.
    fn field_table() -> FieldTable
    where
        Self: Sized,
    {
        let mut table = FieldTable::default();
        Self::collect_fields("", &mut table);
        table
    }

    /// Every field that references another asset.
    fn ref_fields() -> Vec<RefField>
    where
        Self: Sized,
    {
        Self::field_table().refs
    }

    /// Every field typed with a [`Vocabulary`].
    fn enum_fields() -> Vec<EnumField>
    where
        Self: Sized,
    {
        Self::field_table().enums
    }
}

// A list or an optional of a nested schema is addressed by the same dotted
// path: authoring tools walk through the array or the null.
impl<T: AssetFields> AssetFields for Option<T> {
    fn collect_fields(prefix: &str, out: &mut FieldTable) {
        T::collect_fields(prefix, out);
    }

    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        if let Some(inner) = self {
            inner.remap_ids(map);
        }
    }
}

impl<T: AssetFields> AssetFields for Vec<T> {
    fn collect_fields(prefix: &str, out: &mut FieldTable) {
        T::collect_fields(prefix, out);
    }

    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        for inner in self {
            inner.remap_ids(map);
        }
    }
}

/// A field type that names other assets.
pub trait ReferenceField {
    /// The registry names of the asset types the field may name; empty for
    /// any declared asset.
    const TARGETS: &'static [&'static str];

    /// Rename the asset ids the field holds through `map`. A reference kept
    /// as a resource handle or a name holds none.
    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        let _ = map;
    }
}

impl<T: RefTarget> ReferenceField for Ref<T> {
    const TARGETS: &'static [&'static str] = T::TYPES;

    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        *self = Self::new(map(self.id()));
    }
}

impl<T: ReferenceField> ReferenceField for Option<T> {
    const TARGETS: &'static [&'static str] = T::TARGETS;

    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        if let Some(inner) = self {
            inner.remap_ids(map);
        }
    }
}

impl<T: ReferenceField> ReferenceField for Vec<T> {
    const TARGETS: &'static [&'static str] = T::TARGETS;

    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        for inner in self {
            inner.remap_ids(map);
        }
    }
}

/// A value that holds references inside an enum, which the authoring tables do
/// not list but whose ids are still renamed. `#[derive(TaggedUnion)]`
/// generates it.
pub trait RemapIds {
    /// Rename the asset id every reference it holds through `map`.
    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId);
}

impl<T: RemapIds> RemapIds for Option<T> {
    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        if let Some(inner) = self {
            inner.remap_ids(map);
        }
    }
}

impl<T: RemapIds> RemapIds for Vec<T> {
    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        self.as_mut_slice().remap_ids(map);
    }
}

impl<T: RemapIds, const N: usize> RemapIds for [T; N] {
    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        self.as_mut_slice().remap_ids(map);
    }
}

impl<T: RemapIds> RemapIds for [T] {
    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        for inner in self {
            inner.remap_ids(map);
        }
    }
}

impl<T: RemapIds + ?Sized> RemapIds for Box<T> {
    fn remap_ids(&mut self, map: &mut dyn FnMut(AssetId) -> AssetId) {
        (**self).remap_ids(map);
    }
}

pub(crate) fn join(prefix: &str, key: Option<&str>) -> String {
    match key {
        None => String::from(prefix),
        Some(key) if prefix.is_empty() => String::from(key),
        Some(key) => format!("{prefix}.{key}"),
    }
}

/// The field classifier the derive expands to. Not an API: the generated code
/// calls `collect` on `&&&&Probe::<FieldType>::NEW`, and method resolution
/// picks the most specific trait the field type satisfies, trying a reference
/// first, then a nested schema, then a vocabulary, and settling on plain data.
#[doc(hidden)]
pub mod probe {
    use core::marker::PhantomData;

    use core::cell::Cell;

    use super::{
        AssetFields, AssetId, EnumField, FieldTable, ParamField, ParamMeta, RefField,
        ReferenceField, RemapIds, Vocabulary, join,
    };

    /// A zero-sized stand-in for a field of type `T`.
    pub struct Probe<T: ?Sized>(PhantomData<fn() -> *const T>);

    impl<T: ?Sized> Probe<T> {
        /// The probe value the generated code borrows.
        pub const NEW: Self = Self(PhantomData);
    }

    /// A field that references other assets.
    pub trait ByReference {
        /// Record the field.
        fn collect(&self, prefix: &str, key: Option<&str>, out: &mut FieldTable);
    }

    impl<T: ReferenceField> ByReference for &&&Probe<T> {
        fn collect(&self, prefix: &str, key: Option<&str>, out: &mut FieldTable) {
            out.refs.push(RefField {
                path: join(prefix, key),
                targets: T::TARGETS,
            });
        }
    }

    /// A field holding a nested schema.
    pub trait ByNested {
        /// Record the nested schema's fields.
        fn collect(&self, prefix: &str, key: Option<&str>, out: &mut FieldTable);
    }

    impl<T: AssetFields> ByNested for &&Probe<T> {
        fn collect(&self, prefix: &str, key: Option<&str>, out: &mut FieldTable) {
            T::collect_fields(&join(prefix, key), out);
        }
    }

    /// A closed-vocabulary field.
    pub trait ByVocabulary {
        /// Record the field.
        fn collect(&self, prefix: &str, key: Option<&str>, out: &mut FieldTable);
    }

    impl<T: Vocabulary> ByVocabulary for &Probe<T> {
        fn collect(&self, prefix: &str, key: Option<&str>, out: &mut FieldTable) {
            out.enums.push(EnumField {
                path: join(prefix, key),
                variants: T::VARIANTS,
            });
        }
    }

    /// Record the field at `key` as holding a path to a file.
    pub fn file(prefix: &str, key: Option<&str>, out: &mut FieldTable) {
        out.files.push(join(prefix, key));
    }

    /// Record the field at `key` as a file the asset owns.
    pub fn owned_file(prefix: &str, key: Option<&str>, out: &mut FieldTable) {
        out.owned_files.push(join(prefix, key));
    }

    /// Record the field at `key` as a parameter.
    pub fn param(prefix: &str, key: &str, meta: ParamMeta, out: &mut FieldTable) {
        out.params.push(ParamField {
            path: join(prefix, Some(key)),
            meta,
        });
    }

    /// Plain data: nothing to record.
    pub trait ByNothing {
        /// Record nothing.
        fn collect(&self, prefix: &str, key: Option<&str>, out: &mut FieldTable);
    }

    impl<T: ?Sized> ByNothing for Probe<T> {
        fn collect(&self, _: &str, _: Option<&str>, _: &mut FieldTable) {}
    }

    /// A field of type `T` whose asset ids the generated code renames: the
    /// generated code calls `remap` on `&&&&Field::new(&mut self.field)`,
    /// and method resolution picks a reference, then a nested schema, then an
    /// enum holding references, then plain data, as [`Probe`] does.
    pub struct Field<'a, T: ?Sized>(Cell<Option<&'a mut T>>);

    impl<'a, T: ?Sized> Field<'a, T> {
        /// The field to rename the ids of.
        pub fn new(field: &'a mut T) -> Self {
            Self(Cell::new(Some(field)))
        }
    }

    /// A field that references other assets.
    pub trait RemapReference {
        /// Rename its ids.
        fn remap(&self, map: &mut dyn FnMut(AssetId) -> AssetId);
    }

    impl<T: ReferenceField> RemapReference for &&&Field<'_, T> {
        fn remap(&self, map: &mut dyn FnMut(AssetId) -> AssetId) {
            if let Some(field) = self.0.take() {
                field.remap_ids(map);
            }
        }
    }

    /// A field holding a nested schema.
    pub trait RemapNested {
        /// Rename the nested schema's ids.
        fn remap(&self, map: &mut dyn FnMut(AssetId) -> AssetId);
    }

    impl<T: AssetFields> RemapNested for &&Field<'_, T> {
        fn remap(&self, map: &mut dyn FnMut(AssetId) -> AssetId) {
            if let Some(field) = self.0.take() {
                field.remap_ids(map);
            }
        }
    }

    /// A field holding an enum whose variants may hold references.
    pub trait RemapUnion {
        /// Rename the ids its variants hold.
        fn remap(&self, map: &mut dyn FnMut(AssetId) -> AssetId);
    }

    impl<T: RemapIds> RemapUnion for &Field<'_, T> {
        fn remap(&self, map: &mut dyn FnMut(AssetId) -> AssetId) {
            if let Some(field) = self.0.take() {
                field.remap_ids(map);
            }
        }
    }

    /// Plain data: no ids.
    pub trait RemapNothing {
        /// Rename nothing.
        fn remap(&self, map: &mut dyn FnMut(AssetId) -> AssetId);
    }

    impl<T: ?Sized> RemapNothing for Field<'_, T> {
        fn remap(&self, _: &mut dyn FnMut(AssetId) -> AssetId) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{PropColliderShape, SpriteFit, TextLabel};
    use crate::ecs::asset_id::AssetId;
    use crate::ecs::reference::AnyAsset;
    use crate::ecs::{AssetFields, TextureHandle};

    struct Either;

    impl RefTarget for Either {
        const TYPES: &'static [&'static str] = &["Prop", "SkyRotation"];
    }

    #[derive(AssetFields)]
    struct Leaf {
        label: Option<Ref<TextLabel>>,
        fit: SpriteFit,
        weight: f32,
        #[asset(owned_file)]
        script: String,
    }

    #[derive(AssetFields)]
    struct Middle {
        leaf: Leaf,
        #[serde(rename = "shape")]
        collider_shape: PropColliderShape,
        many: Vec<Leaf>,
        maybe: Option<Leaf>,
    }

    #[derive(AssetFields)]
    #[expect(dead_code, reason = "only the field types are read")]
    struct Top {
        #[serde(skip)]
        asset_id: AssetId,
        parent: Option<Ref<Either>>,
        list: Vec<Ref<TextLabel>>,
        grid: Vec<Vec<Ref<AnyAsset>>>,
        texture: Option<TextureHandle>,
        #[serde(rename = "inner")]
        middle: Middle,
        #[serde(flatten)]
        flat: Leaf,
        name: String,
        #[asset(owned_file)]
        #[serde(rename = "src")]
        source: Option<String>,
        #[asset(file)]
        art: String,
    }

    fn paths<F>(fields: &[F], path: impl Fn(&F) -> &str) -> Vec<&str> {
        fields.iter().map(path).collect()
    }

    #[test]
    fn references_are_found_by_type_through_every_wrapper() {
        let refs = Top::ref_fields();
        assert_eq!(
            paths(&refs, |f| &f.path),
            [
                "parent",
                "list",
                "grid",
                "texture",
                "inner.leaf.label",
                "inner.many.label",
                "inner.maybe.label",
                "label",
            ]
        );
        assert_eq!(refs[0].targets, ["Prop", "SkyRotation"]);
        assert_eq!(refs[1].targets, ["TextLabel"]);
        assert!(refs[2].targets.is_empty());
        assert_eq!(refs[3].targets, ["Texture"]);
    }

    #[test]
    fn vocabulary_fields_are_found_by_type_under_their_authored_keys() {
        let enums = Top::enum_fields();
        assert_eq!(
            paths(&enums, |f| &f.path),
            [
                "inner.leaf.fit",
                "inner.shape",
                "inner.many.fit",
                "inner.maybe.fit",
                "fit",
            ]
        );
        assert_eq!(enums[0].variants, SpriteFit::NAMES);
        assert_eq!(enums[1].variants, PropColliderShape::NAMES);
    }

    // An owned file is a file too.
    #[test]
    fn files_are_found_by_mark_under_their_authored_keys() {
        assert_eq!(
            Top::field_table().files,
            [
                "inner.leaf.script",
                "inner.many.script",
                "inner.maybe.script",
                "script",
                "src",
                "art",
            ]
        );
    }

    #[test]
    fn owned_files_are_found_by_mark_under_their_authored_keys() {
        assert_eq!(
            Top::field_table().owned_files,
            [
                "inner.leaf.script",
                "inner.many.script",
                "inner.maybe.script",
                "script",
                "src",
            ]
        );
    }

    #[derive(AssetFields, Clone, Copy)]
    struct Tuning {
        #[asset(min = 0.0, max = 1.0, apply = live)]
        blend: f32,
        #[asset(min = 1, apply = rebuild)]
        #[serde(rename = "rays")]
        ray_count: u32,
        #[asset(apply = restart)]
        hdr: bool,
        free: f32,
    }

    #[derive(AssetFields)]
    struct Holder {
        tuning: Tuning,
    }

    #[test]
    fn parameters_are_listed_under_their_authored_keys() {
        let keys: Vec<_> = Tuning::PARAMS.iter().map(|(k, _)| *k).collect();
        assert_eq!(keys, ["blend", "rays", "hdr"]);
        let blend = Tuning::param("blend").expect("blend is a parameter");
        assert_eq!(blend.range.min, Some(0.0));
        assert_eq!(blend.range.max, Some(1.0));
        assert_eq!(blend.apply, Some(ApplyClass::Live));
        assert_eq!(Tuning::param("rays").unwrap().range.max, None);
        assert_eq!(Tuning::param("free"), None);
        let nested = Holder::field_table().params;
        assert_eq!(
            paths(&nested, |f| &f.path),
            ["tuning.blend", "tuning.rays", "tuning.hdr"]
        );
        assert_eq!(nested[2].meta.apply, Some(ApplyClass::Restart));
    }

    #[test]
    fn a_load_clamps_only_the_out_of_range_values() {
        let mut t = Tuning {
            blend: 4.0,
            ray_count: 0,
            hdr: true,
            free: -9.0,
        };
        let mut clamped = Vec::new();
        t.clamp_params(&mut clamped);
        assert_eq!(
            clamped,
            [
                ClampedParam {
                    section: None,
                    key: "blend",
                    from: 4.0,
                    to: 1.0
                },
                ClampedParam {
                    section: None,
                    key: "rays",
                    from: 0.0,
                    to: 1.0
                },
            ]
        );
        assert_eq!((t.blend, t.ray_count, t.free), (1.0, 1, -9.0));
        let mut again = Vec::new();
        t.clamp_params(&mut again);
        assert!(again.is_empty(), "a clamped value is in range");
    }

    #[test]
    fn a_change_is_reported_with_its_apply_class() {
        let a = Tuning {
            blend: 0.5,
            ray_count: 1,
            hdr: false,
            free: 0.0,
        };
        let b = Tuning {
            blend: 0.25,
            hdr: true,
            free: 3.0,
            ..a
        };
        let mut changes = Vec::new();
        a.changed_params(&b, &mut changes);
        let found: Vec<_> = changes.iter().map(|c| (c.asset, c.key, c.apply)).collect();
        assert_eq!(
            found,
            [
                ("Tuning", "blend", ApplyClass::Live),
                ("Tuning", "hdr", ApplyClass::Restart),
            ]
        );
        let mut none = Vec::new();
        a.changed_params(&a, &mut none);
        assert!(none.is_empty());
    }

    #[test]
    fn a_schema_with_neither_reports_empty_tables() {
        #[derive(AssetFields)]
        struct Empty {}
        assert_eq!(Empty::field_table(), FieldTable::default());
    }

    #[derive(AssetFields)]
    struct Target {
        to: Ref<AnyAsset>,
    }

    #[derive(AssetFields)]
    struct Linked {
        label: Option<Ref<TextLabel>>,
        list: Vec<Ref<TextLabel>>,
        texture: Option<TextureHandle>,
        nested: Vec<Target>,
        count: u32,
        #[serde(skip)]
        runtime: Ref<TextLabel>,
    }

    // Every authored reference, nested ones included, takes its new id; a
    // handle, plain data and a runtime-only field keep theirs.
    #[test]
    fn every_authored_reference_is_renamed() {
        let mut linked = Linked {
            label: Some(Ref::new(AssetId(1))),
            list: alloc::vec![Ref::new(AssetId(2)), Ref::new(AssetId(3))],
            texture: Some(TextureHandle::new(4)),
            nested: alloc::vec![Target {
                to: Ref::new(AssetId(5)),
            }],
            count: 6,
            runtime: Ref::new(AssetId(7)),
        };
        linked.remap_ids(&mut |id| AssetId(id.0 + 100));
        assert_eq!(linked.label.map(Ref::id), Some(AssetId(101)));
        assert_eq!(
            linked.list.iter().map(|r| r.id()).collect::<Vec<_>>(),
            [AssetId(102), AssetId(103)]
        );
        assert_eq!(linked.texture, Some(TextureHandle::new(4)));
        assert_eq!(linked.nested[0].to.id(), AssetId(105));
        assert_eq!(linked.count, 6);
        assert_eq!(linked.runtime.id(), AssetId(7));
    }
}
