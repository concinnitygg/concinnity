// The stamp a cooked world carries: a hash of how every type stored in one is
// encoded. postcard writes neither names nor types, so two builds that disagree
// about a type's fields can read each other's bytes without an error; the stamp
// is what tells them apart.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::any::TypeId;

use concinnity_core::fnv::Fnv1a;

use crate::bake::environment_map::EnvironmentMapRecord;
use crate::blob::BlobMeta;
use crate::components::{Material, SkinnedMesh};
use crate::ecs::{ComponentTag, ResourceKind};
use crate::render::sdf::programs::SdfPrograms;
use crate::render::shader::world_shader::ShaderPrograms;
use crate::resource::TextureRecord;

/// How a type is encoded in a cooked blob.
///
/// `#[derive(BlobForm)]` implements it from the type's own fields. A type whose
/// serde impls are written by hand describes what those write.
pub trait BlobForm: 'static {
    /// Feed `form` the parts of the type in the order they are encoded.
    fn describe(form: &mut FormHasher);
}

/// Hashes the encoded form of the types described to it: field and variant
/// names, their order, and the types they hold. A type's own name, docs and
/// defaults are no part of it, and two types with the same parts hash alike.
#[derive(Debug)]
pub struct FormHasher {
    hash: Fnv1a,
    // The containers being described, outermost first.
    open: Vec<TypeId>,
}

impl FormHasher {
    const fn new() -> Self {
        Self {
            hash: Fnv1a::new(),
            open: Vec::new(),
        }
    }

    // Each mark opens with its own byte and closes its text with one that UTF-8
    // never holds, so no two sequences of marks hash the same bytes.
    fn mark(&mut self, kind: u8, text: &str) {
        self.hash.write(&[kind]);
        self.hash.write(text.as_bytes());
        self.hash.write(&[0xff]);
    }

    /// A value with no parts of its own, named for what it encodes as.
    pub fn leaf(&mut self, name: &str) {
        self.mark(b'l', name);
    }

    /// A table whose positions are what the blob stores.
    pub fn table<S: AsRef<str>>(&mut self, names: impl IntoIterator<Item = S>) {
        self.hash.write(b"[");
        for name in names {
            self.mark(b'n', name.as_ref());
        }
        self.hash.write(b"]");
    }

    /// The type `T`, whose parts `parts` describes. Inside itself, a type is
    /// written as how many containers out it is, which ends the recursion.
    pub fn container<T: 'static>(&mut self, parts: impl FnOnce(&mut Self)) {
        let id = TypeId::of::<T>();
        if let Some(out) = self.open.iter().rev().position(|open| *open == id) {
            self.hash.write(b"@");
            self.hash.write(&(out as u64).to_le_bytes());
            return;
        }
        self.open.push(id);
        self.hash.write(b"{");
        parts(self);
        self.hash.write(b"}");
        self.open.pop();
    }

    /// The next field, holding a `T`.
    pub fn field<T: BlobForm>(&mut self, name: &str) {
        self.mark(b'f', name);
        T::describe(self);
    }

    /// The next variant, whose fields follow it.
    pub fn variant(&mut self, name: &str) {
        self.mark(b'v', name);
    }

    // The component stored under `tag`.
    fn component<T: BlobForm>(&mut self, tag: ComponentTag) {
        self.hash.write(&[b'c', tag as u8]);
        self.field::<T>(tag.as_str());
    }

    fn finish(self) -> u32 {
        let hash = self.hash.finish().to_le_bytes();
        let [a, b, c, d, e, f, g, h] = hash;
        u32::from_le_bytes([a, b, c, d]) ^ u32::from_le_bytes([e, f, g, h])
    }
}

macro_rules! leaf_forms {
    ($($ty:ty),+ $(,)?) => {$(
        impl BlobForm for $ty {
            fn describe(form: &mut FormHasher) {
                form.leaf(stringify!($ty));
            }
        }
    )+};
}

leaf_forms!(
    bool, u8, u16, u32, u64, usize, i8, i16, i32, i64, f32, f64, String
);

impl<T: BlobForm> BlobForm for Option<T> {
    fn describe(form: &mut FormHasher) {
        form.leaf("option");
        T::describe(form);
    }
}

impl<T: BlobForm> BlobForm for Vec<T> {
    fn describe(form: &mut FormHasher) {
        form.leaf("sequence");
        T::describe(form);
    }
}

impl<T: BlobForm> BlobForm for Box<T> {
    fn describe(form: &mut FormHasher) {
        T::describe(form);
    }
}

impl<T: BlobForm, const N: usize> BlobForm for [T; N] {
    fn describe(form: &mut FormHasher) {
        form.leaf("array");
        form.hash.write(&(N as u64).to_le_bytes());
        T::describe(form);
    }
}

impl<A: BlobForm, B: BlobForm> BlobForm for (A, B) {
    fn describe(form: &mut FormHasher) {
        form.leaf("pair");
        A::describe(form);
        B::describe(form);
    }
}

macro_rules! describe_components {
    (
        stored: { $( $variant:ident => $ty:path { $($meta:tt)* } ),+ $(,)? },
        resource: { $($resource:tt)* } $(,)?
    ) => {
        // Every component a blob can hold, under the tag it is stored by.
        fn describe_components(form: &mut FormHasher) {
            $( describe_components!(@one form, $variant, $ty, $($meta)*); )+
        }
    };
    (@one $form:ident, $variant:ident, $ty:path, gen, external $($flags:tt)*) => {
        $form.component::<$ty>(ComponentTag::$variant);
    };
    // Minted by a running world, so never in a blob. No arm takes any other
    // row, so one cannot drop out of the stamp unseen.
    (@one $form:ident, $variant:ident, $ty:path, gen, runtime) => {};
    (@one $form:ident, $variant:ident, $ty:path, runtime $(, build: $build:ident)?) => {};
}

crate::for_each_component!(describe_components);

// What the data bytes of a `kind` record decode as.
fn describe_resource(form: &mut FormHasher, kind: ResourceKind) {
    match kind {
        ResourceKind::Material => form.field::<Material>("material"),
        ResourceKind::SkinnedMesh => form.field::<(u32, SkinnedMesh)>("skinned mesh"),
        ResourceKind::Texture => form.field::<TextureRecord>("texture"),
        ResourceKind::EnvironmentMap => form.field::<EnvironmentMapRecord>("environment map"),
        // A payload and no data bytes.
        ResourceKind::Mesh
        | ResourceKind::Font
        | ResourceKind::AudioClip
        | ResourceKind::CubemapTexture
        | ResourceKind::ColorLut => {}
    }
}

// Everything a cooked world holds that serde decodes.
fn describe_world(form: &mut FormHasher) {
    form.field::<BlobMeta>("meta");
    describe_components(form);
    for kind in ResourceKind::all() {
        describe_resource(form, kind);
    }
    // The payloads that are serialized types.
    form.field::<ShaderPrograms>("shader programs");
    form.field::<SdfPrograms>("sdf programs");
}

/// The stamp a cooked world's header carries, and must match to load: a hash of
/// the encoded form of every type stored in one. It changes when a stored
/// type's fields or variants are added, removed, renamed, reordered or retyped,
/// and when a component's tag moves.
///
/// The payloads the bake kernels lay out byte by byte (mesh, texture, ...) are
/// not serialized types and are not part of it.
pub fn world_stamp() -> u32 {
    static STAMP: spin::Once<u32> = spin::Once::new();
    *STAMP.call_once(|| {
        let mut form = FormHasher::new();
        describe_world(&mut form);
        form.finish()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::{NameRef, Ref, RefTarget};

    fn form_of<T: BlobForm>() -> u32 {
        let mut form = FormHasher::new();
        T::describe(&mut form);
        form.finish()
    }

    // Each type below is one edit away from the first of its kind. Only their
    // shape is read, so nothing builds one.
    macro_rules! forms {
        ($( $(#[$m:meta])* $kind:ident $name:ident { $($body:tt)* } )+) => {$(
            $(#[$m])*
            #[expect(dead_code, reason = "only the shape of the type is read")]
            #[derive(crate::blob::BlobForm)]
            $kind $name { $($body)* }
        )+};
    }

    forms! {
        struct Base { a: f32, b: f32, c: Vec<u32> }
        /// Documented, renamed, and holding a field the blob never does.
        struct Cosmetic {
            /// The first.
            a: f32,
            #[serde(default)]
            b: f32,
            #[serde(skip)]
            cache: u64,
            c: Vec<u32>,
        }
        struct Reordered { b: f32, a: f32, c: Vec<u32> }
        struct Renamed { a: f32, z: f32, c: Vec<u32> }
        // As wide as the float it replaces, so the bytes still decode.
        struct Retyped { a: f32, b: [u8; 4], c: Vec<u32> }
        struct RetypedElement { a: f32, b: f32, c: Vec<i32> }
        struct Grown { a: f32, b: f32, c: Vec<u32>, d: bool }

        struct Turn { time: f32, yaw: f32 }
        struct TurnTwin { time: f32, yaw: f32 }
        struct Shared { a: Turn, b: Turn }
        struct Twins { a: Turn, b: TurnTwin }

        enum Ab { A, B(u8) }
        enum Ba { B(u8), A }
        enum Tree { Leaf(u8), Pair(Box<Self>, Box<Self>) }
        enum WideTree { Leaf(u16), Pair(Box<Self>, Box<Self>) }
    }

    // What a type is called, its docs, defaults and skipped fields never reach
    // the bytes, so a blob stays good across an edit to any of them.
    #[test]
    fn an_edit_the_bytes_never_see_keeps_the_form() {
        assert_eq!(form_of::<Base>(), form_of::<Cosmetic>());
    }

    // Merging two identical types, or splitting one, leaves the bytes alone.
    #[test]
    fn identical_types_share_a_form() {
        assert_eq!(form_of::<Shared>(), form_of::<Twins>());
    }

    // A reference is stored as its id or name; what it may point at is checked
    // when the world is authored.
    #[test]
    fn a_references_targets_are_no_part_of_the_form() {
        struct Narrow;
        struct Wide;
        impl RefTarget for Narrow {
            const TYPES: &'static [&'static str] = &["Prop"];
        }
        impl RefTarget for Wide {
            const TYPES: &'static [&'static str] = &["Model", "Prop"];
        }
        assert_eq!(form_of::<Ref<Narrow>>(), form_of::<Ref<Wide>>());
        assert_eq!(form_of::<NameRef<Narrow>>(), form_of::<NameRef<Wide>>());
        assert_ne!(form_of::<Ref<Narrow>>(), form_of::<NameRef<Narrow>>());
    }

    #[test]
    fn a_changed_field_changes_the_form() {
        let base = form_of::<Base>();
        assert_ne!(base, form_of::<Reordered>(), "order");
        assert_ne!(base, form_of::<Renamed>(), "name");
        assert_ne!(base, form_of::<Retyped>(), "type");
        assert_ne!(base, form_of::<RetypedElement>(), "element type");
        assert_ne!(base, form_of::<Grown>(), "count");
    }

    #[test]
    fn reordered_variants_change_the_form() {
        assert_ne!(form_of::<Ab>(), form_of::<Ba>());
    }

    // A type that holds itself ends, and still reads its other variants.
    #[test]
    fn a_recursive_type_has_a_form() {
        assert_ne!(form_of::<Tree>(), form_of::<WideTree>());
    }

    // The blob stores a position in the table, so moving a row changes what
    // the stored one means.
    #[test]
    fn a_reordered_table_changes_the_form() {
        let of = |names: [&str; 2]| {
            let mut form = FormHasher::new();
            form.table(names);
            form.finish()
        };
        assert_ne!(of(["a", "b"]), of(["b", "a"]));
        assert_ne!(of(["ab", "c"]), of(["a", "bc"]));
    }

    // The same component stored under another tag is another form.
    #[test]
    fn a_moved_tag_changes_the_form() {
        let of = |tag| {
            let mut form = FormHasher::new();
            form.component::<Base>(tag);
            form.finish()
        };
        assert_ne!(of(ComponentTag::Window), of(ComponentTag::Prop));
    }

    #[test]
    fn the_world_stamp_is_stable_within_a_build() {
        let mut form = FormHasher::new();
        describe_world(&mut form);
        assert_eq!(form.finish(), world_stamp());
    }
}
