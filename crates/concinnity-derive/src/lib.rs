//! Derive macros for the Concinnity engine's authored asset schemas.
//!
//! Internal to the engine: `concinnity-engine` and `concinnity-cook` derive with
//! it, and nothing re-exports it past them.
//!
//! `AssetFields`, `Vocabulary` and `TaggedUnion` emit the type's static schema (`concinnity_engine::ecs::schema`)
//! behind `#[cfg(feature = "schema")]`, which resolves in the deriving crate:
//! a crate that derives declares a `schema` feature enabling the engine's.

mod asset_attrs;
mod asset_default;
mod asset_fields;
mod blob_form;
mod docs;
mod documented;
mod field_items;
mod readable_serde;
mod schema;
mod section;
mod serde_attrs;
mod tagged_union;
mod vocabulary;

use proc_macro::TokenStream;

/// Generate `concinnity_engine::ecs::AssetFields` for a struct with named
/// fields: its reference fields and closed-vocabulary fields, found by field
/// type, recursing into fields whose type derives `AssetFields` as well.
///
/// Reads serde's field attributes for the authored key: `rename` replaces the
/// field name, `flatten` lifts a nested schema to this level, and `skip` /
/// `skip_deserializing` leave a field out. A container `rename_all` is refused,
/// since no schema uses one. The schema also records serde's `default`
/// attributes, which decide what an omitted key reads as.
///
/// `#[asset(file)]` on a path field records it as a path to a file, which a
/// reader of the world resolves the way it resolves every path.
/// `#[asset(owned_file)]` records it as a file the asset owns too: its authored
/// source, which belongs to that asset rather than being shared content other
/// assets may read. `#[asset(default = ...)]` is read by
/// `AssetDefault`.
///
/// `#[asset(section)]` on the struct also generates `<Name>Overrides`: every
/// field as an `Option` (unset ones skipped when serialized), `apply_to` onto
/// the struct, the same parameters, and a schema naming the struct. On a field
/// holding such a twin it clamps the twin's parameters under the field's key.
#[proc_macro_derive(AssetFields, attributes(serde, asset))]
pub fn derive_asset_fields(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    asset_fields::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generate `Default` for a struct with named fields from each field's
/// `#[asset(default = <expr>)]`; a field without one takes its type's own
/// `Default`. A string literal converts into the field, so an owned string
/// states its text directly.
#[proc_macro_derive(AssetDefault, attributes(asset))]
pub fn derive_asset_default(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    asset_default::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generate `concinnity_engine::ecs::schema::Documented` for a struct or enum:
/// the type's rustdoc, and for an enum each variant's, as the text the
/// reference pages print. Behind the deriving crate's `schema` feature, so the
/// text never reaches a shipped player.
#[proc_macro_derive(Documented)]
pub fn derive_documented(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    documented::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generate a closed authored vocabulary for an enum of unit variants: `ALL`,
/// `NAMES`, `as_str`, and the `concinnity_engine::components::Vocabulary` impl.
///
/// Every variant states its authored name with `#[vocab("Name")]`, beside its
/// doc. Where serde's attributes name the variants too (`rename`,
/// `rename_all`), the two must agree, so the vocabulary is what serde writes.
#[proc_macro_derive(Vocabulary, attributes(vocab, serde))]
pub fn derive_vocabulary(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    vocabulary::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generate the schema of an enum serde writes externally tagged: a unit
/// variant as its bare name, any other as an object with the name as its only
/// key, holding the one field's value, an array of a wider tuple's, or an
/// object of a struct variant's fields. Variant names follow serde's `rename`
/// and `rename_all`, and each variant's rustdoc is its documentation. Also
/// generates the renaming of the asset ids its variants hold.
#[proc_macro_derive(TaggedUnion, attributes(serde))]
pub fn derive_tagged_union(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    tagged_union::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generate `serde::Serialize` and `serde::Deserialize` that honor the type's
/// serde attributes only in a human-readable format. The authored JSON reads
/// and writes the attributed shape (a `flatten`ed field, an internally tagged
/// enum), which a binary format such as postcard cannot read; there the type
/// encodes its plain shape, field by field in declaration order. Serde's
/// messages name the type itself. The type must not be generic, and no field
/// may name `Self`.
///
/// Only serde keys that shape the readable form are accepted (`flatten`,
/// `tag`, `content`, `untagged`, `rename`, `rename_all`, `alias`, `default`,
/// `skip_serializing_if`, `deny_unknown_fields`, `expecting`), and `skip` on a
/// field, which leaves it out of both forms. Any other key is refused, since
/// dropping it could change the binary form.
#[proc_macro_derive(ReadableSerde, attributes(serde))]
pub fn derive_readable_serde(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    readable_serde::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generate `concinnity_engine::blob::BlobForm`: the names, order and types of
/// the fields and variants the type encodes into a cooked blob, which the blob
/// stamp hashes. Every field's type needs a `BlobForm` of its own.
///
/// A `#[serde(skip)]` field is left out, as it is from the blob. A serde key
/// that could encode something other than the plain fields (`try_from`,
/// `deserialize_with`, ...) is refused, and such a type implements the trait by
/// hand. The type must not be generic.
#[proc_macro_derive(BlobForm, attributes(serde))]
pub fn derive_blob_form(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    blob_form::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
