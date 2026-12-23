//! `ReadableSerde`: serde impls that honor the type's serde attributes in a
//! human-readable format and encode the plain shape in a binary one.

use proc_macro2::{TokenStream, TokenTree};
use quote::{format_ident, quote};
use syn::{Attribute, Data, DataEnum, DeriveInput, Field, Fields, Ident};

// The serde keys that only shape the human-readable form, which the binary
// mirror can drop without changing what it encodes. Any other key could
// change the binary form too (`skip`, `with`, `from`, `bound`, ...).
const READABLE_ONLY: &[&str] = &[
    "flatten",
    "tag",
    "content",
    "untagged",
    "rename",
    "rename_all",
    "alias",
    "default",
    "skip_serializing_if",
    "deny_unknown_fields",
    "expecting",
];

// The keys a field may add: a skipped one is left out of both forms.
const FIELD_ONLY: &[&str] = &["skip"];

// The derived type's body.
enum Shape<'a> {
    Struct(&'a Fields),
    Enum(&'a DataEnum),
}

pub(crate) fn expand(input: &DeriveInput) -> syn::Result<TokenStream> {
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "ReadableSerde does not take generic parameters",
        ));
    }
    let shape = match &input.data {
        Data::Struct(s) => Shape::Struct(&s.fields),
        Data::Enum(e) => Shape::Enum(e),
        Data::Union(u) => {
            return Err(syn::Error::new_spanned(
                u.union_token,
                "ReadableSerde derives structs and enums",
            ));
        }
    };
    check_attrs(&input.attrs, &[])?;
    let default = container_default(&input.attrs)?;
    for field in fields(&shape) {
        check_attrs(&field.attrs, FIELD_ONLY)?;
        refuse_self(field)?;
    }
    if let Shape::Enum(e) = &shape {
        for variant in &e.variants {
            check_attrs(&variant.attrs, &[])?;
        }
    }

    let name = &input.ident;
    let readable = format_ident!("{name}Readable");
    let binary = format_ident!("{name}Binary");
    let readable_def = mirror(input, &shape, &readable, true);
    let binary_def = mirror(input, &shape, &binary, false);
    // Serde refuses a container `default` on an enum itself.
    let readable_default = match (&shape, default) {
        (Shape::Struct(fields), true) => Some(convert(fields, name, &readable)),
        _ => None,
    }
    .map(|to_readable| {
        quote! {
            impl ::core::default::Default for #readable {
                fn default() -> Self {
                    let value = <#name as ::core::default::Default>::default();
                    #to_readable
                }
            }
        }
    });
    Ok(quote! {
        const _: () = {
            #readable_def
            #readable_default
            #binary_def

            impl ::serde::Serialize for #name {
                fn serialize<__S: ::serde::Serializer>(
                    &self,
                    serializer: __S,
                ) -> ::core::result::Result<__S::Ok, __S::Error> {
                    if serializer.is_human_readable() {
                        #readable::serialize(self, serializer)
                    } else {
                        #binary::serialize(self, serializer)
                    }
                }
            }

            impl<'de> ::serde::Deserialize<'de> for #name {
                fn deserialize<__D: ::serde::Deserializer<'de>>(
                    deserializer: __D,
                ) -> ::core::result::Result<Self, __D::Error> {
                    if deserializer.is_human_readable() {
                        #readable::deserialize(deserializer)
                    } else {
                        #binary::deserialize(deserializer)
                    }
                }
            }
        };
    })
}

// Every field of the struct or of each variant.
fn fields<'a>(shape: &Shape<'a>) -> Vec<&'a Field> {
    match shape {
        Shape::Struct(f) => f.iter().collect(),
        Shape::Enum(e) => e.variants.iter().flat_map(|v| v.fields.iter()).collect(),
    }
}

// Refuse a serde key the binary mirror cannot drop.
fn check_attrs(attrs: &[Attribute], also: &[&str]) -> syn::Result<()> {
    for attr in attrs.iter().filter(|a| a.path().is_ident("serde")) {
        attr.parse_nested_meta(|meta| {
            let known = READABLE_ONLY
                .iter()
                .chain(also)
                .any(|key| meta.path.is_ident(key));
            if !known {
                let key = meta.path.get_ident().map_or_else(String::new, Ident::to_string);
                return Err(meta.error(format!(
                    "ReadableSerde cannot drop `{key}` from the binary form; only keys that shape the readable form are allowed"
                )));
            }
            skip_meta_value(&meta)
        })?;
    }
    Ok(())
}

// Whether the container takes a bare `default`, which the readable mirror
// then reads from the type's own. One from a function is refused: it would
// return the type, not the mirror.
fn container_default(attrs: &[Attribute]) -> syn::Result<bool> {
    let mut default = false;
    for attr in attrs.iter().filter(|a| a.path().is_ident("serde")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("default") {
                if meta.input.peek(syn::Token![=]) {
                    return Err(meta.error(
                        "ReadableSerde takes a bare container `default`, read from the type's `Default`",
                    ));
                }
                default = true;
            }
            skip_meta_value(&meta)
        })?;
    }
    Ok(default)
}

// A field naming `Self` would name the mirror inside it.
fn refuse_self(field: &Field) -> syn::Result<()> {
    fn names_self(tokens: TokenStream) -> bool {
        tokens.into_iter().any(|t| match t {
            TokenTree::Ident(i) => i == "Self",
            TokenTree::Group(g) => names_self(g.stream()),
            _ => false,
        })
    }
    let ty = &field.ty;
    if names_self(quote!(#ty)) {
        return Err(syn::Error::new_spanned(
            ty,
            "ReadableSerde cannot mirror a field naming `Self`; name the type instead",
        ));
    }
    Ok(())
}

fn skip_meta_value(meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<()> {
    if meta.input.peek(syn::Token![=]) {
        meta.value()?.parse::<syn::Expr>()?;
    } else if meta.input.peek(syn::token::Paren) {
        let content;
        syn::parenthesized!(content in meta.input);
        content.parse::<TokenStream>()?;
    }
    Ok(())
}

// Whether the field is left out of both forms. `check_attrs` has already
// reported any key that does not parse.
fn is_skipped(field: &Field) -> bool {
    let mut serde = field.attrs.iter().filter(|a| a.path().is_ident("serde"));
    serde.any(|attr| {
        let mut skipped = false;
        let parsed = attr.parse_nested_meta(|meta| {
            skipped |= meta.path.is_ident("skip");
            skip_meta_value(&meta)
        });
        parsed.is_ok() && skipped
    })
}

// The serde attributes a mirror keeps: all of them for the readable one, none
// for the binary one.
fn kept(attrs: &[Attribute], readable: bool) -> Vec<&Attribute> {
    attrs
        .iter()
        .filter(|a| readable && a.path().is_ident("serde"))
        .collect()
}

fn field_decls(fields: &Fields, readable: bool) -> TokenStream {
    let decl = |f: &Field| {
        let attrs = kept(&f.attrs, readable);
        let skip = (!readable && is_skipped(f)).then(|| quote!(#[serde(skip)]));
        let attrs = quote!(#(#attrs)* #skip);
        let ty = &f.ty;
        if let Some(ident) = &f.ident {
            quote!(#attrs #ident: #ty)
        } else {
            quote!(#attrs #ty)
        }
    };
    match fields {
        Fields::Named(named) => {
            let decls = named.named.iter().map(decl);
            quote!({ #(#decls),* })
        }
        Fields::Unnamed(unnamed) => {
            let decls = unnamed.unnamed.iter().map(decl);
            quote!(( #(#decls),* ))
        }
        Fields::Unit => TokenStream::new(),
    }
}

// A private copy of the type under `ident`, deriving serde for the type as a
// serde `remote`, so its impls read and write the type itself and its messages
// name it; the type's serde attributes are kept when `readable` and none
// otherwise, and docs are dropped.
fn mirror(input: &DeriveInput, shape: &Shape<'_>, ident: &Ident, readable: bool) -> TokenStream {
    let attrs = kept(&input.attrs, readable);
    let remote = input.ident.to_string();
    let body = match shape {
        Shape::Struct(fields) => {
            let decls = field_decls(fields, readable);
            let semi = if matches!(fields, Fields::Named(_)) {
                TokenStream::new()
            } else {
                quote!(;)
            };
            quote!(struct #ident #decls #semi)
        }
        Shape::Enum(e) => {
            let variants = e.variants.iter().map(|v| {
                let attrs = kept(&v.attrs, readable);
                let variant = &v.ident;
                let decls = field_decls(&v.fields, readable);
                quote!(#(#attrs)* #variant #decls)
            });
            quote!(enum #ident { #(#variants),* })
        }
    };
    quote! {
        #[derive(::serde::Serialize, ::serde::Deserialize)]
        #[serde(remote = #remote)]
        #(#attrs)*
        #body
    }
}

// `value`, a struct of type `from`, moved field by field into `to`.
fn convert(fields: &Fields, from: &Ident, to: &Ident) -> TokenStream {
    let (pattern, build) = bindings(fields);
    quote! {{
        let #from #pattern = value;
        #to #build
    }}
}

// The destructuring pattern and the matching constructor for `fields`.
fn bindings(fields: &Fields) -> (TokenStream, TokenStream) {
    match fields {
        Fields::Named(named) => {
            let names: Vec<_> = named.named.iter().map(|f| &f.ident).collect();
            (quote!({ #(#names),* }), quote!({ #(#names),* }))
        }
        Fields::Unnamed(unnamed) => {
            let names: Vec<_> = (0..unnamed.unnamed.len())
                .map(|i| format_ident!("field{i}"))
                .collect();
            (quote!(( #(#names),* )), quote!(( #(#names),* )))
        }
        Fields::Unit => (TokenStream::new(), TokenStream::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::expand;

    fn expanded(input: &syn::DeriveInput) -> String {
        expand(input).expect("the input derives").to_string()
    }

    fn refused(input: &syn::DeriveInput) -> String {
        expand(input).expect_err("the input is refused").to_string()
    }

    #[test]
    fn both_mirrors_stand_in_for_the_type_and_only_one_keeps_its_attributes() {
        let out = expanded(&syn::parse_quote! {
            /// A keyframe.
            pub struct Keyframe {
                /// Time.
                pub time: f32,
                #[serde(flatten)]
                pub pose: Pose,
            }
        });
        assert!(out.contains("struct KeyframeReadable"), "{out}");
        assert!(out.contains("struct KeyframeBinary"), "{out}");
        assert_eq!(
            out.matches("# [serde (remote = \"Keyframe\")]").count(),
            2,
            "{out}"
        );
        assert_eq!(out.matches("# [serde (flatten)]").count(), 1, "{out}");
        assert!(!out.contains("doc"), "the mirrors carry no docs: {out}");
        assert!(
            out.contains("KeyframeReadable :: serialize (self , serializer)"),
            "{out}"
        );
        assert!(
            out.contains("KeyframeBinary :: deserialize (deserializer)"),
            "{out}"
        );
        assert!(!out.contains("clone"), "{out}");
    }

    #[test]
    fn an_enum_keeps_its_variants_and_their_attributes_in_the_readable_mirror() {
        let out = expanded(&syn::parse_quote! {
            #[serde(tag = "kind")]
            pub enum Blend {
                One { #[serde(default)] parameter: String },
                Two(f32, f32),
                Off,
            }
        });
        assert_eq!(
            out.matches("# [serde (tag = \"kind\")]").count(),
            1,
            "{out}"
        );
        assert_eq!(out.matches("# [serde (default)]").count(), 1, "{out}");
        assert_eq!(out.matches("Two (f32 , f32)").count(), 2, "{out}");
        assert!(!out.contains("unreachable"), "{out}");
    }

    #[test]
    fn a_container_default_gives_the_readable_mirror_the_types_default() {
        let out = expanded(&syn::parse_quote! {
            #[serde(default)]
            pub struct Look { pub tint: f32 }
        });
        assert!(
            out.contains("impl :: core :: default :: Default for LookReadable"),
            "{out}"
        );
        assert!(
            out.contains("let Look { tint } = value ; LookReadable { tint }"),
            "{out}"
        );
        assert!(!out.contains("for LookBinary"), "{out}");
        let err = refused(&syn::parse_quote! {
            #[serde(default = "look")]
            pub struct Look { pub tint: f32 }
        });
        assert!(err.contains("bare container `default`"), "{err}");
    }

    #[test]
    fn the_impls_name_their_formats_apart_from_the_type() {
        let out = expanded(&syn::parse_quote! {
            pub struct D { pub x: u32 }
        });
        assert!(out.contains("__S : :: serde :: Serializer"), "{out}");
        assert!(out.contains("__D : :: serde :: Deserializer"), "{out}");
    }

    #[test]
    fn a_skipped_field_is_left_out_of_both_mirrors() {
        let out = expanded(&syn::parse_quote! {
            pub struct A { pub x: u32, #[serde(skip)] pub y: u32 }
        });
        assert_eq!(out.matches("# [serde (skip)] y : u32").count(), 2, "{out}");
    }

    #[test]
    fn a_key_that_shapes_the_binary_form_is_refused_by_name() {
        for (input, key) in [
            (
                syn::parse_quote! { #[serde(skip)] pub struct A { pub x: u32 } },
                "skip",
            ),
            (
                syn::parse_quote! { pub struct A { #[serde(with = "m")] pub x: u32 } },
                "with",
            ),
            (
                syn::parse_quote! { #[serde(from = "B")] pub struct A { pub x: u32 } },
                "from",
            ),
            (
                syn::parse_quote! { #[serde(remote = "B")] pub struct A { pub x: u32 } },
                "remote",
            ),
            (
                syn::parse_quote! { pub enum A { #[serde(other)] X } },
                "other",
            ),
        ] {
            let err = refused(&input);
            assert!(err.contains(&format!("`{key}`")), "{key}: {err}");
        }
    }

    #[test]
    fn a_field_naming_self_is_refused() {
        let err = refused(&syn::parse_quote! {
            pub struct Tree { pub children: Vec<Self> }
        });
        assert!(err.contains("`Self`"), "{err}");
    }

    #[test]
    fn generic_types_and_unions_are_refused() {
        let err = refused(&syn::parse_quote! {
            pub struct Wrapper<T> { pub value: T }
        });
        assert!(err.contains("generic"), "{err}");
        let err = refused(&syn::parse_quote! {
            pub union Bits { pub a: u32, pub b: f32 }
        });
        assert!(err.contains("structs and enums"), "{err}");
    }
}
