//! `#[derive(BlobForm)]`: the fields and variants a type encodes into a cooked
//! blob, in the order it encodes them.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{Attribute, Data, DeriveInput, ExprPath, Fields, LitStr};

// The serde keys that leave the binary form as the type's plain fields.
const PLAIN: &[&str] = &[
    "alias",
    "bound",
    "content",
    "default",
    "deny_unknown_fields",
    "expecting",
    "flatten",
    "rename",
    "rename_all",
    "skip_serializing_if",
    "tag",
    "transparent",
    "untagged",
];

/// The `BlobForm` impl for `input`, or the error naming why it cannot derive.
pub(crate) fn expand(input: &DeriveInput) -> syn::Result<TokenStream> {
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "BlobForm does not take generic parameters",
        ));
    }
    if is_skipped(&input.attrs)? {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "BlobForm cannot skip a whole type",
        ));
    }
    let body = match &input.data {
        Data::Struct(data) => fields(&data.fields)?,
        Data::Enum(data) => {
            let mut variants = Vec::new();
            for variant in &data.variants {
                if is_skipped(&variant.attrs)? {
                    return Err(syn::Error::new_spanned(
                        variant,
                        "BlobForm cannot skip a variant",
                    ));
                }
                let name = variant.ident.to_string();
                let fields = fields(&variant.fields)?;
                variants.push(quote! {
                    form.variant(#name);
                    #fields
                });
            }
            quote!(#(#variants)*)
        }
        Data::Union(_) => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                "BlobForm derives only on structs and enums",
            ));
        }
    };
    let form = if body.is_empty() {
        quote!(_)
    } else {
        quote!(form)
    };
    let ident = &input.ident;
    Ok(quote! {
        impl ::concinnity_engine::blob::BlobForm for #ident {
            fn describe(form: &mut ::concinnity_engine::blob::FormHasher) {
                form.container::<Self>(|#form| { #body });
            }
        }
    })
}

fn fields(fields: &Fields) -> syn::Result<TokenStream> {
    let mut out = Vec::new();
    for (index, field) in fields.iter().enumerate() {
        if is_skipped(&field.attrs)? {
            continue;
        }
        let name = field
            .ident
            .as_ref()
            .map_or_else(|| index.to_string(), ToString::to_string);
        let ty = &field.ty;
        out.push(quote!(form.field::<#ty>(#name);));
    }
    Ok(quote!(#(#out)*))
}

// Whether serde leaves the field out. A key that could encode something other
// than the plain field is refused: such a type describes its form by hand.
fn is_skipped(attrs: &[Attribute]) -> syn::Result<bool> {
    let mut skipped = false;
    for attr in attrs.iter().filter(|a| a.path().is_ident("serde")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                skipped = true;
                return Ok(());
            }
            if meta.path.is_ident("with") {
                let with = meta.value()?.parse::<LitStr>()?;
                // Bytes encode as the sequence of `u8` they are.
                return if with.value() == "serde_bytes" {
                    Ok(())
                } else {
                    Err(syn::Error::new_spanned(
                        with,
                        "BlobForm cannot see through `with`; implement it by hand",
                    ))
                };
            }
            if meta.path.is_ident("deserialize_with") {
                let with = meta.value()?.parse::<LitStr>()?;
                // Reads the plain field, refusing one nested too deeply.
                let plain = with
                    .parse::<ExprPath>()?
                    .path
                    .segments
                    .last()
                    .is_some_and(|s| s.ident == "decode_nested");
                return if plain {
                    Ok(())
                } else {
                    Err(syn::Error::new_spanned(
                        with,
                        "BlobForm cannot see through `deserialize_with`; implement it by hand",
                    ))
                };
            }
            if !PLAIN.iter().any(|key| meta.path.is_ident(key)) {
                return Err(meta.error(
                    "BlobForm cannot see through this serde attribute; implement it by hand",
                ));
            }
            crate::serde_attrs::skip_meta_value(&meta)
        })?;
    }
    Ok(skipped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expanded(input: &DeriveInput) -> String {
        expand(input).expect("the input derives").to_string()
    }

    #[test]
    fn a_struct_lists_its_encoded_fields_in_order() {
        let out = expanded(&syn::parse_quote! {
            struct S {
                #[serde(default = "seven", rename = "x")]
                b: u32,
                #[serde(skip)]
                cached: Cache,
                #[serde(with = "serde_bytes")]
                a: Vec<u8>,
                #[serde(deserialize_with = "crate::codec::decode_nested::<{ 4 }, _, _>")]
                tree: Tree,
            }
        });
        assert!(out.contains("field :: < Tree > (\"tree\")"), "{out}");
        let b = out.find("field :: < u32 > (\"b\")").expect("b");
        let a = out.find("field :: < Vec < u8 > > (\"a\")").expect("a");
        assert!(b < a, "{out}");
        assert!(!out.contains("Cache"), "{out}");
    }

    #[test]
    fn an_enum_lists_its_variants_and_their_fields() {
        let out = expanded(&syn::parse_quote! {
            enum E { Off, Held(u8), Named { at: f32 } }
        });
        for part in [
            "variant (\"Off\")",
            "variant (\"Held\") ; form . field :: < u8 > (\"0\")",
            "variant (\"Named\") ; form . field :: < f32 > (\"at\")",
        ] {
            assert!(out.contains(part), "{part} in {out}");
        }
    }

    #[test]
    fn a_form_it_cannot_see_is_refused() {
        let refused: [DeriveInput; 6] = [
            syn::parse_quote! { #[serde(try_from = "u8")] enum E { A } },
            syn::parse_quote! { struct S { #[serde(with = "other")] a: u8 } },
            syn::parse_quote! { struct S { #[serde(deserialize_with = "de")] a: u8 } },
            syn::parse_quote! { enum E { #[serde(skip)] A, B } },
            syn::parse_quote! { struct S<T> { a: T } },
            syn::parse_quote! { union U { a: u8 } },
        ];
        for input in refused {
            assert!(expand(&input).is_err(), "{}", input.ident);
        }
    }
}
