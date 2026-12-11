//! `#[derive(TaggedUnion)]`: the schema of an enum serde writes externally
//! tagged, each variant as its bare name or an object with the name as its
//! only key.

use proc_macro2::TokenStream;
use quote::{ToTokens, quote};
use syn::{Data, DeriveInput, Fields, Variant};

use crate::docs::doc_text;
use crate::schema::{AuthoredField, field_entry, schema_impls, schema_path, type_expr};
use crate::serde_attrs::{
    ContainerAttrs, apply_case, container_attrs, field_attrs, variant_rename,
};

/// The `Schema` and `Described` impls for `input`, or the error naming why it
/// cannot derive.
pub(crate) fn expand(input: &DeriveInput) -> syn::Result<TokenStream> {
    let Data::Enum(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "TaggedUnion derives only on enums",
        ));
    };
    let container = container_attrs(&input.attrs)?;
    let schema = schema_path();
    let variants = data
        .variants
        .iter()
        .map(|v| variant_entry(v, &container))
        .collect::<syn::Result<Vec<_>>>()?;
    let name = input.ident.to_string();
    let doc = doc_text(&input.attrs);
    let body = quote! {
        #schema::TypeSchema {
            name: #name,
            doc: #doc,
            body: #schema::Body::Variants(&[#(#variants),*]),
            default: ::core::option::Option::None,
        }
    };
    Ok(schema_impls(input, &body, &quote!(Enum)))
}

// One variant's `VariantSchema`: a unit variant is bare, a one-field tuple
// holds that field's type, a wider tuple an array of them, and a struct
// variant an object of its fields.
fn variant_entry(variant: &Variant, container: &ContainerAttrs) -> syn::Result<TokenStream> {
    let schema = schema_path();
    let name = match variant_rename(&variant.attrs)? {
        Some(name) => name,
        None => apply_case(&variant.ident.to_string(), container.rename_all.as_deref())
            .map_err(|e| syn::Error::new_spanned(variant, e))?,
    };
    let doc = doc_text(&variant.attrs);
    let payload = match &variant.fields {
        Fields::Unit => quote!(#schema::VariantPayload::Bare),
        Fields::Unnamed(fields) => {
            let mut types = fields.unnamed.iter().map(|f| &f.ty);
            let Some(first) = types.next() else {
                return Err(syn::Error::new_spanned(variant, "an empty tuple variant"));
            };
            let first_tokens = first.to_token_stream().to_string();
            if let Some(other) = types.find(|ty| ty.to_token_stream().to_string() != first_tokens) {
                return Err(syn::Error::new_spanned(
                    other,
                    "a tuple variant's fields must share one type to document it as an array",
                ));
            }
            let elem = type_expr(first);
            let len = fields.unnamed.len();
            if len == 1 {
                quote!(#schema::VariantPayload::Value(|| #elem))
            } else {
                quote! {
                    #schema::VariantPayload::Value(|| #schema::FieldType::Array {
                        elem: || #elem,
                        len: ::core::option::Option::Some(#len),
                    })
                }
            }
        }
        Fields::Named(fields) => {
            // A variant's fields take no default from the enum as a whole.
            let none = ContainerAttrs::default();
            let mut entries = Vec::new();
            for field in &fields.named {
                let attrs = field_attrs(&field.attrs)?;
                if attrs.skip {
                    continue;
                }
                let key = match &attrs.rename {
                    Some(rename) => rename.clone(),
                    None => field
                        .ident
                        .as_ref()
                        .map_or_else(String::new, ToString::to_string),
                };
                entries.push(field_entry(&AuthoredField { field, attrs, key }, &none)?);
            }
            quote!(#schema::VariantPayload::Fields(&[#(#entries),*]))
        }
    };
    Ok(quote! {
        #schema::VariantSchema {
            name: #name,
            doc: #doc,
            payload: #payload,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expanded(input: &DeriveInput) -> String {
        expand(input).expect("the input derives").to_string()
    }

    #[test]
    fn each_variant_shape_has_its_payload() {
        let out = expanded(&syn::parse_quote! {
            /// A step.
            #[serde(rename_all = "snake_case")]
            enum Step {
                /// Stop.
                Halt,
                /// Wait this long.
                WaitFor(f32),
                /// Between two.
                Between(Box<Self>, Box<Self>),
                /// Go somewhere.
                GoTo {
                    /// Where.
                    #[serde(rename = "to")]
                    target: String,
                    #[serde(skip)]
                    hidden: u8,
                },
            }
        });
        assert!(out.contains("name : \"halt\""), "{out}");
        assert!(out.contains("VariantPayload :: Bare"), "{out}");
        assert!(out.contains("name : \"wait_for\""), "{out}");
        assert!(out.contains("Option :: Some (2usize)"), "{out}");
        assert!(out.contains("VariantPayload :: Fields"), "{out}");
        assert!(out.contains("key : \"to\""), "{out}");
        assert!(!out.contains("hidden"), "{out}");
        assert!(out.contains("FieldType :: Enum"), "{out}");
    }

    #[test]
    fn a_variant_rename_wins_over_the_rule() {
        let out = expanded(&syn::parse_quote! {
            #[serde(rename_all = "lowercase")]
            enum E {
                #[serde(rename = "self")]
                SelfEntity,
            }
        });
        assert!(out.contains("name : \"self\""), "{out}");
    }

    #[test]
    fn a_tuple_variant_of_mixed_types_is_refused() {
        let input: DeriveInput = syn::parse_quote! {
            enum E {
                Pair(f32, String),
            }
        };
        assert!(expand(&input).is_err());
    }

    #[test]
    fn a_struct_is_refused() {
        let input: DeriveInput = syn::parse_quote! { struct S { a: u8 } };
        assert!(expand(&input).is_err());
    }
}
