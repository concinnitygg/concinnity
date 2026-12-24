//! `#[derive(AssetFields)]`: one probe call per authored field, and the
//! struct's schema.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{Data, DeriveInput, Fields, FieldsNamed};

use crate::asset_attrs::asset_attrs;
use crate::field_items::{FieldItems, fields_path};
use crate::schema::{AuthoredField, struct_schema};
use crate::section::section_twin;
use crate::serde_attrs::{container_attrs, field_attrs};

/// The impl for `input`, and its schema, or the error naming why it cannot
/// derive.
pub(crate) fn expand(input: &DeriveInput) -> syn::Result<TokenStream> {
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "AssetFields derives only on structs with named fields",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "AssetFields derives only on structs with named fields",
        ));
    };
    let container = container_attrs(&input.attrs)?;
    let section = asset_attrs(&input.attrs)?;
    if section.file || section.owned_file || section.default.is_some() || section.is_param() {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "a struct's `#[asset(...)]` states only `section`",
        ));
    }
    if container.rename_all.is_some() {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "AssetFields does not support `rename_all`",
        ));
    }

    let authored = authored_fields(fields)?;
    let mut items = FieldItems::default();
    let asset_name = input.ident.to_string();
    for field in &authored {
        items.add(&asset_name, field)?;
    }

    let ident = &input.ident;
    let fields_path = fields_path();
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let schema = struct_schema(input, &container, &authored)?;
    let twin = section
        .section
        .then(|| section_twin(input, &authored))
        .transpose()?;
    Ok(quote! {
        impl #impl_generics #fields_path::AssetFields for #ident #ty_generics #where_clause {
            #items
        }
        #schema
        #twin
    })
}

// The fields an author writes, each with its key.
fn authored_fields(fields: &FieldsNamed) -> syn::Result<Vec<AuthoredField<'_>>> {
    let mut authored = Vec::new();
    for field in &fields.named {
        let attrs = field_attrs(&field.attrs)?;
        if attrs.skip {
            continue;
        }
        let key = if attrs.flatten {
            String::new()
        } else {
            let name = match &attrs.rename {
                Some(rename) => rename.clone(),
                None => field
                    .ident
                    .as_ref()
                    .expect("a named field has an ident")
                    .to_string(),
            };
            name.strip_prefix("r#").unwrap_or(&name).to_string()
        };
        authored.push(AuthoredField { field, attrs, key });
    }
    Ok(authored)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expanded(input: &DeriveInput) -> String {
        expand(input).expect("the input derives").to_string()
    }

    #[test]
    fn every_authored_field_gets_one_probe_under_its_key() {
        let out = expanded(&syn::parse_quote! {
            struct S {
                #[serde(skip)]
                asset_id: AssetId,
                #[serde(rename = "do")]
                body: Vec<Node>,
                r#type: Kind,
                #[serde(flatten)]
                pose: Pose,
            }
        });
        assert!(!out.contains("self . asset_id"), "{out}");
        assert!(out.contains("Probe :: < Vec < Node > >"), "{out}");
        assert!(out.contains("Some (\"do\")"), "{out}");
        assert!(out.contains("Some (\"type\")"), "{out}");
        assert!(
            out.contains(
                "Probe :: < Pose > :: NEW) . collect (prefix , :: core :: option :: Option :: None"
            ),
            "{out}"
        );
        assert_eq!(out.matches(". collect (").count(), 3, "{out}");
    }

    #[test]
    fn every_authored_field_has_its_ids_renamed_once() {
        let out = expanded(&syn::parse_quote! {
            struct S {
                #[serde(skip)]
                runtime: Ref<Thing>,
                target: Ref<Thing>,
                #[serde(flatten)]
                pose: Pose,
            }
        });
        assert!(
            out.contains("Field :: < Ref < Thing > > :: new (& mut self . target)"),
            "{out}"
        );
        assert!(
            out.contains("Field :: < Pose > :: new (& mut self . pose)"),
            "{out}"
        );
        assert!(!out.contains("self . runtime"), "{out}");
        assert_eq!(out.matches(". remap (map)").count(), 2, "{out}");
    }

    #[test]
    fn only_core_and_the_engine_crate_are_named() {
        let out = expanded(&syn::parse_quote! { struct S { x: f32 } });
        assert!(!out.contains("std ::"), "{out}");
        assert!(!out.contains("alloc ::"), "{out}");
        assert!(
            out.contains(":: concinnity_engine :: ecs :: asset_fields :: AssetFields"),
            "{out}"
        );
    }

    #[test]
    fn an_owned_file_is_recorded_under_its_key() {
        let out = expanded(&syn::parse_quote! {
            struct S {
                #[asset(owned_file)]
                #[serde(rename = "src")]
                source: String,
                other: String,
            }
        });
        assert_eq!(out.matches("probe :: owned_file").count(), 1, "{out}");
        assert_eq!(
            out.matches("probe :: file").count(),
            1,
            "an owned file is a file too: {out}"
        );
        assert!(
            out.contains("owned_file (prefix , :: core :: option :: Option :: Some (\"src\")"),
            "{out}"
        );
    }

    #[test]
    fn a_file_is_recorded_under_its_key() {
        let out = expanded(&syn::parse_quote! {
            struct S {
                #[asset(file)]
                icon: String,
            }
        });
        assert!(
            out.contains("file (prefix , :: core :: option :: Option :: Some (\"icon\")"),
            "{out}"
        );
        assert!(!out.contains("probe :: owned_file"), "{out}");
    }

    #[test]
    fn a_flattened_file_and_an_unknown_asset_attribute_are_refused() {
        for input in [
            syn::parse_quote! { struct S { #[asset(owned_file)] #[serde(flatten)] x: Inner } },
            syn::parse_quote! { struct S { #[asset(file)] #[serde(flatten)] x: Inner } },
            syn::parse_quote! { struct S { #[asset(shared)] x: String } },
        ] {
            assert!(expand(&input).is_err());
        }
    }

    #[test]
    fn a_parameter_is_listed_clamped_and_compared_under_its_key() {
        let out = expanded(&syn::parse_quote! {
            struct Bloom {
                #[asset(default = 0.6, min = 0.0, max = 4, apply = live)]
                #[serde(rename = "strength")]
                intensity: f32,
                #[asset(apply = restart)]
                hdr: bool,
                plain: f32,
            }
        });
        let params = out
            .split_once("const PARAMS")
            .and_then(|(_, rest)| rest.split_once("fn collect_fields"))
            .map(|(params, _)| params)
            .expect("a PARAMS table");
        assert!(params.contains("(\"strength\" ,"), "{params}");
        assert!(params.contains("(\"hdr\" ,"), "{params}");
        assert!(!params.contains("\"plain\""), "{params}");
        // Only the ranged field is clamped; both classed fields are compared.
        assert_eq!(out.matches("clamp_param (& mut self .").count(), 1, "{out}");
        assert!(out.contains("clamp_param (& mut self . intensity"), "{out}");
        let (_, copy) = out
            .split_once("fn copy_live")
            .expect("a live field gets a copy");
        let (copy, _) = copy.split_once("fn collect_fields").unwrap();
        assert!(
            copy.contains(
                "self . intensity = :: core :: clone :: Clone :: clone (& src . intensity)"
            ),
            "{copy}"
        );
        assert!(!copy.contains("hdr"), "{copy}");
        assert!(
            out.contains("LIVE_PARAMS : & 'static [& 'static str] = & [\"strength\"]"),
            "{out}"
        );
        assert_eq!(out.matches("PartialEq :: ne").count(), 3, "{out}");
        assert!(out.contains("asset : \"Bloom\""), "{out}");
        assert!(out.contains("probe :: param (prefix , key"), "{out}");
        // The schema carries the same metadata for the docs and the editor.
        let (_, schema) = out.split_once("# [cfg (feature = \"schema\")]").unwrap();
        assert_eq!(schema.matches("ApplyClass :: Live").count(), 1, "{schema}");
        assert_eq!(schema.matches("param :").count(), 3, "{schema}");
    }

    #[test]
    fn a_schema_without_parameters_keeps_the_trait_defaults() {
        let out = expanded(&syn::parse_quote! { struct S { #[asset(default = 2)] x: f32 } });
        assert!(!out.contains("PARAMS"), "{out}");
        assert!(!out.contains("fn clamp_params"), "{out}");
        assert!(!out.contains("fn changed_params"), "{out}");
        assert!(!out.contains("fn copy_live"), "{out}");
    }

    #[test]
    fn a_flattened_parameter_is_refused() {
        let input = syn::parse_quote! {
            struct S { #[asset(apply = live)] #[serde(flatten)] x: Inner }
        };
        assert!(expand(&input).is_err());
    }

    #[test]
    fn a_fieldless_schema_touches_no_probe() {
        let out = expanded(&syn::parse_quote! { struct NoArgs {} });
        assert!(!out.contains("Probe"), "{out}");
        assert!(!out.contains("fn remap_ids"), "{out}");
    }

    #[test]
    fn the_schema_sits_behind_the_consumers_feature() {
        let out = expanded(&syn::parse_quote! {
            /// A widget.
            #[serde(default)]
            struct Widget {
                /// Its size.
                #[serde(rename = "extent")]
                size: f32,
                #[serde(default = "seven")]
                count: u32,
                #[serde(skip)]
                cache: u32,
            }
        });
        let (runtime, schema) = out
            .split_once("# [cfg (feature = \"schema\")]")
            .expect("the schema is gated");
        assert!(!runtime.contains("schema ::"), "{runtime}");
        assert!(
            schema.contains("name : \"Widget\" , doc : \"A widget.\""),
            "{schema}"
        );
        assert!(
            schema.contains("key : \"extent\" , doc : \"Its size.\""),
            "{schema}"
        );
        assert!(!schema.contains("cache"), "{schema}");
        assert!(schema.contains("FieldType :: Nested"), "{schema}");
        // The field's own default outranks the container's.
        assert!(schema.contains("FieldDefault :: Container"), "{schema}");
        assert!(schema.contains("let value : u32 = seven ()"), "{schema}");
        assert!(
            schema.contains(
                "let value : Self = < Self as :: core :: default :: Default > :: default ()"
            ),
            "{schema}"
        );
    }

    #[test]
    fn a_field_with_no_default_is_required_unless_it_is_an_option() {
        let out = expanded(&syn::parse_quote! {
            struct S {
                a: u8,
                b: Option<u8>,
                #[serde(deserialize_with = "de")]
                c: Option<u8>,
            }
        });
        assert_eq!(out.matches("FieldDefault :: Required").count(), 2, "{out}");
        assert_eq!(out.matches("FieldDefault :: Null").count(), 1, "{out}");
    }

    #[test]
    fn generics_carry_through_to_the_impl() {
        let out = expanded(&syn::parse_quote! { struct S<T: Clone> { x: T } });
        assert!(out.contains("impl < T : Clone >"), "{out}");
        assert!(out.contains("for S < T >"), "{out}");
    }

    #[test]
    fn enums_tuple_structs_and_rename_all_are_refused() {
        for input in [
            syn::parse_quote! { enum E { A } },
            syn::parse_quote! { struct T(u8); },
            syn::parse_quote! { #[serde(rename_all = "lowercase")] struct R { x: u8 } },
        ] {
            assert!(expand(&input).is_err());
        }
    }
}
