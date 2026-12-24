//! The sparse override twin `#[asset(section)]` generates beside a struct:
//! the same fields, each an `Option`, where a set field replaces the section's
//! value and an unset one keeps it.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{DeriveInput, Ident};

use crate::asset_attrs::asset_attrs;
use crate::docs::doc_text;
use crate::field_items::{clamp, clamp_params, fields_path};
use crate::schema::{AuthoredField, schema_path, type_expr};

/// The twin of `input`, its `AssetFields` impl and its schema.
pub(crate) fn section_twin(
    input: &DeriveInput,
    authored: &[AuthoredField<'_>],
) -> syn::Result<TokenStream> {
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "a section cannot be generic",
        ));
    }
    for AuthoredField { field, attrs, .. } in authored {
        if attrs.flatten || attrs.rename.is_some() {
            return Err(syn::Error::new_spanned(
                field,
                "a section field cannot be renamed or flattened",
            ));
        }
    }
    let twin = Twin {
        input,
        section: &input.ident,
        ident: format_ident!("{}Overrides", input.ident),
        authored,
    };
    let items = [
        twin.definition(),
        twin.methods(),
        twin.serialize(),
        twin.conversion(),
        twin.asset_fields()?,
        twin.schema()?,
    ];
    Ok(quote!(#(#items)*))
}

struct Twin<'a> {
    input: &'a DeriveInput,
    section: &'a Ident,
    ident: Ident,
    authored: &'a [AuthoredField<'a>],
}

impl Twin<'_> {
    fn definition(&self) -> TokenStream {
        let Self { section, ident, .. } = self;
        let vis = &self.input.vis;
        let doc = format!(
            "Sparse overrides of [`{section}`]: each field set replaces the section's value, \
             each field left unset keeps it."
        );
        let decls = self.authored.iter().map(|AuthoredField { field, .. }| {
            let (name, ty) = (&field.ident, &field.ty);
            let docs = field.attrs.iter().filter(|a| a.path().is_ident("doc"));
            quote! {
                #(#docs)*
                #[serde(default)]
                pub #name: ::core::option::Option<#ty>,
            }
        });
        quote! {
            #[doc = #doc]
            #[derive(
                Debug,
                Clone,
                Default,
                PartialEq,
                ::serde::Deserialize,
                ::concinnity_engine::blob::BlobForm,
            )]
            #[serde(deny_unknown_fields)]
            #vis struct #ident {
                #(#decls)*
            }
        }
    }

    fn methods(&self) -> TokenStream {
        let Self { section, ident, .. } = self;
        let names: Vec<_> = self.authored.iter().map(|a| &a.field.ident).collect();
        let unset = if names.is_empty() {
            quote!(true)
        } else {
            quote!(#(self.#names.is_none())&&*)
        };
        quote! {
            impl #ident {
                /// Replace each field of `base` this sets.
                pub fn apply_to(&self, base: &mut #section) {
                    #(
                        if let ::core::option::Option::Some(value) = &self.#names {
                            base.#names = ::core::clone::Clone::clone(value);
                        }
                    )*
                }

                /// Whether no field is set.
                pub fn is_unset(&self) -> bool {
                    #unset
                }
            }
        }
    }

    // A readable format (the authored JSON) leaves unset fields out; a binary
    // one (the cooked blob) writes every field in order.
    fn serialize(&self) -> TokenStream {
        let ident = &self.ident;
        let name = ident.to_string();
        let count = self.authored.len();
        let names: Vec<_> = self.authored.iter().map(|a| &a.field.ident).collect();
        let keys: Vec<_> = self.authored.iter().map(|a| &a.key).collect();
        quote! {
            impl ::serde::Serialize for #ident {
                fn serialize<S: ::serde::Serializer>(
                    &self,
                    serializer: S,
                ) -> ::core::result::Result<S::Ok, S::Error> {
                    use ::serde::ser::SerializeStruct as _;
                    let readable = serializer.is_human_readable();
                    let mut state = serializer.serialize_struct(#name, #count)?;
                    if readable {
                        #(
                            match &self.#names {
                                ::core::option::Option::Some(value) =>
                                    state.serialize_field(#keys, value)?,
                                ::core::option::Option::None => state.skip_field(#keys)?,
                            }
                        )*
                    } else {
                        #(state.serialize_field(#keys, &self.#names)?;)*
                    }
                    state.end()
                }
            }
        }
    }

    fn conversion(&self) -> TokenStream {
        let Self { section, ident, .. } = self;
        let names: Vec<_> = self.authored.iter().map(|a| &a.field.ident).collect();
        quote! {
            impl ::core::convert::From<#section> for #ident {
                fn from(section: #section) -> Self {
                    Self {
                        #(#names: ::core::option::Option::Some(section.#names)),*
                    }
                }
            }
        }
    }

    fn asset_fields(&self) -> syn::Result<TokenStream> {
        let Self { section, ident, .. } = self;
        let fields = fields_path();
        let mut clamps = Vec::new();
        for AuthoredField { field, key, .. } in self.authored {
            let asset = asset_attrs(&field.attrs)?;
            if asset.is_ranged() {
                let name = &field.ident;
                let clamp = clamp(&quote!(value), key, &asset.meta_expr());
                clamps.push(quote! {
                    if let ::core::option::Option::Some(value) = &mut self.#name {
                        #clamp
                    }
                });
            }
        }
        let clamp_params = clamp_params(&clamps);
        Ok(quote! {
            impl #fields::AssetFields for #ident {
                const PARAMS: &'static [(&'static str, #fields::ParamMeta)] =
                    <#section as #fields::AssetFields>::PARAMS;

                fn collect_fields(prefix: &str, out: &mut #fields::FieldTable) {
                    <#section as #fields::AssetFields>::collect_fields(prefix, out);
                }

                #clamp_params
            }
        })
    }

    // The twin documents itself under the section's name, and shows the section's
    // values as its defaults.
    fn schema(&self) -> syn::Result<TokenStream> {
        let Self { section, ident, .. } = self;
        let schema = schema_path();
        let name = section.to_string();
        let doc = doc_text(&self.input.attrs);
        let entries = self
            .authored
            .iter()
            .map(|field| self.schema_entry(field))
            .collect::<syn::Result<Vec<_>>>()?;
        Ok(quote! {
            #[cfg(feature = "schema")]
            const _: () = {
                impl #schema::Schema for #ident {
                    const SCHEMA: &'static #schema::TypeSchema = &#schema::TypeSchema {
                        name: #name,
                        doc: #doc,
                        body: #schema::Body::Fields(&[#(#entries),*]),
                        default: ::core::option::Option::Some(|| {
                            #[allow(unused_imports)]
                            use #schema::probe::{DefaultByNothing as _, DefaultBySerialize as _};
                            let value: #ident = ::core::default::Default::default();
                            (&&#schema::probe::Probe::<#ident>::NEW).boxed(value)
                        }),
                    };
                }
                impl #schema::Described for #ident {
                    const TYPE: #schema::FieldType =
                        #schema::FieldType::Nested(<Self as #schema::Schema>::SCHEMA);
                }
            };
        })
    }

    fn schema_entry(
        &self,
        AuthoredField { field, key, .. }: &AuthoredField<'_>,
    ) -> syn::Result<TokenStream> {
        let section = self.section;
        let schema = schema_path();
        let (name, ty) = (&field.ident, &field.ty);
        let doc = doc_text(&field.attrs);
        let inner = type_expr(ty);
        let meta = asset_attrs(&field.attrs)?.meta_expr();
        Ok(quote! {
            #schema::FieldSchema {
                key: #key,
                doc: #doc,
                ty: || #schema::FieldType::Optional(|| #inner),
                default: #schema::FieldDefault::Value(|| {
                    #[allow(unused_imports)]
                    use #schema::probe::{DefaultByNothing as _, DefaultBySerialize as _};
                    let value: #ty = <#section as ::core::default::Default>::default().#name;
                    (&&#schema::probe::Probe::<#ty>::NEW).boxed(value)
                }),
                param: #meta,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::asset_fields::expand;

    fn expanded(input: &syn::DeriveInput) -> String {
        expand(input).expect("the input derives").to_string()
    }

    #[test]
    fn a_section_gets_an_optional_twin_with_the_same_keys() {
        let out = expanded(&syn::parse_quote! {
            /// Shadows.
            #[asset(section)]
            #[serde(default)]
            pub struct Shadows {
                /// Resolution.
                #[asset(default = 4096, min = 1, apply = restart)]
                pub map_size: u32,
                #[asset(apply = live)]
                pub hybrid: bool,
            }
        });
        assert!(out.contains("pub struct ShadowsOverrides"), "{out}");
        assert!(
            out.contains("pub map_size : :: core :: option :: Option < u32 >"),
            "{out}"
        );
        assert!(out.contains("deny_unknown_fields"), "{out}");
        assert!(out.contains("is_human_readable"), "{out}");
        assert!(out.contains("skip_field (\"map_size\")"), "{out}");
        assert!(
            out.contains("fn apply_to (& self , base : & mut Shadows)"),
            "{out}"
        );
        assert!(out.contains("< Shadows as :: concinnity_engine"), "{out}");
        // Only the ranged field clamps, and only when it is set.
        assert_eq!(out.matches("clamp_param (value").count(), 1, "{out}");
        // The twin documents itself under the section's name and defaults.
        assert!(out.contains("name : \"Shadows\""), "{out}");
        assert!(
            out.contains("< Shadows as :: core :: default :: Default > :: default () . map_size"),
            "{out}"
        );
    }

    #[test]
    fn a_renamed_section_field_is_refused() {
        let input = syn::parse_quote! {
            #[asset(section)]
            struct S { #[serde(rename = "y")] x: u8 }
        };
        assert!(expand(&input).is_err());
    }

    #[test]
    fn a_section_field_clamps_under_its_key() {
        let out = expanded(&syn::parse_quote! {
            struct GraphicsConfig {
                #[asset(section)]
                #[serde(default)]
                shadows: ShadowsOverrides,
                plain: u32,
            }
        });
        assert!(
            out.contains("clamp_params (& mut self . shadows , & mut nested)"),
            "{out}"
        );
        assert!(out.contains("Some (\"shadows\")"), "{out}");
    }
}
