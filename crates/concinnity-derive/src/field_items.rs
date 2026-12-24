//! The items of an `AssetFields` impl, gathered one authored field at a time.

use proc_macro2::TokenStream;
use quote::{ToTokens, quote};

use crate::asset_attrs::{AssetAttrs, asset_attrs};
use crate::schema::AuthoredField;

pub(crate) fn fields_path() -> TokenStream {
    quote!(::concinnity_engine::ecs::asset_fields)
}

/// What the authored fields put in each item of the impl. An item no field adds
/// to is left out, which keeps the trait's default.
#[derive(Default)]
pub(crate) struct FieldItems {
    probes: Vec<TokenStream>,
    params: Vec<TokenStream>,
    live_keys: Vec<TokenStream>,
    live_copies: Vec<TokenStream>,
    clamps: Vec<TokenStream>,
    changes: Vec<TokenStream>,
    remaps: Vec<TokenStream>,
}

impl FieldItems {
    /// Add one field of the struct named `asset_name`.
    pub(crate) fn add(
        &mut self,
        asset_name: &str,
        authored: &AuthoredField<'_>,
    ) -> syn::Result<()> {
        let AuthoredField { field, key, .. } = authored;
        let (ident, ty) = (&field.ident, &field.ty);
        let fields = fields_path();
        self.remaps.push(quote! {
            (&&&&#fields::probe::Field::<#ty>::new(&mut self.#ident)).remap(map);
        });

        let asset = asset_attrs(&field.attrs)?;
        if let Some(refused) = misplaced(&asset, key.is_empty()) {
            return Err(syn::Error::new_spanned(field, refused));
        }
        if asset.section {
            self.clamps.push(quote! {
                let mut nested = #fields::ClampedParams::new();
                #fields::AssetFields::clamp_params(&mut self.#ident, &mut nested);
                for clamped in &mut nested {
                    clamped.section = ::core::option::Option::Some(#key);
                }
                out.extend(nested);
            });
        }
        if asset.is_param() {
            self.add_param(asset_name, authored, &asset);
        }

        let key = if key.is_empty() {
            quote!(::core::option::Option::None)
        } else {
            quote!(::core::option::Option::Some(#key))
        };
        self.probes.push(quote! {
            (&&&&#fields::probe::Probe::<#ty>::NEW).collect(prefix, #key, out);
        });
        if asset.file || asset.owned_file {
            self.probes
                .push(quote!(#fields::probe::file(prefix, #key, out);));
        }
        if asset.owned_file {
            self.probes
                .push(quote!(#fields::probe::owned_file(prefix, #key, out);));
        }
        Ok(())
    }

    // The table entry of a parameter, its clamp, and how a change to it is told
    // and copied.
    fn add_param(&mut self, asset_name: &str, authored: &AuthoredField<'_>, asset: &AssetAttrs) {
        let AuthoredField { field, key, .. } = authored;
        let ident = &field.ident;
        let fields = fields_path();
        let meta = asset.meta_expr();
        self.params.push(quote!((#key, #meta)));
        if asset.is_ranged() {
            self.clamps
                .push(clamp(&quote!(&mut self.#ident), key, &meta));
        }
        let Some(class) = &asset.apply else {
            return;
        };
        self.changes.push(quote! {
            if ::core::cmp::PartialEq::ne(&self.#ident, &other.#ident) {
                if let ::core::option::Option::Some(apply) = (#meta).apply {
                    out.push(#fields::ParamChange {
                        asset: #asset_name,
                        key: #key,
                        apply,
                    });
                }
            }
        });
        if class == "live" {
            self.live_keys.push(quote!(#key));
            self.live_copies.push(quote! {
                if ::core::cmp::PartialEq::ne(&self.#ident, &src.#ident) {
                    self.#ident = ::core::clone::Clone::clone(&src.#ident);
                    moved = true;
                }
            });
        }
    }

    fn params(&self) -> Option<TokenStream> {
        let (fields, params) = (fields_path(), &self.params);
        (!params.is_empty()).then(|| {
            quote! {
                const PARAMS: &'static [(&'static str, #fields::ParamMeta)] = &[#(#params),*];
            }
        })
    }

    fn live_params(&self) -> Option<TokenStream> {
        let (keys, copies) = (&self.live_keys, &self.live_copies);
        (!keys.is_empty()).then(|| {
            quote! {
                const LIVE_PARAMS: &'static [&'static str] = &[#(#keys),*];
                fn copy_live(&mut self, src: &Self) -> bool {
                    let mut moved = false;
                    #(#copies)*
                    moved
                }
            }
        })
    }

    fn collect_fields(&self) -> TokenStream {
        let (fields, probes) = (fields_path(), &self.probes);
        let params = (!self.params.is_empty()).then(|| {
            quote! {
                for (key, meta) in <Self as #fields::AssetFields>::PARAMS {
                    #fields::probe::param(prefix, key, *meta, out);
                }
            }
        });
        // A schema with no authored fields names neither the probe traits nor its
        // arguments.
        let body = if probes.is_empty() {
            quote! { let _ = (prefix, out); }
        } else {
            quote! {
                #[allow(unused_imports)]
                use #fields::probe::{
                    ByNested as _, ByNothing as _, ByReference as _, ByVocabulary as _,
                };
                #(#probes)*
                #params
            }
        };
        quote! {
            fn collect_fields(prefix: &str, out: &mut #fields::FieldTable) {
                #body
            }
        }
    }

    fn changed_params(&self) -> Option<TokenStream> {
        let (fields, changes) = (fields_path(), &self.changes);
        (!changes.is_empty()).then(|| {
            quote! {
                fn changed_params(&self, other: &Self, out: &mut #fields::ParamChanges) {
                    #(#changes)*
                }
            }
        })
    }

    fn remap_ids(&self) -> Option<TokenStream> {
        let (fields, remaps) = (fields_path(), &self.remaps);
        (!remaps.is_empty()).then(|| {
            quote! {
                fn remap_ids(
                    &mut self,
                    map: &mut dyn ::core::ops::FnMut(::concinnity_engine::ecs::asset_id::AssetId)
                        -> ::concinnity_engine::ecs::asset_id::AssetId,
                ) {
                    #[allow(unused_imports)]
                    use #fields::probe::{
                        RemapNested as _, RemapNothing as _, RemapReference as _, RemapUnion as _,
                    };
                    #(#remaps)*
                }
            }
        })
    }
}

impl ToTokens for FieldItems {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        self.params().to_tokens(tokens);
        self.live_params().to_tokens(tokens);
        self.collect_fields().to_tokens(tokens);
        clamp_params(&self.clamps).to_tokens(tokens);
        self.changed_params().to_tokens(tokens);
        self.remap_ids().to_tokens(tokens);
    }
}

// Why a field cannot declare what it does, if it cannot.
fn misplaced(asset: &AssetAttrs, flattened: bool) -> Option<&'static str> {
    if asset.section && (asset.is_param() || flattened) {
        Some("a section field is neither a parameter nor flattened")
    } else if flattened && (asset.file || asset.owned_file) {
        Some("a flattened field cannot be a file")
    } else if flattened && asset.is_param() {
        Some("a flattened field cannot be a parameter")
    } else {
        None
    }
}

/// Clamp the number `value` borrows into the range `meta` declares, and record
/// under `key` that it moved.
pub(crate) fn clamp(value: &TokenStream, key: &str, meta: &TokenStream) -> TokenStream {
    let fields = fields_path();
    quote! {
        if let ::core::option::Option::Some((from, to)) =
            #fields::clamp_param(#value, (#meta).range)
        {
            out.push(#fields::ClampedParam {
                section: ::core::option::Option::None,
                key: #key,
                from,
                to,
            });
        }
    }
}

/// The `clamp_params` running `clamps`, or nothing when there are none.
pub(crate) fn clamp_params(clamps: &[TokenStream]) -> Option<TokenStream> {
    let fields = fields_path();
    (!clamps.is_empty()).then(|| {
        quote! {
            fn clamp_params(&mut self, out: &mut #fields::ClampedParams) {
                #(#clamps)*
            }
        }
    })
}
