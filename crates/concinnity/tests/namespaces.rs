//! The partition check for the vocabulary namespaces, derived from the
//! component registry: `components` is its `stored` group, `cook` its
//! `resource` group, and `cook` and `ui` together its `build_only` group. A
//! type added to the registry, or moved between its groups, fails here until
//! the namespace it is reached through follows.
//!
//! The groups come from two lists: the runtime's (`stored` and `resource`, in
//! concinnity-engine) and the authoring-only one (`build_only`, in
//! concinnity-cook, which the runtime tier never links). One derived check per
//! list, so each name is checked for being both reachable and reachable through
//! the right namespace. The entries' metadata blocks are captured and ignored.

// Bind one runtime-registry entry at a time to the marker trait its group
// carries.
macro_rules! assert_runtime_groups_are_partitioned {
    (
        stored: { $( $variant:ident => $ty:path { $($meta:tt)* } ),+ $(,)? },
        resource: { $( $rvariant:ident => $rty:path { $($rmeta:tt)* } ),+ $(,)? } $(,)?
    ) => {
        fn a_world_holds<T: concinnity_engine::ecs::RuntimeComponent>() {}

        #[test]
        fn the_components_namespace_is_the_stored_group() {
            $( a_world_holds::<concinnity::components::$variant>(); )+
        }

        #[cfg(feature = "cook")]
        fn authored_as<T: concinnity_cook::authoring::registry::Authored>() -> &'static str {
            T::TYPE
        }

        // The types whose authored form diverges are in both namespaces by
        // design, and the stored ones are checked above through their runtime
        // form; a bare name here is the authored one, which is the only form
        // the cook sees, so each must declare the resource it is named for.
        #[cfg(feature = "cook")]
        #[test]
        fn the_cook_namespace_holds_the_compiled_resources() {
            $( assert_eq!(authored_as::<concinnity::cook::$rvariant>(), stringify!($rvariant)); )+
        }
    };
}

concinnity_engine::for_each_component!(assert_runtime_groups_are_partitioned);

// The same, for the group the authoring registry owns. Gated whole: without
// `cook` there is no `cook` or `ui` namespace to reach these through, and no
// concinnity-cook to read the list from.
#[cfg(feature = "cook")]
macro_rules! assert_the_build_only_group_is_reachable {
    (build_only: { $( $bvariant:ident => $bty:path { $($bmeta:tt)* } ),+ $(,)? } $(,)?) => {
        fn the_cook_expands<T: concinnity_cook::authoring::registry::BuildOnlyAsset>() {}

        // The UI shorthands live in `ui`, every other expanded type in `cook`.
        // The two share no name, so their union reaches each type exactly once.
        mod expanded {
            pub(super) use concinnity::cook::*;
            pub(super) use concinnity::ui::*;
        }

        #[test]
        fn the_cook_and_ui_namespaces_hold_the_expanded_types() {
            $( the_cook_expands::<expanded::$bvariant>(); )+
        }
    };
}

#[cfg(feature = "cook")]
concinnity_cook::for_each_build_only_type!(assert_the_build_only_group_is_reachable);
