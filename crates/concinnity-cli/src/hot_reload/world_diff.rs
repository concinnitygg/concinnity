//! What differs between two versions of a world's expanded entries. An entry is
//! identified by its `$id`, else by its type and args, and never by its position:
//! inserting one line would renumber every anonymous entry after it.

use concinnity_cook::authoring::world::{WorldJsonlAsset, is_label_of};
use std::collections::HashMap;

/// One entry that differs between the old and the new world, by its index in
/// each list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Change {
    Added { new: usize },
    Removed { old: usize },
    Changed { old: usize, new: usize },
}

/// Every entry that differs, removals first, then the rest in new-list order.
pub(super) fn diff(old: &[WorldJsonlAsset], new: &[WorldJsonlAsset]) -> Vec<Change> {
    let mut changes = Vec::new();
    let mut added = Vec::new();
    let mut removed = Vec::new();
    diff_declared(old, new, &mut changes, &mut added, &mut removed);
    diff_anonymous(old, new, &mut changes, &mut added, &mut removed);
    changes.extend(removed.into_iter().map(|old| Change::Removed { old }));
    changes.extend(added.into_iter().map(|new| Change::Added { new }));
    changes.sort_by_key(|change| match *change {
        Change::Removed { old } => (0, old),
        Change::Added { new } | Change::Changed { new, .. } => (1, new),
    });
    changes
}

fn is_anonymous(asset: &WorldJsonlAsset) -> bool {
    is_label_of(&asset.id, asset.asset_type.as_str())
}

// Entries with a `$id` match by it. A changed type is a different entry.
fn diff_declared(
    old: &[WorldJsonlAsset],
    new: &[WorldJsonlAsset],
    changes: &mut Vec<Change>,
    added: &mut Vec<usize>,
    removed: &mut Vec<usize>,
) {
    let new_by_id: HashMap<&str, usize> = declared(new).map(|(i, a)| (a.id.as_str(), i)).collect();
    let mut matched = vec![false; new.len()];
    for (o, asset) in declared(old) {
        let Some(&n) = new_by_id.get(asset.id.as_str()) else {
            removed.push(o);
            continue;
        };
        if new[n].asset_type != asset.asset_type {
            removed.push(o);
            continue;
        }
        matched[n] = true;
        if new[n].args != asset.args {
            changes.push(Change::Changed { old: o, new: n });
        }
    }
    added.extend(declared(new).map(|(i, _)| i).filter(|&i| !matched[i]));
}

fn declared(assets: &[WorldJsonlAsset]) -> impl Iterator<Item = (usize, &WorldJsonlAsset)> {
    assets.iter().enumerate().filter(|(_, a)| !is_anonymous(a))
}

// Anonymous entries match by type and args. What is left over of one type on
// both sides pairs up in order as edits: one line edited in place reads as one
// change, not a removal and an addition.
fn diff_anonymous(
    old: &[WorldJsonlAsset],
    new: &[WorldJsonlAsset],
    changes: &mut Vec<Change>,
    added: &mut Vec<usize>,
    removed: &mut Vec<usize>,
) {
    let mut unmatched_old: HashMap<String, Vec<usize>> = HashMap::new();
    for (o, asset) in anonymous(old).rev() {
        unmatched_old.entry(key(asset)).or_default().push(o);
    }
    let mut left_new: Vec<usize> = Vec::new();
    for (n, asset) in anonymous(new) {
        if unmatched_old
            .get_mut(&key(asset))
            .and_then(Vec::pop)
            .is_none()
        {
            left_new.push(n);
        }
    }
    let mut left_old: Vec<usize> = unmatched_old.into_values().flatten().collect();
    left_old.sort_unstable();

    for n in left_new {
        let ty = new[n].asset_type;
        match left_old.iter().position(|&o| old[o].asset_type == ty) {
            Some(at) => changes.push(Change::Changed {
                old: left_old.remove(at),
                new: n,
            }),
            None => added.push(n),
        }
    }
    removed.extend(left_old);
}

fn anonymous(
    assets: &[WorldJsonlAsset],
) -> impl DoubleEndedIterator<Item = (usize, &WorldJsonlAsset)> {
    assets.iter().enumerate().filter(|(_, a)| is_anonymous(a))
}

// An anonymous entry's identity: its type and its args written with every
// object's keys sorted, so key order never tells two entries apart.
fn key(asset: &WorldJsonlAsset) -> String {
    let mut out = String::from(asset.asset_type.as_str());
    out.push('\n');
    write_canonical(&asset.args, &mut out);
    out
}

fn write_canonical(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::Value::String(k.clone()).to_string());
                out.push(':');
                write_canonical(&map[k], out);
            }
            out.push('}');
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_cook::authoring::registry::RegisteredType;
    use serde_json::json;

    fn asset(id: &str, ty: RegisteredType, args: serde_json::Value) -> WorldJsonlAsset {
        WorldJsonlAsset {
            id: id.to_string(),
            asset_type: ty,
            args,
        }
    }

    fn prop(id: &str, x: f32) -> WorldJsonlAsset {
        asset(id, RegisteredType::Prop, json!({"position": [x, 0.0, 0.0]}))
    }

    #[test]
    fn an_identical_world_has_no_changes() {
        let world = [prop("crate", 1.0), prop("Prop#0", 2.0)];
        assert!(diff(&world, &world).is_empty());
    }

    #[test]
    fn a_declared_entry_is_matched_by_its_id() {
        let old = [prop("a", 1.0), prop("b", 2.0)];
        let new = [prop("b", 2.0), prop("a", 5.0)];
        assert_eq!(diff(&old, &new), [Change::Changed { old: 0, new: 1 }]);
    }

    #[test]
    fn a_declared_entry_that_changes_type_is_removed_and_added() {
        let old = [prop("a", 1.0)];
        let new = [asset("a", RegisteredType::PointLight, json!({}))];
        assert_eq!(
            diff(&old, &new),
            [Change::Removed { old: 0 }, Change::Added { new: 0 }]
        );
    }

    #[test]
    fn added_and_removed_entries_are_reported() {
        let old = [prop("a", 1.0), prop("gone", 2.0)];
        let new = [prop("a", 1.0), prop("fresh", 3.0)];
        assert_eq!(
            diff(&old, &new),
            [Change::Removed { old: 1 }, Change::Added { new: 1 }]
        );
    }

    #[test]
    fn an_anonymous_entry_is_matched_by_its_type_and_args() {
        let old = [prop("Prop#0", 1.0), prop("Prop#1", 2.0)];
        let new = [prop("Prop#0", 2.0), prop("Prop#1", 1.0)];
        assert!(diff(&old, &new).is_empty(), "the same two props, reordered");
    }

    #[test]
    fn key_order_does_not_tell_anonymous_entries_apart() {
        let a = asset(
            "Prop#0",
            RegisteredType::Prop,
            json!({"x": 1, "y": {"b": 2, "a": 1}}),
        );
        let b = asset(
            "Prop#0",
            RegisteredType::Prop,
            json!({"y": {"a": 1, "b": 2}, "x": 1}),
        );
        assert!(diff(&[a], &[b]).is_empty());
    }

    // An inserted line renumbers the anonymous labels after it, but every
    // other entry still matches its old self.
    #[test]
    fn an_inserted_line_changes_nothing_else() {
        let old = [prop("Prop#0", 1.0), prop("Prop#1", 2.0)];
        let new = [
            prop("Prop#0", 0.5),
            prop("Prop#1", 1.0),
            prop("Prop#2", 2.0),
        ];
        assert_eq!(diff(&old, &new), [Change::Added { new: 0 }]);
    }

    #[test]
    fn an_anonymous_line_edited_in_place_is_one_change() {
        let old = [
            prop("Prop#0", 1.0),
            asset("PointLight#0", RegisteredType::PointLight, json!({})),
            prop("Prop#1", 2.0),
        ];
        let new = [
            prop("Prop#0", 1.0),
            asset("PointLight#0", RegisteredType::PointLight, json!({})),
            prop("Prop#1", 3.0),
        ];
        assert_eq!(diff(&old, &new), [Change::Changed { old: 2, new: 2 }]);
    }

    #[test]
    fn leftovers_pair_only_with_their_own_type() {
        let old = [prop("Prop#0", 1.0)];
        let new = [asset(
            "PointLight#0",
            RegisteredType::PointLight,
            json!({"intensity": 2.0}),
        )];
        assert_eq!(
            diff(&old, &new),
            [Change::Removed { old: 0 }, Change::Added { new: 0 }]
        );
    }

    #[test]
    fn a_removed_anonymous_line_is_one_removal() {
        let old = [
            prop("Prop#0", 1.0),
            prop("Prop#1", 2.0),
            prop("Prop#2", 3.0),
        ];
        let new = [prop("Prop#0", 1.0), prop("Prop#1", 3.0)];
        assert_eq!(diff(&old, &new), [Change::Removed { old: 1 }]);
    }
}
