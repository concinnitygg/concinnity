//! What differs between two versions of a world's expanded entries. An entry is
//! identified by its `$id`, else by its type and args, and never by its position:
//! inserting one line would renumber every anonymous entry after it.

use concinnity_cook::authoring::world::{WorldJsonlAsset, is_label_of};
use std::collections::HashMap;
use std::hash::Hash;

/// One entry that differs between the old and the new world, by its index in
/// each list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Change {
    Added { new: usize },
    Removed { old: usize },
    Changed { old: usize, new: usize },
}

/// The entries that differ between `old` and `new`, given which old entry each
/// new one continues ([`pair`]): removals first, then the rest in new-list
/// order.
pub(super) fn changes(
    old: &[WorldJsonlAsset],
    new: &[WorldJsonlAsset],
    pairs: &[Option<usize>],
) -> Vec<Change> {
    let mut kept = vec![false; old.len()];
    let mut changes: Vec<Change> = Vec::new();
    for (n, pair) in pairs.iter().enumerate() {
        match *pair {
            Some(o) => {
                kept[o] = true;
                if old[o].args != new[n].args {
                    changes.push(Change::Changed { old: o, new: n });
                }
            }
            None => changes.push(Change::Added { new: n }),
        }
    }
    let removed = (0..old.len()).filter(|&o| !kept[o]);
    let mut all: Vec<Change> = removed.map(|old| Change::Removed { old }).collect();
    all.extend(changes);
    all
}

/// The entry in `old` each entry in `new` continues, by index, or `None` for an
/// added one. Entries with a `$id` match by it, and a changed type is a
/// different entry. Anonymous entries match by type and args, in order where
/// they can, so a duplicated line pairs with the copy where it stood; what is
/// left over of one type then pairs in order as edits, so one line edited in
/// place reads as one change, but only where the pair keeps the order of the
/// entries around it: an edit next to a removed line is not read as a move.
pub(super) fn pair(old: &[WorldJsonlAsset], new: &[WorldJsonlAsset]) -> Vec<Option<usize>> {
    let mut pairs = vec![None; new.len()];
    pair_declared(old, new, &mut pairs);
    pair_anonymous(old, new, &mut pairs);
    pair_leftovers(old, new, &mut pairs);
    pairs
}

/// Whether paired entries kept their order: entries whose order changed may
/// have had their resource handles reassigned.
pub(super) fn keeps_order(pairs: &[Option<usize>]) -> bool {
    pairs
        .iter()
        .flatten()
        .zip(pairs.iter().flatten().skip(1))
        .all(|(a, b)| a < b)
}

/// Whether `asset` has no `$id` of its own, so its label is its position.
pub(super) fn is_anonymous(asset: &WorldJsonlAsset) -> bool {
    is_label_of(&asset.id, asset.asset_type.as_str())
}

fn pair_declared(old: &[WorldJsonlAsset], new: &[WorldJsonlAsset], pairs: &mut [Option<usize>]) {
    let old_by_id: HashMap<&str, usize> = declared(old).map(|(i, a)| (a.id.as_str(), i)).collect();
    for (n, asset) in declared(new) {
        pairs[n] = old_by_id
            .get(asset.id.as_str())
            .copied()
            .filter(|&o| old[o].asset_type == asset.asset_type);
    }
}

fn declared(assets: &[WorldJsonlAsset]) -> impl Iterator<Item = (usize, &WorldJsonlAsset)> {
    assets.iter().enumerate().filter(|(_, a)| !is_anonymous(a))
}

fn pair_anonymous(old: &[WorldJsonlAsset], new: &[WorldJsonlAsset], pairs: &mut [Option<usize>]) {
    let olds: Vec<usize> = anonymous(old).map(|(o, _)| o).collect();
    let news: Vec<usize> = anonymous(new).map(|(n, _)| n).collect();
    let old_keys: Vec<String> = olds.iter().map(|&o| key(&old[o])).collect();
    let new_keys: Vec<String> = news.iter().map(|&n| key(&new[n])).collect();
    let mut taken = vec![false; olds.len()];
    for (a, b) in common_subsequence(&old_keys, &new_keys) {
        pairs[news[b]] = Some(olds[a]);
        taken[a] = true;
    }
    // What is left of a key moved: pair it anyway, so a reorder reads as one.
    let mut moved: HashMap<&str, Vec<usize>> = HashMap::new();
    for (a, key) in old_keys.iter().enumerate().rev() {
        if !taken[a] {
            moved.entry(key).or_default().push(a);
        }
    }
    for (b, key) in new_keys.iter().enumerate() {
        if pairs[news[b]].is_none()
            && let Some(a) = moved.get_mut(key.as_str()).and_then(Vec::pop)
        {
            pairs[news[b]] = Some(olds[a]);
        }
    }
}

// The most cells a longest-common-subsequence table may take before pairing
// falls back to a single pass.
const MAX_TABLE_CELLS: usize = 1 << 22;

// Index pairs of equal items `a` and `b` hold in the same order: the common
// ends directly, and the middle by its longest common subsequence, or in one
// pass when that table would be too large.
fn common_subsequence<T: Eq + Hash>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
    let prefix = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let suffix = a[prefix..]
        .iter()
        .rev()
        .zip(b[prefix..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let (mid_a, mid_b) = (&a[prefix..a.len() - suffix], &b[prefix..b.len() - suffix]);
    let middle = if (mid_a.len() + 1).saturating_mul(mid_b.len() + 1) <= MAX_TABLE_CELLS {
        longest_common_subsequence(mid_a, mid_b)
    } else {
        in_order(mid_a, mid_b)
    };
    (0..prefix)
        .map(|i| (i, i))
        .chain(middle.into_iter().map(|(x, y)| (x + prefix, y + prefix)))
        .chain((0..suffix).map(|i| (a.len() - suffix + i, b.len() - suffix + i)))
        .collect()
}

fn longest_common_subsequence<T: Eq>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
    // `len[i][j]` is the length of the longest common subsequence of
    // `a[i..]` and `b[j..]`.
    let width = b.len() + 1;
    let mut len = vec![0u32; (a.len() + 1) * width];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            len[i * width + j] = if a[i] == b[j] {
                len[(i + 1) * width + j + 1] + 1
            } else {
                len[(i + 1) * width + j].max(len[i * width + j + 1])
            };
        }
    }
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            out.push((i, j));
            i += 1;
            j += 1;
        } else if len[(i + 1) * width + j] >= len[i * width + j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

// Pair each item of `b` with the first equal item of `a` past the last one
// paired.
fn in_order<T: Eq + Hash>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
    let mut positions: HashMap<&T, Vec<usize>> = HashMap::new();
    for (i, item) in a.iter().enumerate() {
        positions.entry(item).or_default().push(i);
    }
    let mut out = Vec::new();
    let mut next = 0;
    for (j, item) in b.iter().enumerate() {
        let Some(at) = positions.get_mut(item) else {
            continue;
        };
        let first = at.partition_point(|&i| i < next);
        if first < at.len() {
            let i = at.remove(first);
            out.push((i, j));
            next = i + 1;
        }
    }
    out
}

// Pair each unpaired anonymous new entry with the first unpaired anonymous old
// entry of its type that sits between the old entries its neighbors continue.
// An inserted line and an edited one of the same type in one save can pair
// wrongly: the inserted line takes the edited line's old entry, and the
// edited line reads as added.
fn pair_leftovers(old: &[WorldJsonlAsset], new: &[WorldJsonlAsset], pairs: &mut [Option<usize>]) {
    let mut taken = vec![false; old.len()];
    for &o in pairs.iter().flatten() {
        taken[o] = true;
    }
    let mut free: Vec<usize> = anonymous(old)
        .map(|(o, _)| o)
        .filter(|&o| !taken[o])
        .collect();
    // The lowest old index any later new entry continues.
    let mut next_paired = vec![usize::MAX; new.len() + 1];
    for n in (0..new.len()).rev() {
        next_paired[n] = next_paired[n + 1].min(pairs[n].unwrap_or(usize::MAX));
    }
    let mut last: Option<usize> = None;
    for n in 0..new.len() {
        if pairs[n].is_none() && is_anonymous(&new[n]) {
            let fits = |o: usize| {
                old[o].asset_type == new[n].asset_type
                    && last.is_none_or(|l| o > l)
                    && o < next_paired[n + 1]
            };
            if let Some(at) = free.iter().position(|&o| fits(o)) {
                pairs[n] = Some(free.remove(at));
            }
        }
        if let Some(o) = pairs[n] {
            last = Some(last.map_or(o, |l| l.max(o)));
        }
    }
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

    // Every entry that differs, removals first, then the rest in new-list
    // order.
    fn diff(old: &[WorldJsonlAsset], new: &[WorldJsonlAsset]) -> Vec<Change> {
        changes(old, new, &pair(old, new))
    }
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

    // A line edited next to a removed one pairs with its own old line, not the
    // removed one before it.
    #[test]
    fn an_edit_beside_a_removal_keeps_its_own_entry() {
        let old = [
            prop("Prop#0", 1.0),
            prop("Prop#1", 2.0),
            prop("Prop#2", 3.0),
        ];
        let new = [prop("Prop#0", 2.0), prop("Prop#1", 5.0)];
        assert_eq!(pair(&old, &new), [Some(1), Some(2)]);
        assert_eq!(
            diff(&old, &new),
            [
                Change::Removed { old: 0 },
                Change::Changed { old: 2, new: 1 }
            ]
        );
    }

    #[test]
    fn a_reordered_line_does_not_keep_the_order() {
        let old = [prop("a", 1.0), prop("b", 2.0)];
        let new = [prop("b", 2.0), prop("a", 1.0)];
        let pairs = pair(&old, &new);
        assert_eq!(pairs, [Some(1), Some(0)]);
        assert!(!keeps_order(&pairs));
        assert!(keeps_order(&[Some(0), None, Some(2), None]));
    }

    #[test]
    fn an_added_line_continues_nothing() {
        let old = [prop("Prop#0", 1.0), prop("Prop#1", 3.0)];
        let new = [
            prop("Prop#0", 1.0),
            prop("Prop#1", 2.0),
            prop("Prop#2", 3.0),
        ];
        assert_eq!(pair(&old, &new), [Some(0), None, Some(1)]);
    }

    fn letters(text: &str) -> Vec<char> {
        text.chars().collect()
    }

    #[test]
    fn a_common_subsequence_keeps_both_orders() {
        let pairs = common_subsequence(&letters("AXA"), &letters("XA"));
        assert_eq!(pairs, [(1, 0), (2, 1)]);
        let pairs = common_subsequence(&letters("BA"), &letters("ABA"));
        assert_eq!(pairs, [(0, 1), (1, 2)]);
        assert!(common_subsequence(&letters("AB"), &letters("CD")).is_empty());
    }

    #[test]
    fn the_single_pass_keeps_both_orders() {
        assert_eq!(in_order(&letters("AXA"), &letters("XA")), [(1, 0), (2, 1)]);
        assert_eq!(in_order(&letters("ABA"), &letters("AA")), [(0, 0), (2, 1)]);
    }

    // Identical anonymous lines pair with the copies where they stood, so a
    // removal or an insertion around them keeps the order.
    #[test]
    fn duplicate_lines_pair_in_order() {
        let a = |label: &str| prop(label, 1.0);
        let x = |label: &str| prop(label, 9.0);
        let old = [a("Prop#0"), x("Prop#1"), a("Prop#2")];
        let new = [x("Prop#0"), a("Prop#1")];
        let pairs = pair(&old, &new);
        assert!(keeps_order(&pairs), "{pairs:?}");
        assert_eq!(diff(&old, &new), [Change::Removed { old: 0 }]);

        let old = [x("Prop#0"), a("Prop#1")];
        let new = [a("Prop#0"), x("Prop#1"), a("Prop#2")];
        let pairs = pair(&old, &new);
        assert!(keeps_order(&pairs), "{pairs:?}");
        assert_eq!(diff(&old, &new), [Change::Added { new: 0 }]);
    }
}
