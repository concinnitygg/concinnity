// Story saves on the place's save shelf: the auto-save is `auto`, manual slots
// are `save1`.. (1-based, matching the slot-menu labels). The save's shape is
// `concinnity_engine::story::StorySave`; what this owns is the records. A
// preview session saves to memory instead, so the save UI works without
// touching the player's saves and every session starts fresh.

use concinnity_engine::story::{SaveSlot, StorySave, StoryStore};

use super::place::Place;
use super::shelf::{self, MemoryShelf, Shelf};

// The store a session saves to: the player's saves at `place`, or for a
// preview session (`transient`) a sandbox that lives as long as the store.
pub(crate) fn for_session(place: &Place<'_>, transient: bool) -> Box<dyn StoryStore> {
    let shelf: Box<dyn Shelf> = if transient {
        Box::<MemoryShelf>::default()
    } else {
        place.saves("cn-story-save")
    };
    Box::new(ShelfStore(shelf))
}

#[derive(Debug)]
struct ShelfStore(Box<dyn Shelf>);

fn record(slot: SaveSlot) -> String {
    match slot {
        SaveSlot::Auto => "auto".to_string(),
        SaveSlot::Manual(i) => format!("save{}", i + 1),
    }
}

impl StoryStore for ShelfStore {
    fn read(&self, slot: SaveSlot) -> Option<StorySave> {
        shelf::load(&*self.0, &record(slot), "story: save")
    }

    fn write(&self, slot: SaveSlot, save: &StorySave) {
        shelf::store(&*self.0, &record(slot), save, "story:");
    }

    fn remove(&self, slot: SaveSlot) {
        self.0.remove(&record(slot));
    }

    fn exists(&self, slot: SaveSlot) -> bool {
        self.0.exists(&record(slot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_host::store::paths::StateTree;
    use std::collections::BTreeMap;

    fn save(slug: &str) -> StorySave {
        StorySave {
            slug: slug.to_string(),
            page: 2,
            vars: BTreeMap::from([("asked".to_string(), 1), ("gold".to_string(), 7)]),
        }
    }

    // Each slot round-trips through its own file; a missing or unreadable file
    // reads as nothing, and a removal drops it.
    #[test]
    fn saves_round_trip_through_their_files() {
        let tree = concinnity_testing::TempTree::new();
        let state = StateTree::at(tree.path());
        let store = for_session(&Place::Files(&state), false);
        assert!(store.read(SaveSlot::Auto).is_none());
        store.write(SaveSlot::Auto, &save("meadow"));
        store.write(SaveSlot::Manual(1), &save("cave"));
        assert_eq!(store.read(SaveSlot::Auto), Some(save("meadow")));
        assert!(store.exists(SaveSlot::Manual(1)));
        assert!(tree.join("saves/save2").exists());
        assert!(!store.exists(SaveSlot::Manual(0)));

        tree.write("saves/auto", b"not cbor");
        assert!(store.read(SaveSlot::Auto).is_none());
        store.remove(SaveSlot::Manual(1));
        assert!(!store.exists(SaveSlot::Manual(1)));
    }

    // A preview session saves to memory: its slots round-trip, and the
    // player's save files are neither read nor written.
    #[test]
    fn a_preview_session_leaves_the_save_files_alone() {
        let dir = concinnity_testing::TempTree::new();
        let tree = StateTree::at(dir.path());
        let place = Place::Files(&tree);
        for_session(&place, false).write(SaveSlot::Auto, &save("real"));

        let preview = for_session(&place, true);
        assert!(preview.read(SaveSlot::Auto).is_none());
        preview.write(SaveSlot::Auto, &save("preview"));
        preview.write(SaveSlot::Manual(0), &save("slot"));
        assert_eq!(preview.read(SaveSlot::Auto), Some(save("preview")));
        assert!(preview.exists(SaveSlot::Manual(0)));
        preview.remove(SaveSlot::Manual(0));
        assert!(!preview.exists(SaveSlot::Manual(0)));
        drop(preview);

        assert_eq!(
            for_session(&place, false).read(SaveSlot::Auto),
            Some(save("real"))
        );
        assert!(!dir.join("saves/save1").exists());
        assert!(for_session(&place, true).read(SaveSlot::Auto).is_none());
    }
}
