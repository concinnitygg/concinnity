// Persisted behavior state, the one thing this crate lends
// `concinnity_engine::simulation::behavior::BehaviorSystem`: a `state` record on
// the place's save shelf. The state's shape and its keying are the system's (see
// `concinnity_engine::simulation::behavior::BehaviorState`); what this owns is
// the record.

use concinnity_engine::simulation::behavior::{BehaviorState, BehaviorStore};

use super::place::Place;
use super::shelf::{self, Shelf};

const RECORD: &str = "state";

#[derive(Debug)]
pub(crate) struct ShelfStore(Box<dyn Shelf>);

impl ShelfStore {
    // The store on `place`'s save shelf.
    pub(crate) fn new(place: &Place<'_>) -> Self {
        Self(place.saves("cn-behav-save"))
    }
}

impl BehaviorStore for ShelfStore {
    fn read(&self) -> Option<BehaviorState> {
        shelf::load(&*self.0, RECORD, "BehaviorSystem: saved state")
    }

    fn write(&self, state: &BehaviorState) {
        shelf::store(&*self.0, RECORD, state, "BehaviorSystem: state");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::components::{
        Behavior, BehaviorExpr, BehaviorNode, BehaviorSource, Variables,
    };
    use concinnity_engine::ecs::World;

    // The store this host attaches is reached by a `save` node and read back at the
    // next start: the seam between the system and the file is live, not just
    // constructible.
    #[test]
    fn a_saving_world_restores_its_variable_through_the_file_store() {
        use concinnity_engine::components::{BehaviorLiteral, VariableDecl};
        use concinnity_engine::ecs::System;
        use concinnity_engine::simulation::behavior::{BehaviorStore, BehaviorSystem};

        let tree = concinnity_testing::TempTree::new();
        let state_tree = concinnity_host::store::paths::StateTree::at(tree.path());
        let place = Place::Files(&state_tree);

        let saver = || Behavior {
            on: BehaviorSource::Start,
            body: vec![
                BehaviorNode::Set {
                    var: "visits".into(),
                    value: BehaviorExpr::Int(1),
                    add: true,
                },
                BehaviorNode::Save,
            ],
            ..Default::default()
        };
        let declared = || Variables {
            vars: vec![VariableDecl {
                name: "visits".into(),
                value: BehaviorLiteral::Int(0),
            }],
        };

        // One run: the `save` node's write reaches the file.
        let run = |expected: i32, what: &str| {
            let mut world = World::new();
            world.add_component(saver());
            world.add_component(declared());
            let mut system = BehaviorSystem::new().with_store(Box::new(ShelfStore::new(&place)));
            system.init(&mut world.context());
            system.step(&mut world.context());
            // Dropping the system flushes its pending save.
            drop(system);

            let state = ShelfStore::new(&place)
                .read()
                .expect("the save node wrote through the store");
            assert_eq!(
                state.vars.get("visits"),
                Some(&BehaviorLiteral::Int(expected)),
                "{what}"
            );
        };

        run(1, "the tick's value reached the file");
        run(2, "the second run started from what the first stored");
    }

    // A written state reads back from its file.
    #[test]
    fn state_round_trips_through_the_file() {
        use concinnity_engine::components::BehaviorLiteral;
        use concinnity_engine::simulation::behavior::{BehaviorState, BehaviorStore};

        let tree = concinnity_testing::TempTree::new();
        let state_tree = concinnity_host::store::paths::StateTree::at(tree.path());
        let store = ShelfStore::new(&Place::Files(&state_tree));
        assert!(store.read().is_none(), "nothing written yet");

        let mut state = BehaviorState::default();
        state.vars.insert("score".into(), BehaviorLiteral::Int(12));
        state.fired.push((3, 0xfeed));
        store.write(&state);
        let back = store.read().expect("state readable");
        assert!(state_tree.saves_dir().join(RECORD).exists());
        assert_eq!(back.vars.get("score"), Some(&BehaviorLiteral::Int(12)));
        assert_eq!(back.fired, vec![(3, 0xfeed)]);
    }
}
