// The stand-in handle a body holds for a copy it asked for this run. Bodies
// evaluate in parallel and create nothing, so a bound copy is known by its
// place among the run's bound spawns until the write phase gives it an entity.

use core::num::NonZeroU32;

use crate::ecs::Entity;
use crate::simulation::behavior::value::Val;

// The bound spawns one run can address; a spawn past this binds nothing. The
// handles sit at the top of the index range, below `Entity::dangling`, where
// the allocator never reaches.
const MAX_BOUND: u32 = 1 << 20;

/// The stand-in for a run's `n`th bound spawn.
pub(super) fn handle(n: usize) -> Option<Entity> {
    let n = u32::try_from(n).ok().filter(|n| *n < MAX_BOUND)?;
    Some(Entity::new(u32::MAX - 1 - n, NonZeroU32::MIN))
}

/// Which of the run's bound spawns `entity` stands in for, or `None` for a real
/// entity.
pub(super) fn index(entity: Entity) -> Option<usize> {
    let n = (u32::MAX - 1).checked_sub(entity.index())?;
    (n < MAX_BOUND).then_some(n as usize)
}

/// The real entity behind `entity`, given the ones made for the run's bound
/// spawns so far. `None` when that spawn makes nothing.
pub(super) fn resolve(spawned: &[Option<Entity>], entity: Entity) -> Option<Entity> {
    match index(entity) {
        Some(n) => spawned.get(n).copied().flatten(),
        None => Some(entity),
    }
}

/// [`resolve`] for a bound value.
pub(super) fn resolve_val(spawned: &[Option<Entity>], value: Val) -> Option<Val> {
    match value {
        Val::Entity(entity) => resolve(spawned, entity).map(Val::Entity),
        value => Some(value),
    }
}
