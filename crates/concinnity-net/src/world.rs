use crate::message::Change;
use crate::rotation::Rotation;
use crate::thing::{InvalidThing, MAX_THING_BYTES, Motion, Thing, ThingId};

/// The things in a world, each under its own number.
#[derive(Debug, Default)]
pub struct World {
    slots: Vec<Slot>,
    // Counts the changes made since the world opened.
    changes: u64,
}

/// What one number stands for, which may be nothing.
#[derive(Debug, Default)]
pub(crate) struct Slot {
    is_used: bool,
    // Goes up each time a thing is removed, to tell apart two things that used
    // the same number.
    life: u32,
    motion: Motion,
    rotation: Rotation,
    bytes: Vec<u8>,
    /// The latest change to it, or 0 while it is as the app starts it.
    pub(crate) changed: u64,
    /// The latest change to its rotation.
    pub(crate) turned: u64,
    /// The latest change to more than its motion and rotation.
    pub(crate) remade: u64,
}

impl World {
    /// A world with nothing in it.
    pub fn new() -> Self {
        Self::default()
    }

    /// Puts a thing in the world, or updates the one with that number.
    ///
    /// # Errors
    ///
    /// When the thing cannot be shared. The world is left as it was.
    pub fn set(&mut self, id: ThingId, thing: Thing<'_>) -> Result<(), InvalidThing> {
        let motion = Motion::new(thing.position, thing.velocity)?;
        let rotation = Rotation::new(thing.rotation)?;
        if thing.bytes.len() > MAX_THING_BYTES {
            return Err(InvalidThing::TooManyBytes);
        }
        if self.slots.len() <= id.index() {
            self.slots.resize_with(id.index() + 1, Slot::default);
        }
        let Some(slot) = self.slots.get_mut(id.index()) else {
            return Err(InvalidThing::Number);
        };
        let is_same_kind = slot.is_used && slot.bytes == thing.bytes;
        let has_moved = !slot.motion.is_near(thing.position, thing.velocity);
        let has_turned = !slot.rotation.is_near(thing.rotation);
        if is_same_kind && !has_moved && !has_turned {
            return Ok(());
        }
        self.changes += 1;
        slot.changed = self.changes;
        if has_moved {
            slot.motion = motion;
        }
        if has_turned {
            slot.turned = self.changes;
            slot.rotation = rotation;
        }
        if !is_same_kind {
            slot.remade = self.changes;
            slot.is_used = true;
            slot.bytes.clear();
            slot.bytes.extend_from_slice(thing.bytes);
        }
        Ok(())
    }

    /// Takes a thing out of the world. Returns `false` when it was not there.
    pub fn remove(&mut self, id: ThingId) -> bool {
        let slot = self.slots.get_mut(id.index()).filter(|slot| slot.is_used);
        let Some(slot) = slot else {
            return false;
        };
        self.changes += 1;
        slot.changed = self.changes;
        slot.remade = self.changes;
        slot.is_used = false;
        slot.life = slot.life.wrapping_add(1);
        true
    }

    // Counts everything in the world as already known to every player.
    pub(crate) fn mark_as_start(&mut self) {
        self.changes = 0;
        for slot in &mut self.slots {
            slot.life = 0;
            slot.changed = 0;
            slot.turned = 0;
            slot.remade = 0;
        }
    }

    pub(crate) fn slots(&self) -> &[Slot] {
        &self.slots
    }

    pub(crate) fn slot(&self, id: ThingId) -> Option<&Slot> {
        self.slots.get(id.index())
    }
}

impl Slot {
    /// What to tell a client. One that `knows_kind` already holds everything
    /// but the motion and rotation.
    pub(crate) fn change(&self, knows_kind: bool, knows_rotation: bool) -> Change<'_> {
        if !self.is_used {
            Change::Removed
        } else if knows_kind && knows_rotation {
            Change::Moved(self.motion)
        } else if knows_kind {
            Change::Turned(self.motion, self.rotation)
        } else {
            Change::Set {
                life: self.life,
                motion: self.motion,
                rotation: self.rotation,
                bytes: &self.bytes,
            }
        }
    }
}
