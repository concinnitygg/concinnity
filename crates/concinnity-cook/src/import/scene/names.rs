// Asset ids that stay distinct within one scene expansion.

use std::collections::HashSet;

use crate::authoring::world::ID_KEY;

pub(super) struct UniqueNames {
    taken: HashSet<String>,
}

impl UniqueNames {
    // Every id `entries` already uses is taken.
    pub(super) fn new(entries: &[serde_json::Value]) -> Self {
        Self {
            taken: entries
                .iter()
                .filter_map(|e| e["args"][ID_KEY].as_str().map(str::to_string))
                .collect(),
        }
    }

    pub(super) fn reserve(&mut self, name: String) {
        self.taken.insert(name);
    }

    // `name` itself the first time it is asked for, then `name_2`, `name_3`
    // and so on.
    pub(super) fn claim(&mut self, name: String) -> String {
        if self.taken.insert(name.clone()) {
            return name;
        }
        let mut n = 2u64;
        loop {
            let candidate = format!("{name}_{n}");
            if self.taken.insert(candidate.clone()) {
                return candidate;
            }
            n += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_names_are_numbered_around_the_ones_in_use() {
        let entries = [serde_json::json!({"type": "Mesh", "args": {"$id": "box"}})];
        let mut names = UniqueNames::new(&entries);
        names.reserve("cam".to_string());
        assert_eq!(names.claim("crate".to_string()), "crate");
        assert_eq!(names.claim("crate_2".to_string()), "crate_2");
        assert_eq!(names.claim("crate".to_string()), "crate_3");
        assert_eq!(names.claim("box".to_string()), "box_2");
        assert_eq!(names.claim("cam".to_string()), "cam_2");
    }
}
