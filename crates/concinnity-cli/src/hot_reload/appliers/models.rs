//! A `Model`. The running world keeps no models past startup: a prop added
//! live reads its model's sub-meshes from the save. So an added one only has
//! to have compiled.

use concinnity_engine::components::Model;

use super::Addition;

pub(super) fn add(add: &mut Addition<'_>) -> Result<(), String> {
    add.built
        .get_by_id::<Model>(add.built_id)
        .map(|_| ())
        .ok_or_else(|| "the saved world has no such model".to_string())
}
