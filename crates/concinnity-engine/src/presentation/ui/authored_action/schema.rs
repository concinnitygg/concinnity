// The action's authored form as the schema describes it, for authoring tools
// and the generated reference.

use crate::components::{AuthoredAction, UiAction};
use crate::ecs::schema::{Body, Described, FieldType, TypeSchema, VariantPayload, VariantSchema};

const fn bare(name: &'static str, doc: &'static str) -> VariantSchema {
    VariantSchema {
        name,
        doc,
        payload: VariantPayload::Bare,
    }
}

const fn keyed(name: &'static str, doc: &'static str, payload: fn() -> FieldType) -> VariantSchema {
    VariantSchema {
        name,
        doc,
        payload: VariantPayload::Value(payload),
    }
}

pub(super) static ACTION: TypeSchema = TypeSchema {
    name: "Action",
    doc: "What a [HitRegion](#hitregion) click or a [KeyBinding](#keybinding) press does.\n\
          \n\
          An action that names nothing is written as its name; one that names\n\
          something is an object with the action as its only key, e.g.\n\
          `{\"show\": \"pause\"}`. A `setting:` binding names a\n\
          [SettingKey](#settingkey), e.g. `setting:vsync`.",
    body: Body::Variants(&[
        bare("quit", "Stop the application."),
        keyed(
            "scene",
            "Change to the named [Scene](#scene), dismissing every open screen.",
            || FieldType::Reference(&["Scene"]),
        ),
        keyed(
            "show",
            "Show the named [Screen](#screen), replacing the top of the stack.",
            || FieldType::Reference(&["Screen"]),
        ),
        keyed(
            "push",
            "Open the named [Screen](#screen) on top of what is showing.",
            || FieldType::Reference(&["Screen"]),
        ),
        keyed(
            "toggle",
            "Close the named [Screen](#screen) if it is on top, open it otherwise.",
            || FieldType::Reference(&["Screen"]),
        ),
        bare("hide", "Close the top [Screen](#screen)."),
        bare(
            "toggle_hud",
            "Hide the [StatHud](#stathud) chips if they are showing, show them otherwise.",
        ),
        keyed(
            "screenshot",
            "Save this many consecutive presented frames, starting with the next, as lossless PNG images \
             in the run's screenshot folder: `screenshots` under the working directory, unless \
             the app was launched with another (`--screenshots-dir`). A burst of several frames \
             follows something that moves from frame to frame.",
            || FieldType::Integer,
        ),
        keyed("story", "Drive the story system.", || {
            FieldType::Enum(&STORY_COMMAND)
        }),
        keyed(
            "set",
            "Set the value a binding (`setting:`, `var:`, or `state:`) names: `{\"binding\": \"state:mode\", \"value\": 2}`.",
            || FieldType::Object,
        ),
        keyed(
            "flip",
            "Turn the boolean a binding (`setting:`, `var:`, or `state:`) names over.",
            || FieldType::Str,
        ),
        keyed(
            "add",
            "Add to the number a binding (`setting:`, `var:`, or `state:`) names: `{\"binding\": \"var:score\", \"by\": 1}`.",
            || FieldType::Object,
        ),
        keyed(
            "step",
            "Step the setting or whole number a binding (`setting:`, `var:`, or `state:`) names: `{\"binding\": \"setting:vsync\", \"by\": -1}`.",
            || FieldType::Object,
        ),
        keyed(
            "emit",
            "Tell the app's own systems, which read it as a `UiEvent`: a name, `\"save\"`, or a name and a value, `{\"name\": \"pick\", \"value\": 3}`.",
            || FieldType::Str,
        ),
        keyed(
            "setting",
            "Capture a key or button for a rebind setting, or open a setting's dropdown list: `{\"key\": \"<setting>\", \"verb\": \"rebind\"}` or `\"open\"`.",
            || FieldType::Object,
        ),
    ]),
    default: None,
};

pub(super) static STORY_COMMAND: TypeSchema = TypeSchema {
    name: "StoryCommand",
    doc: "What an [Action](#action) does to the story. An index-carrying\n\
          command is an object with its name as the only key, e.g. `{\"choose\": 1}`.",
    body: Body::Variants(&[
        bare("start", "Reset to the first node and show the stage."),
        bare(
            "continue",
            "Resume from the saved position, or start fresh when no save exists.",
        ),
        bare(
            "advance",
            "Advance the current page: complete a mid-reveal, else move on.",
        ),
        keyed(
            "choose",
            "Pick the current choice menu's option by index.",
            || FieldType::Integer,
        ),
        keyed("slot", "Pick a slot in the open slot overlay.", || {
            FieldType::Integer
        }),
        bare("auto", "Toggle auto-advance."),
        bare("skip", "Toggle fast-forward, which stops at menus."),
        bare("log", "Toggle the dialogue-history overlay."),
        bare("save", "Open the slot overlay in save mode."),
        bare("load", "Open the slot overlay in load mode."),
        bare("pause", "Toggle the pause menu over the stage."),
        bare(
            "settings",
            "Open the settings screen, remembering the menu that opened it.",
        ),
        bare(
            "settings_back",
            "Close the settings screen, returning to the menu that opened it.",
        ),
    ]),
    default: None,
};

impl<C, S> Described for AuthoredAction<C, S> {
    const TYPE: FieldType = FieldType::Enum(&ACTION);
}

impl Described for UiAction {
    const TYPE: FieldType = FieldType::Enum(&ACTION);
}
