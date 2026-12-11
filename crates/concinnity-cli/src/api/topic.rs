//! What a tool is about, which is how the reference groups the tools.

/// The subject of a tool.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Topic {
    Session,
    App,
    Content,
    Performance,
    Camera,
    Rendering,
    World,
    Animation,
    Settings,
}

impl Topic {
    /// Every topic, in the order the reference lists them.
    pub(crate) const ALL: [Self; 9] = [
        Self::Session,
        Self::App,
        Self::Content,
        Self::Performance,
        Self::Camera,
        Self::Rendering,
        Self::World,
        Self::Animation,
        Self::Settings,
    ];
}
