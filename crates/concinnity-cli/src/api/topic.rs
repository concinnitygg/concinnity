//! What a tool is about, which is how the reference groups the tools.

/// The subject of a tool.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Topic {
    Session,
    Vendor,
    Agent,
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
    pub(crate) const ALL: [Self; 11] = [
        Self::Session,
        Self::Vendor,
        Self::Agent,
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
