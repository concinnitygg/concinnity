use std::time::Duration;

/// How often each side says it is still there.
pub const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(1);

/// How long a side can go unheard before its connection counts as lost.
pub const SILENCE_TIMEOUT: Duration = Duration::from_secs(10);

/// How often the host shares what changed in the world.
pub const UPDATE_INTERVAL: Duration = Duration::from_millis(50);

/// How long joining may take, on either side.
pub const JOIN_TIMEOUT: Duration = Duration::from_secs(10);

/// How long a player who lost their connection keeps their place.
pub const RETURN_WINDOW: Duration = Duration::from_secs(30);

const _: () = assert!(KEEP_ALIVE_INTERVAL.as_millis() * 5 <= SILENCE_TIMEOUT.as_millis());
