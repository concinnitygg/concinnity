//! What a search asks, and what a host answers.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::identity::HostKey;
use crate::message::Message;

/// Every question is this long, so that an answer is never longer than what
/// it took to ask for it.
pub(super) const QUESTION_BYTES: usize = 160;

/// Room for the longest answer.
pub(super) const MAX_ANSWER_BYTES: usize = 8 + 8 + 3 + 32 + 1 + WorldName::MAX_BYTES;

const _: () = assert!(MAX_ANSWER_BYTES <= QUESTION_BYTES);

// Tell these packets from anything else that arrives.
const QUESTION: [u8; 8] = *b"cn-find1";
const ANSWER: [u8; 8] = *b"cn-host1";

/// Which app this is: the same number for all its versions, and a different
/// one for every other app. A search finds only worlds of the same app.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppId(pub [u8; 32]);

/// The name a world is listed under: 1 to 64 bytes of visible text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct WorldName(String);

/// Text that cannot be the name of a world.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error(
    "a world's name is 1 to {} bytes of visible text",
    WorldName::MAX_BYTES
)]
pub struct InvalidWorldName;

impl WorldName {
    const MAX_BYTES: usize = 64;

    /// The name as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for WorldName {
    type Error = InvalidWorldName;

    fn try_from(text: String) -> Result<Self, InvalidWorldName> {
        let fits = text.len() <= Self::MAX_BYTES && !text.trim().is_empty();
        // The name ends as if a space came next.
        let before = std::iter::once(' ').chain(text.chars());
        let mut pairs = before.zip(text.chars().chain([' ']));
        if fits && pairs.all(|(before, c)| can_follow(before, c)) {
            Ok(Self(text))
        } else {
            Err(InvalidWorldName)
        }
    }
}

impl fmt::Display for WorldName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

// Characters that show nothing, or change the direction of the text around
// them: Unicode's Default_Ignorable_Code_Point without what `can_follow`
// allows, line breaks, and the blanks that do not count as whitespace.
fn is_hidden(c: char) -> bool {
    c.is_control()
        || matches!(c,
            '\u{ad}' | '\u{34f}' | '\u{61c}' | '\u{115f}'..='\u{1160}'
            | '\u{17b4}'..='\u{17b5}' | '\u{200b}'
            | '\u{200e}'..='\u{200f}' | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}' | '\u{2800}' | '\u{3164}' | '\u{feff}'
            | '\u{ffa0}' | '\u{fff0}'..='\u{fffb}' | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}' | '\u{e0000}'..='\u{e0fff}')
}

// Whether `c` can come right after `before`. Some characters that show nothing
// alone are needed by emoji and some scripts, but only next to visible ones.
fn can_follow(before: char, c: char) -> bool {
    let is_joiner = |c| matches!(c, '\u{180e}' | '\u{200c}'..='\u{200d}');
    let is_selector = |c| matches!(c, '\u{180b}'..='\u{180d}' | '\u{180f}' | '\u{fe00}'..='\u{fe0f}' | '\u{e0100}'..='\u{e01ef}');
    // They turn a black flag into another one.
    let is_tag = |c| matches!(c, '\u{e0020}'..='\u{e007f}');
    if is_joiner(c) {
        !before.is_whitespace() && !is_joiner(before)
    } else if is_selector(c) {
        !before.is_whitespace() && !is_joiner(before) && !is_selector(before) && !is_tag(before)
    } else if is_tag(c) {
        before == '\u{1f3f4}' || is_tag(before)
    } else {
        !(is_hidden(c) || is_joiner(before) && c.is_whitespace())
    }
}

/// Which worlds of this app are there?
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Question {
    kind: [u8; 8],
    pub(super) app: AppId,
    /// Comes back in the answer, so that only those who were asked can answer.
    pub(super) nonce: [u8; 8],
}

impl Question {
    /// `None` when the system has no randomness to give.
    pub(super) fn new(app: AppId) -> Option<Self> {
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce).ok()?;
        Some(Self {
            kind: QUESTION,
            app,
            nonce,
        })
    }

    pub(super) fn encode(&self) -> [u8; QUESTION_BYTES] {
        let mut bytes = [0; QUESTION_BYTES];
        let written = postcard::to_slice(self, &mut bytes);
        debug_assert!(written.is_ok(), "a question outgrew its size");
        bytes
    }

    pub(super) fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != QUESTION_BYTES {
            return None;
        }
        let (question, _padding) = postcard::take_from_bytes::<Self>(bytes).ok()?;
        (question.kind == QUESTION).then_some(question)
    }
}

/// There is this one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Answer {
    kind: [u8; 8],
    pub(super) nonce: [u8; 8],
    pub(super) port: u16,
    pub(super) key: HostKey,
    pub(super) name: WorldName,
}

impl Answer {
    pub(super) fn new(port: u16, key: HostKey, name: WorldName) -> Self {
        Self {
            kind: ANSWER,
            nonce: [0; 8],
            port,
            key,
            name,
        }
    }

    pub(super) fn encode(&self) -> Message<MAX_ANSWER_BYTES> {
        Message::encode(self)
    }

    pub(super) fn decode(bytes: &[u8]) -> Option<Self> {
        let answer: Self = crate::message::decode(bytes)?;
        (answer.kind == ANSWER).then_some(answer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_answer_fits_and_reads_back() {
        let name = "w".repeat(WorldName::MAX_BYTES).try_into().unwrap();
        let mut answer = Answer::new(u16::MAX, HostKey([255; 32]), name);
        answer.nonce = [255; 8];
        let bytes = answer.encode();
        assert_eq!(bytes.as_bytes().len(), MAX_ANSWER_BYTES);
        assert_eq!(Answer::decode(bytes.as_bytes()), Some(answer));
    }

    #[test]
    fn only_a_whole_question_is_read() {
        let question = Question::new(AppId([7; 32])).unwrap();
        let bytes = question.encode();
        assert_eq!(Question::decode(&bytes), Some(question));
        // A short one could be used to send someone else more than it took.
        assert_eq!(Question::decode(&bytes[..QUESTION_BYTES - 1]), None);
        assert_eq!(Question::decode(&[0; QUESTION_BYTES]), None);
        assert_eq!(Answer::decode(&bytes), None);
    }

    #[test]
    fn a_world_name_is_short_visible_text() {
        let is_valid = |text: &str| WorldName::try_from(text.to_string()).is_ok();
        assert!(is_valid("Grandma's caf\u{e9}"));
        assert!(!is_valid(""));
        assert!(!is_valid("  "));
        assert!(!is_valid("two\nlines"));
        assert!(!is_valid("back\u{202e}ward"));
        assert!(!is_valid("a\u{61c}b"));
        for blank in "\u{200b}\u{2060}\u{feff}\u{3164}\u{115f}\u{ad}\u{200d}\u{fe0f}".chars() {
            assert!(!is_valid(&format!(" {blank}")), "{blank:?}");
        }
        assert!(
            is_valid("\u{2764}\u{fe0f}\u{200d}\u{1f525}"),
            "joined emoji"
        );
        let wales = "\u{1f3f4}\u{e0067}\u{e0062}\u{e0077}\u{e006c}\u{e0073}\u{e007f}";
        assert!(is_valid(wales));
        assert!(is_valid("\u{845b}\u{e0100}"), "an ideographic variation");
        assert!(is_valid("\u{1820}\u{180b}"), "a Mongolian variation");
        assert!(is_valid("\u{182c}\u{1820}\u{1837}\u{180e}\u{1820}"));
        assert!(!is_valid("World\u{200d}"));
        assert!(!is_valid("World\u{e0067}"));
        assert!(!is_valid("World \u{e0100}"));
        assert!(!is_valid(&"w".repeat(65)));
    }
}
