//! Print the reference: the topic list, one topic's page, or the topics a word
//! is mentioned in.

/// Print the page `topic` names, the topics whose page mentions `search`, or
/// with neither, the list of every topic.
pub(crate) fn docs(topic: Option<&str>, search: Option<&str>) -> std::io::Result<()> {
    let text = match (topic, search) {
        (_, Some(word)) => concinnity_api::docs::search(word)?,
        (Some(topic), None) => concinnity_api::docs::topic_page(topic)?,
        (None, None) => concinnity_api::docs::topic_list(),
    };
    print!("{text}");
    Ok(())
}
