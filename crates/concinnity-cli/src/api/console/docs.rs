//! The reference pages this build generates, as the page's Docs tab reads them.

use std::sync::OnceLock;

use serde_json::{Value, json};

/// Every topic, grouped by kind under a heading, each with its summary.
pub(super) fn topics() -> &'static Value {
    static TOPICS: OnceLock<Value> = OnceLock::new();
    TOPICS.get_or_init(|| {
        crate::docs::topic_groups()
            .into_iter()
            .map(|(heading, topics)| {
                let topics: Vec<Value> = topics
                    .into_iter()
                    .map(|(name, summary)| json!({ "name": name, "summary": summary }))
                    .collect();
                json!({ "heading": heading, "topics": topics })
            })
            .collect()
    })
}

/// The markdown of the page `params` names by its `topic`.
pub(super) fn page(params: &Value) -> Result<Value, String> {
    let topic = params["topic"].as_str().ok_or("docs/page needs a topic")?;
    let markdown = crate::docs::topic_page(topic).map_err(|e| e.to_string())?;
    Ok(json!({ "topic": topic, "markdown": markdown }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_group_of_topics_has_pages() {
        let groups = topics().as_array().unwrap();
        assert!(groups.iter().any(|group| group["heading"] == "API"));
        for group in groups {
            // The first of each, since each page builds the whole reference.
            if let Some(topic) = group["topics"].as_array().unwrap().first() {
                let name = topic["name"].as_str().unwrap();
                let page = page(&json!({ "topic": name })).unwrap();
                assert!(
                    page["markdown"].as_str().is_some_and(|m| !m.is_empty()),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn a_page_that_is_not_there_is_refused() {
        assert!(page(&json!({ "topic": "NoSuchType" })).is_err());
        assert!(page(&json!({})).is_err());
    }
}
