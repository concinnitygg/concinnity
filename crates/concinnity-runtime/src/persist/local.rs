//! Records in a browser page's local storage, which holds text: each record is
//! its bytes in hex under a key that starts with the page's prefix. Local
//! storage is per site, so the prefix names the page's directory, keeping
//! applications served from one site apart.

/// The key prefix for a page at `pathname`: its directory.
pub(super) fn prefix_for(pathname: &str) -> String {
    let directory = pathname.rfind('/').map_or("/", |end| &pathname[..=end]);
    format!("concinnity:{directory}")
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub(super) use browser::{LocalShelf, page_prefix};

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod browser {
    use super::super::shelf::Shelf;

    /// The prefix for the page this runs in, or `None` outside a page.
    pub(in super::super) fn page_prefix() -> Option<String> {
        let pathname = web_sys::window()?.location().pathname().ok()?;
        Some(super::prefix_for(&pathname))
    }

    /// Records in the page's local storage.
    #[derive(Debug)]
    pub(in super::super) struct LocalShelf {
        prefix: String,
    }

    impl LocalShelf {
        pub(in super::super) fn new(prefix: String) -> Self {
            Self { prefix }
        }

        fn key(&self, name: &str) -> String {
            format!("{}{name}", self.prefix)
        }

        fn storage() -> std::io::Result<web_sys::Storage> {
            web_sys::window()
                .and_then(|window| window.local_storage().ok().flatten())
                .ok_or_else(|| std::io::Error::other("the page has no local storage"))
        }
    }

    impl Shelf for LocalShelf {
        fn read(&self, name: &str) -> std::io::Result<Option<Vec<u8>>> {
            let text = Self::storage()?
                .get_item(&self.key(name))
                .map_err(|e| js_error(&e))?;
            text.map(|text| hex::decode(text).map_err(std::io::Error::other))
                .transpose()
        }

        fn write(&self, name: &str, bytes: Vec<u8>) {
            self.change(name, "save to", |storage, key| {
                storage.set_item(key, &hex::encode(&bytes))
            });
        }

        fn remove(&self, name: &str) {
            self.change(name, "remove from", web_sys::Storage::remove_item);
        }

        fn exists(&self, name: &str) -> bool {
            Self::storage()
                .ok()
                .and_then(|storage| storage.get_item(&self.key(name)).ok().flatten())
                .is_some()
        }
    }

    impl LocalShelf {
        // Make `change` to the record called `name`, warning that it could not
        // `action` the page's storage if it fails.
        fn change(
            &self,
            name: &str,
            action: &str,
            change: impl FnOnce(&web_sys::Storage, &str) -> Result<(), wasm_bindgen::JsValue>,
        ) {
            let key = self.key(name);
            let changed = Self::storage()
                .and_then(|storage| change(&storage, &key).map_err(|e| js_error(&e)));
            if let Err(e) = changed {
                tracing::warn!("{key}: could not {action} the page's storage: {e}");
            }
        }
    }

    fn js_error(e: &wasm_bindgen::JsValue) -> std::io::Error {
        std::io::Error::other(format!("{e:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Pages in different directories of one site keep apart; pages in one
    // directory share.
    #[test]
    fn the_prefix_names_the_pages_directory() {
        assert_eq!(prefix_for("/"), "concinnity:/");
        assert_eq!(prefix_for("/index.html"), "concinnity:/");
        assert_eq!(prefix_for("/games/arena/"), "concinnity:/games/arena/");
        assert_eq!(
            prefix_for("/games/arena/index.html"),
            "concinnity:/games/arena/"
        );
        assert_ne!(prefix_for("/games/arena/"), prefix_for("/games/meadow/"));
        assert_eq!(prefix_for(""), "concinnity:/");
    }
}
