// The reference pages link each other by file (`Prop.md`, `assets/AppConfig.md`,
// `cli.md#concinnity-mcp`) so they read as plain markdown. In the page each is
// the Docs route of the topic it names.

export const DOCS = "/docs";

// The topic a bare `/docs` shows: the index of every asset type.
export const INDEX_TOPIC = "assets";

export interface Target {
  to?: string;
  external?: boolean;
}

export function resolveDocLink(href: string | undefined): Target {
  if (!href) return {};
  if (/^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith("//")) {
    return { external: true };
  }
  if (href.startsWith("#")) return { to: href };
  const [file, hash = ""] = href.split("#", 2);
  const name = file.split("/").filter(Boolean).pop()?.replace(/\.md$/, "") ?? "";
  const topic = name === "" || name === "index" ? INDEX_TOPIC : name;
  return { to: `${DOCS}/${encodeURIComponent(topic)}${hash ? `#${hash}` : ""}` };
}

// The topic a Docs route names. A malformed one stays as written, which names
// no topic.
export function topicOf(path: string): string {
  const rest = path.slice(DOCS.length).replace(/^\/+|\/+$/g, "");
  return rest ? decoded(rest) : INDEX_TOPIC;
}

// `text` with its percent escapes decoded, or as it is when they are malformed.
export function decoded(text: string): string {
  try {
    return decodeURIComponent(text);
  } catch {
    return text;
  }
}

// The page without the marker each generated page opens with.
export function stripMarker(markdown: string): string {
  return markdown.replace(/^\s*<!--[\s\S]*?-->\s*/, "");
}
