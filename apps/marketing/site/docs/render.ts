// A docs/ page's markdown as HTML.

import type { Element, ElementContent, Root, RootContent } from "hast";
import rehypeSlug from "rehype-slug";
import rehypeStringify from "rehype-stringify";
import remarkGfm from "remark-gfm";
import remarkParse from "remark-parse";
import remarkRehype from "remark-rehype";
import { unified } from "unified";

export interface Rendered {
  /** The text of the page's first top-level heading. */
  title: string;
  /** The text of the page's first paragraph. */
  summary: string;
  html: string;
}

/** The page without the marker each generated page opens with. */
export function stripMarker(markdown: string): string {
  return markdown.replace(/^\s*<!--[\s\S]*?-->\s*/, "");
}

/**
 * `markdown` as HTML, with each heading given an id for in-page links and each
 * link's address passed through `link`. Raw HTML in the markdown is dropped.
 */
export function renderMarkdown(markdown: string, link: (href: string) => string): Rendered {
  let title = "";
  let summary = "";
  const tree = unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkRehype)
    .use(rehypeSlug)
    .use(() => (root: Root) => {
      walk(root.children, (el) => {
        if (el.tagName === "a" && typeof el.properties.href === "string") {
          el.properties.href = link(el.properties.href);
        } else if (el.tagName === "h1" && !title) {
          title = textOf(el.children);
        } else if (el.tagName === "p" && !summary) {
          summary = textOf(el.children).replace(/\s+/g, " ").trim();
        }
      });
    });
  const html = tree.use(rehypeStringify).processSync(markdown).toString();
  return { title, summary, html };
}

function walk(nodes: (RootContent | ElementContent)[], visit: (el: Element) => void): void {
  for (const node of nodes) {
    if (node.type === "element") {
      visit(node);
      walk(node.children, visit);
    }
  }
}

function textOf(nodes: ElementContent[]): string {
  return nodes
    .map((node) => (node.type === "text" ? node.value : node.type === "element" ? textOf(node.children) : ""))
    .join("");
}
