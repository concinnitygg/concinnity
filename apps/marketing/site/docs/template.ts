// The docs page template: the built page shell, with markers where each
// page's own title, head links, sidebar and article go.

import { escapeHtml } from "./nav.ts";

export const SITE_ORIGIN = "https://concinnity.gg";

// The start of the docs link in the top bar, and not the one in the footer.
const TOPNAV_DOCS_LINK = /(?<=<nav class="topnav"(?:(?!<\/nav>)[^])*)<a href="\/docs\/"/;

export interface PageFields {
  title: string;
  summary: string;
  route: string;
  markdownRoute: string;
  nav: string;
  article: string;
}

/** `template` with the page's fields in place of its markers. */
export function fillTemplate(template: string, page: PageFields): string {
  const title = page.title ? `${page.title} | Concinnity docs` : "Concinnity docs";
  const head = [
    page.summary && `<meta name="description" content="${escapeHtml(page.summary)}" />`,
    `<link rel="canonical" href="${escapeHtml(SITE_ORIGIN + page.route)}" />`,
    `<link rel="alternate" type="text/markdown" href="${escapeHtml(page.markdownRoute)}" />`,
  ]
    .filter(Boolean)
    .join("\n    ");
  const toolbar =
    `<div class="doc-toolbar">` +
    `<a href="${escapeHtml(page.markdownRoute)}">View as Markdown</a>` +
    `<button class="copy" type="button" data-copy-page="${escapeHtml(page.markdownRoute)}">` +
    `<svg aria-hidden="true"><use href="#icon-copy" /></svg><span class="copy-label" aria-live="polite">Copy page</span>` +
    `</button></div>`;
  let html = replaceOnce(template, /<title>[^<]*<\/title>/, `<title>${escapeHtml(title)}</title>`);
  html = replaceOnce(html, "<!--docs:head-->", head);
  html = replaceOnce(html, TOPNAV_DOCS_LINK, '<a href="/docs/" aria-current="page"');
  html = replaceOnce(html, "<!--docs:nav-->", page.nav);
  return replaceOnce(html, "<!--docs:article-->", toolbar + page.article);
}

function replaceOnce(html: string, marker: string | RegExp, value: string): string {
  const match = typeof marker === "string" ? html.indexOf(marker) : html.search(marker);
  if (match < 0) {
    throw new Error(`the docs page template has no ${String(marker)}`);
  }
  const length = typeof marker === "string" ? marker.length : (marker.exec(html)?.[0].length ?? 0);
  return html.slice(0, match) + value + html.slice(match + length);
}
