// A reference page rendered from its markdown, with its links turned into Docs
// routes and its headings given ids for in-page links.

import ReactMarkdown from "react-markdown";
import rehypeSlug from "rehype-slug";
import remarkGfm from "remark-gfm";
import { resolveDocLink } from "../docs/links";
import { CopyPageButton } from "./CopyPageButton";

export function DocArticle({ markdown }: { markdown: string }) {
  return (
    <article className="doc-article">
      <div className="doc-article-toolbar">
        <CopyPageButton markdown={markdown} />
      </div>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeSlug]}
        components={{
          a: ({ href, children }) => {
            const { to, external } = resolveDocLink(href);
            if (external) {
              return (
                <a href={href} target="_blank" rel="noreferrer">
                  {children}
                </a>
              );
            }
            return <a href={to}>{children}</a>;
          },
        }}
      >
        {markdown}
      </ReactMarkdown>
    </article>
  );
}
