// The reference docs this build of the tool generates: every topic in a sidebar
// beside the page the route names.

import { useEffect, useRef } from "react";
import { useRpc } from "../api/useRpc";
import { DocArticle } from "../components/DocArticle";
import { DOCS, stripMarker, topicOf } from "../docs/links";

interface Group {
  heading: string;
  topics: { name: string; summary: string }[];
}

export function DocsView({ path }: { path: string }) {
  const topic = topicOf(path);
  const groups = useRpc<Group[]>("docs/topics");
  const page = useRpc<{ markdown: string }>("docs/page", { topic });
  const markdown = page.data ? stripMarker(page.data.markdown) : null;
  const content = useRef<HTMLElement>(null);

  // A new page opens at its top, or at the heading its link names once drawn.
  useEffect(() => {
    if (markdown === null) return;
    const hash = window.location.hash;
    const target = hash ? document.getElementById(decodeURIComponent(hash.slice(1))) : null;
    if (target) {
      target.scrollIntoView();
    } else if (content.current) {
      content.current.scrollTop = 0;
    }
  }, [markdown]);

  return (
    <div className="split">
      <nav className="sidebar" aria-label="Reference topics">
        {groups.data?.map((group) => (
          <section key={group.heading}>
            <h3>{group.heading}</h3>
            <ul>
              {group.topics.map((t) => (
                <li key={t.name}>
                  <a
                    className={t.name === topic ? "is-active" : undefined}
                    href={`${DOCS}/${encodeURIComponent(t.name)}`}
                    title={t.summary}
                  >
                    {t.name}
                  </a>
                </li>
              ))}
            </ul>
          </section>
        ))}
        {groups.error && <p className="muted">{groups.error}</p>}
      </nav>
      <main className="content" ref={content}>
        {page.loading && <p className="muted">Loading...</p>}
        {page.error && <p className="error">{page.error}</p>}
        {markdown !== null && <DocArticle markdown={markdown} />}
      </main>
    </div>
  );
}
