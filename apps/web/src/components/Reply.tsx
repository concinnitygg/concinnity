// What the agents say to the person, as they wrote it. A long one is cut to a few
// lines until asked for.

import { useRef, useState } from "react";
import { useCut } from "../views/useCut";

export function Reply({ text }: { text: string }) {
  const words = useRef<HTMLParagraphElement>(null);
  const [all, setAll] = useState(false);
  const cut = useCut(words, all);
  return (
    <div className="reply">
      <p ref={words} className={all ? undefined : "is-cut"}>
        {text}
      </p>
      {cut && (
        <button type="button" className="strip-link" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "Show less" : "Show all"}
        </button>
      )}
    </div>
  );
}
