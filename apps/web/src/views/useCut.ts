// Whether an element's words are cut to the lines its style gives it, at the
// width it has. While `all` of them show, it stays as it was.

import { useEffect, useState, type RefObject } from "react";

export function useCut(words: RefObject<HTMLElement | null>, all: boolean): boolean {
  const [cut, setCut] = useState(false);
  useEffect(() => {
    const el = words.current;
    if (!el || all) return;
    const seen = new ResizeObserver(() => setCut(el.scrollHeight > el.clientHeight + 1));
    seen.observe(el);
    return () => seen.disconnect();
  }, [words, all]);
  return cut;
}
