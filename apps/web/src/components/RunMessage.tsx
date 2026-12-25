// A run's prompt, as the heading of all that came of it, with how long it has
// taken and the button that stops it while it goes on, or what came of it once
// it ended. A long one is cut to two lines until asked for.

import { useEffect, useRef, useState, type ReactNode, type Ref } from "react";

export function RunMessage({
  ref,
  text,
  time,
  busy,
  onStop,
  children,
}: {
  // The box itself, for what measures it.
  ref?: Ref<HTMLDivElement>;
  text: string;
  time?: ReactNode;
  busy: boolean;
  onStop?: () => void;
  // What came of it.
  children?: ReactNode;
}) {
  const words = useRef<HTMLHeadingElement>(null);
  const [all, setAll] = useState(false);
  // Whether two lines cut it, at the width it has.
  const [cut, setCut] = useState(false);
  useEffect(() => {
    const el = words.current;
    if (!el || all) return;
    const seen = new ResizeObserver(() => setCut(el.scrollHeight > el.clientHeight + 1));
    seen.observe(el);
    return () => seen.disconnect();
  }, [all]);
  return (
    <div ref={ref} className={`run-message${all ? " is-all" : ""}${onStop ? " is-held" : ""}`} data-k="msg">
      <h2 ref={words} data-words="">
        {text}
      </h2>
      {cut && (
        <button type="button" className="strip-link" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? "Less" : "All"}
        </button>
      )}
      {time}
      {onStop && (
        <button type="button" className="strip-button" disabled={busy} onClick={onStop}>
          Stop
        </button>
      )}
      {children}
    </div>
  );
}
