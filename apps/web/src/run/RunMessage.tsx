// A run's prompt, as the heading of all that came of it, with how long it has
// taken so far, the button that stops it where the page has no other, and what
// came of it once it ended. A long one is cut to two lines until asked for.

import { useRef, useState, type ReactNode, type Ref } from "react";
import { CloseButton } from "../shared/CloseButton";
import { useCut } from "./useCut";

export function RunMessage({
  ref,
  text,
  time,
  held,
  busy,
  onStop,
  onDismiss,
  children,
}: {
  // The box itself, for what measures it.
  ref?: Ref<HTMLDivElement>;
  text: string;
  time?: ReactNode;
  // Whether it stays in view as the page scrolls, as its agents work.
  held: boolean;
  busy: boolean;
  onStop?: () => void;
  // Put it away, where nothing under it does.
  onDismiss?: () => void;
  // What came of it.
  children?: ReactNode;
}) {
  const words = useRef<HTMLHeadingElement>(null);
  const [all, setAll] = useState(false);
  const cut = useCut(words, all);
  return (
    <div ref={ref} className={`run-message${all ? " is-all" : ""}${held ? " is-held" : " is-over"}`} data-k="msg">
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
      {onDismiss && <CloseButton className="strip-close" small onClick={onDismiss} />}
      {children}
    </div>
  );
}
