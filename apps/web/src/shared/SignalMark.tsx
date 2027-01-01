// The mark that says how a prompt goes: a ring that spins while agents work, "?"
// while one asks something, and "!" for an issue or a prompt that failed.

import type { Signal } from "../state/signal";

export function SignalMark({ signal }: { signal: Signal }) {
  if (signal === "working") return <span className="mark is-working" aria-hidden="true" />;
  return (
    <span className={`signal-sign is-${signal}`} aria-hidden="true">
      {signal === "question" ? "?" : "!"}
    </span>
  );
}
