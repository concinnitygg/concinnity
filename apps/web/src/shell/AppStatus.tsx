// How the prompt about the open application goes, left of its name in the
// header: a ring that spins while agents work, which opens what they do and the
// button that stops them, "?" while one asks something, and "!" for an issue or
// once the prompt failed. Those two lead to what they are about.

import { useCallback, useRef, useState } from "react";
import { SignalMark } from "../shared/SignalMark";
import { useDismiss } from "../shared/useDismiss";
import type { RunView } from "../state/agent";
import { crewOf, headline } from "../state/crew";
import { signalOf, signalText } from "../state/signal";

export function AppStatus({
  run,
  seen,
  busy,
  onStop,
  onPoint,
}: {
  // The prompt about the application that its page shows.
  run: RunView;
  // The failed runs the person was already led to.
  seen: string[];
  // Whether a call is in flight.
  busy: boolean;
  // Told whether a key pressed it.
  onStop: (byKeyboard: boolean) => void;
  // Lead to the question, or to how the prompt ended.
  onPoint: () => void;
}) {
  const signal = signalOf(run, seen);
  if (!signal) return null;
  if (signal === "working") return <Working run={run} busy={busy} onStop={onStop} />;
  const says = signalText(run, signal);
  return (
    <button type="button" className="app-status" aria-label={says} title={says} onClick={onPoint}>
      <SignalMark signal={signal} />
    </button>
  );
}

function Working({ run, busy, onStop }: { run: RunView; busy: boolean; onStop: (byKeyboard: boolean) => void }) {
  const [shown, setShown] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setShown(false), []);
  useDismiss(box, shown, close);
  const { says, rest } = headline(run, crewOf(run));
  return (
    <div className="folder-menu app-status-box" ref={box}>
      <button
        type="button"
        className={`app-status${shown ? " is-open" : ""}`}
        aria-expanded={shown}
        aria-label={signalText(run, "working")}
        title={says}
        onClick={() => setShown(!shown)}
      >
        <SignalMark signal="working" />
      </button>
      {shown && (
        <div className="folder-menu-list app-status-menu" role="group" aria-label="Status">
          <strong>{says}</strong>
          {rest && <span>{rest}</span>}
          <button
            type="button"
            aria-label="Stop the agents"
            disabled={busy}
            onClick={(e) => {
              close();
              onStop(e.detail === 0);
            }}
          >
            Stop
          </button>
        </div>
      )}
    </div>
  );
}
