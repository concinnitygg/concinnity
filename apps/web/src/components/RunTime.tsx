// How long a run has taken since its prompt was sent: counting while it goes on,
// and the whole once it has ended.

import { useNow } from "../host/useNow";
import { fmtUptime } from "../utils";

export function RunTime({ started, ended, live }: { started: number; ended: number | null; live: boolean }) {
  if (live) return <Counting started={started} />;
  if (ended === null) return null;
  return (
    <span className="run-time" title="How long this took">
      {fmtUptime(ended - started)}
    </span>
  );
}

function Counting({ started }: { started: number }) {
  const now = useNow();
  return (
    <span className="run-time" role="timer" title="Time since you sent this">
      {now !== null && fmtUptime(now - started)}
    </span>
  );
}
