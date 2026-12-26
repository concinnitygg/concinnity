// How long a run has taken since its prompt was sent, while it goes on.

import { useNow } from "../host/useNow";
import { fmtUptime } from "../utils";

export function RunTime({ started }: { started: number }) {
  const now = useNow();
  return (
    <span className="run-time" role="timer" title="Time since you sent this">
      {now !== null && fmtUptime(now - started)}
    </span>
  );
}
