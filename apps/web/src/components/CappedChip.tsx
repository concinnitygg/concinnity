// A chip on a running session the settings hold back, which opens them.

import { phaseOf } from "../state/apps";
import { SETTINGS } from "../state/routes";
import { cappedNote } from "../state/settings";
import type { SessionControl } from "../views/useSession";

export function CappedChip({ control }: { control: SessionControl }) {
  const { session, busy } = control;
  const capped = session && phaseOf(session, busy) === "running" ? cappedNote(session.capped) : null;
  if (!capped) return null;
  return (
    <a className="chip session-capped" href={SETTINGS} title={capped}>
      Capped by your settings
    </a>
  );
}
