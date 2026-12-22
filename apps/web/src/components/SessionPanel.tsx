// The open session, where the page it is on has no application of its own to
// show it on: its name, how it goes, and the buttons that restart it and stop
// it. A worker's own look at its work is the server's to close.

import { caption, phaseOf, sessionName } from "../state/apps";
import type { SessionControl } from "../views/useSession";
import { CappedChip } from "./CappedChip";
import { RestartButton, StopButton } from "./SessionButtons";

export function SessionPanel({ control }: { control: SessionControl }) {
  const { session, busy } = control;
  if (!session?.open || session.look) return null;
  const phase = phaseOf(session, busy);
  return (
    <section className={`session-panel is-${phase}`} aria-label="Session">
      <div className="session-text">
        <div className="session-name">{sessionName(session)}</div>
        <div className="session-caption" role="status">{caption(phase, session)}</div>
        <CappedChip control={control} />
      </div>
      <RestartButton control={control} mine />
      <StopButton control={control} mine />
    </section>
  );
}
