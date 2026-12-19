// What is running, over the system panel, with the buttons that restart it and
// stop it. A worker's own look at its work is the server's to close.

import { caption, phaseOf, sessionName } from "../state/apps";
import { cappedNote } from "../state/settings";
import type { SessionControl } from "../views/useSession";

export function SessionPanel({ control }: { control: SessionControl }) {
  const { session, busy } = control;
  if (!session?.open || session.look) return null;
  const phase = phaseOf(session, busy);
  const running = phase === "running";
  const capped = running ? cappedNote(session.capped) : null;
  return (
    <section className={`session-panel is-${phase}`} aria-label="Session">
      <div className="session-text">
        <div className="session-name">{sessionName(session)}</div>
        <div className="session-caption" role="status">{caption(phase, session)}</div>
        {capped && (
          <a className="chip session-capped" href="/settings" title={capped}>
            Capped by your settings
          </a>
        )}
      </div>
      <button type="button" disabled={!running} onClick={() => void control.restart()}>
        Restart
      </button>
      <button
        type="button"
        className="session-stop"
        disabled={busy !== null || phase === "stopping"}
        onClick={() => void control.stop()}
      >
        Stop
      </button>
    </section>
  );
}
