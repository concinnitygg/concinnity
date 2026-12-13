// The page's first screen: one button that plays the chosen project and stops
// it, over what the session says, beside the system panel. The scene draws in
// its own window.

import { useState } from "react";
import { callTool } from "../api/client";
import { HostPanel } from "../components/HostPanel";
import { PlayButton } from "../components/PlayButton";
import { useFeed } from "../state/context";
import type { SessionStatus } from "../state/feed";
import { baseName, why } from "../utils";
import { caption, phaseOf, type Busy } from "./play";

export function HomeView() {
  const { state, server, know } = useFeed();
  const session = state.session;
  const [picked, setPicked] = useState("");
  const [busy, setBusy] = useState<Busy>(null);
  const [failed, setFailed] = useState<string | null>(null);

  const open = session?.open === true;
  const folders = state.projects ?? (server ? [server.folder] : []);
  // An open session's project is the one on show, whoever opened it.
  const project = (open && session.project) || picked || server?.folder || "";
  const phase = phaseOf(session, busy);
  const errors = session?.errors ?? [];

  const play = async () => {
    setBusy("open");
    setFailed(null);
    try {
      const reply = await callTool("session-open", { project, play: true });
      if (!reply.ok) setFailed(reply.error ?? "The session did not open");
      await know(
        async () => ({ session: (await callTool("session-status")) as unknown as SessionStatus }),
        true,
      );
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(null);
    }
  };

  // Close the session and keep its report, which a later status no longer
  // carries.
  const stop = async () => {
    setBusy("close");
    setFailed(null);
    try {
      await know(async () => {
        const reply = await callTool("session-close");
        if (!reply.ok) throw new Error(reply.error ?? "The session did not close");
        return { session: { ...reply, open: false } as unknown as SessionStatus };
      });
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <main className="home">
      <div className="stage">
        <PlayButton phase={phase} disabled={!project} onPress={() => void (open ? stop() : play())} />
        <div className="stage-title">
          <h1>{project ? baseName(project) : "Concinnity"}</h1>
          <p className={`stage-caption is-${phase}`}>{caption(phase, session)}</p>
        </div>
        {folders.length > 1 ? (
          <select
            className="stage-project"
            aria-label="Project"
            value={project}
            onChange={(e) => setPicked(e.target.value)}
            disabled={open || busy !== null}
          >
            {folders.map((folder) => (
              <option key={folder} value={folder}>
                {folder}
              </option>
            ))}
          </select>
        ) : (
          project && <code className="stage-path">{project}</code>
        )}
        {failed && <p className="notice notice-error">{failed}</p>}
        {errors.length > 0 && (
          <ul className="notice notice-error">
            {errors.map((e) => (
              <li key={e.key}>
                {e.message}
                {e.count > 1 && <span className="muted"> x{e.count}</span>}
              </li>
            ))}
          </ul>
        )}
      </div>
      <HostPanel />
    </main>
  );
}
