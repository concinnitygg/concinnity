// The page's first screen: a card for each application in the project, under
// what went wrong in the session and beside the session and the system, over
// the prompt at the foot of the page, which asks an agent to build in that
// project. In a new project, with no application yet, the prompt is in the
// middle.

import { useState } from "react";
import { AgentPanel } from "../components/AgentPanel";
import { AppCards } from "../components/AppCards";
import { ArchivedApps } from "../components/ArchivedApps";
import { HostPanel } from "../components/HostPanel";
import { SessionPanel } from "../components/SessionPanel";
import { useFeed } from "../state/context";
import { crashOutput, type SessionStatus } from "../state/feed";
import { useApps } from "./useApps";
import { useSession } from "./useSession";

export function HomeView() {
  const { state, server } = useFeed();
  const folders = state.projects ?? (server ? [server.folder] : []);
  const [chosen, setChosen] = useState<string | null>(null);
  const folder = chosen && folders.includes(chosen) ? chosen : (server?.folder ?? folders[0] ?? null);
  const { apps, archived, layout, reread } = useApps(folder);
  const control = useSession();

  return (
    <main className={`home is-${layout}`}>
      <div className="stage">
        <SessionNotices session={state.session} failed={control.failed} />
        {folder && <AppCards folder={folder} apps={apps} control={control} onChanged={reread} />}
        {folder && <ArchivedApps folder={folder} archived={archived} onChanged={reread} />}
      </div>
      <div className="dock">
        <AgentPanel folders={folders} folder={folder} onFolder={setChosen} onUploaded={reread} />
      </div>
      <div className="side">
        <SessionPanel control={control} />
        <HostPanel />
      </div>
    </main>
  );
}

// Why the last session call failed, the errors the session reports, and what
// it wrote if it crashed.
function SessionNotices({ session, failed }: { session: SessionStatus | null; failed: string | null }) {
  const errors = session?.errors ?? [];
  const output = crashOutput(session);
  return (
    <>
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
      {output && (
        <details className="notice notice-error crash-output">
          <summary>What the session wrote before it crashed</summary>
          <pre>{output}</pre>
        </details>
      )}
    </>
  );
}
