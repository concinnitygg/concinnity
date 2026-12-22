// The view beside the sidebar. At home: a card for each application in the
// project, under what went wrong in the session and beside the session and the
// system, over the prompt at the foot of the page, which asks an agent to build
// in that project. In a new project, with no application yet, the prompt is in
// the middle. At an application's address, the one card of that application.

import { AgentPanel } from "../components/AgentPanel";
import { AppCards } from "../components/AppCards";
import { ArchivedApps } from "../components/ArchivedApps";
import { HostPanel } from "../components/HostPanel";
import { SessionPanel } from "../components/SessionPanel";
import type { App } from "../state/apps";
import { useFeed } from "../state/context";
import { crashOutput, type SessionStatus } from "../state/feed";
import { HOME } from "../state/routes";
import type { Apps } from "./useApps";
import type { Captures } from "./useCaptures";
import { useSession } from "./useSession";

export function HomeView({
  folder,
  listed,
  pictures,
  onCaptured,
  only,
}: {
  // The path of the open project folder.
  folder: string | null;
  listed: Apps;
  pictures: Captures;
  onCaptured: (key: string, png: string) => void;
  // The application whose page this is, "missing" when the address names one
  // the folder does not have, or null at home.
  only: App | "missing" | null;
}) {
  const { state } = useFeed();
  const { apps, archived, layout, reread } = listed;
  const control = useSession();

  return (
    <main className={`home is-${layout}`}>
      <div className="stage">
        <SessionNotices session={state.session} failed={control.failed} />
        {only === "missing" ? (
          <p className="notice notice-warn">
            There is no app at this address. It may have been renamed, archived or removed.{" "}
            <a href={HOME}>See all apps</a>
          </p>
        ) : (
          folder && (
            <AppCards
              folder={folder}
              apps={apps}
              pictures={pictures}
              onCaptured={onCaptured}
              only={only?.file ?? null}
              control={control}
              onChanged={reread}
            />
          )
        )}
        {folder && !only && <ArchivedApps folder={folder} archived={archived} onChanged={reread} />}
      </div>
      <div className="dock">
        <AgentPanel folder={folder} onUploaded={reread} />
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
