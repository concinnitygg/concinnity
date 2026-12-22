// The home page: the folder's latest prompt, then a card that starts a new
// application and one for each application in the open folder, and the
// folder's archive, under what went wrong in the session. A session that is
// on none of the cards is shown over them, to be stopped. At an address that
// names an application the folder does not have, it says so in place of all
// that. The prompt itself is no part of the page: it is asked for with New or
// from an application's menu.

import type { Ask } from "../components/AskDialog";
import { AppCards } from "../components/AppCards";
import { ArchivedApps } from "../components/ArchivedApps";
import { RunSection } from "../components/RunSection";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import { shownRun } from "../state/agent";
import type { Folder } from "../state/folders";
import { HOME, appPath } from "../state/routes";
import { baseName } from "../utils";
import type { Apps } from "./useApps";
import type { Captures } from "./useCaptures";
import type { Prompt } from "./usePrompt";
import type { SessionControl } from "./useSession";

export function HomeView({
  folder,
  listed,
  pictures,
  on,
  control,
  prompt,
  onAsk,
  missing,
}: {
  folder: Folder | null;
  listed: Apps;
  pictures: Captures;
  // The file of the application the session is on, or null.
  on: string | null;
  control: SessionControl;
  prompt: Prompt;
  // Ask for a new application, or for the prompt that changes one.
  onAsk: (ask: Ask) => void;
  // Whether the address names an application the folder does not have.
  missing: boolean;
}) {
  const { apps, archived, known, reread } = listed;
  const run = shownRun(prompt.agent.runs);
  // The application the run is about has a page once it is there, which a
  // new one's is as its prompt starts.
  const about = run?.app && (apps.find((app) => app.file === run.app) ?? null);
  return (
    <div className="stage">
      <SessionNotices session={control.session} failed={control.failed} />
      {(missing || on === null) && <SessionPanel control={control} />}
      {missing ? (
        <p className="notice notice-warn">
          There is no app at this address. It may have been renamed, archived or removed.{" "}
          <a href={HOME}>See all apps</a>
        </p>
      ) : (
        folder && (
          <>
            {run && (
              <RunSection
                prompt={prompt}
                run={run}
                about={
                  about ? (
                    <a href={appPath(folder.id, about.file)}>{about.name}</a>
                  ) : (
                    // One started for the prompt and gone with it had no name of its own.
                    run.app && !run.new_app && baseName(run.app)
                  )
                }
              />
            )}
            {/* Not before the folder's applications are known, so New does not stand alone a moment. */}
            {known && (
              <AppCards
                folder={folder}
                apps={apps}
                pictures={pictures}
                on={on}
                control={control}
                onNew={() => onAsk("new")}
                onPrompt={(app) => onAsk({ app })}
                onChanged={reread}
              />
            )}
            <ArchivedApps folder={folder.path} archived={archived} onChanged={reread} />
          </>
        )
      )}
    </div>
  );
}
