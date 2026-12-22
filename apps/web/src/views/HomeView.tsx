// The home page: the folder's latest prompt, then a card that starts a new
// application and one for each application in the open folder, and the
// folder's archive, under what went wrong in the session. A folder with no
// application and no run to show has, in place of the cards, what New opens:
// the prompt for a new one over what it can start from, in no box. A session that is
// on none of the cards is shown over them, to be stopped. At an address that
// names an application the folder does not have, it says so in place of all
// that. While a step of the setup is still to do, a small card over the rest
// says so. A folder that is no place for apps, such as the home folder, says
// why in one line, with a way to pick another, and has no prompt for a new
// application. Elsewhere the prompt is no part of the page: it is asked for with
// New or from an application's menu.

import { NewApp, type Ask } from "../components/AskDialog";
import { AppCards } from "../components/AppCards";
import { ArchivedApps } from "../components/ArchivedApps";
import { FinishSetup } from "../components/FinishSetup";
import { FolderNeeded } from "../components/FolderNeeded";
import { RunSection } from "../components/RunSection";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import { shownRun } from "../state/agent";
import { useFeed } from "../state/context";
import type { Draft } from "../state/drafts";
import type { Folder } from "../state/folders";
import { HOME, appPath } from "../state/routes";
import { appsFolder, type Step } from "../state/setup";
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
  newDraft,
  onNewDraft,
  missing,
  left,
  onSetup,
  onSetupHide,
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
  // What was typed about a new application and not sent, and how to keep it.
  newDraft: Draft | undefined;
  onNewDraft: (draft: Draft | null) => void;
  // Whether the address names an application the folder does not have.
  missing: boolean;
  // The steps of the setup still to do, how to open it on the first, and how
  // to stop being told of them.
  left: Step[];
  onSetup: () => void;
  onSetupHide: () => void;
}) {
  const { server } = useFeed();
  const { apps, archived, known, reread } = listed;
  // Whether apps have nowhere to be kept: no folder is open, or the open one
  // is no place for them, for the reason the server gives.
  const homeless = server !== null && !appsFolder(folder, server.unfit);
  const run = shownRun(prompt.agent.runs);
  // The application the run is about has a page once it is there, which a
  // new one's is as its prompt starts.
  const about = run?.app && (apps.find((app) => app.file === run.app) ?? null);
  return (
    <div className="stage">
      <SessionNotices session={control.session} failed={control.failed} />
      {left.length > 0 && <FinishSetup onFinish={onSetup} onHide={onSetupHide} />}
      {(missing || on === null) && <SessionPanel control={control} />}
      {missing ? (
        <p className="notice notice-warn">
          There is no app at this address. It may have been renamed, archived or removed.{" "}
          <a href={HOME}>See all apps</a>
        </p>
      ) : homeless && !folder ? (
        <FolderNeeded why={server.unfit} />
      ) : (
        folder && (
          <>
            {homeless && <FolderNeeded why={server.unfit} />}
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
            {known && apps.length === 0 && !run && !homeless ? (
              <section className="home-new" aria-label="New app">
                <NewApp prompt={prompt} draft={newDraft} onDraft={onNewDraft} onSent={() => onNewDraft(null)} />
              </section>
            ) : (
              known && (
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
              )
            )}
            <ArchivedApps folder={folder.path} archived={archived} onChanged={reread} />
          </>
        )
      )}
    </div>
  );
}
