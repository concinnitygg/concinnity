// The home page: the folder's latest prompt, then a card that starts a new
// application and one for each application in the open folder, and the
// folder's archive, under what went wrong in the session. A session that is on
// none of the cards is shown over them, to be stopped. At an address that names
// an application the folder does not have, it says so in place of all that.
// While a step of the setup is still to do, a small card over the rest says so.
// A folder that is no place for apps, such as the home folder, says why in one
// line, with a way to pick another. The prompt is on the pages the cards lead
// to.

import { AppCards } from "../components/AppCards";
import { ArchivedApps } from "../components/ArchivedApps";
import { FinishSetup } from "../components/FinishSetup";
import { FolderNeeded } from "../components/FolderNeeded";
import { RunSection } from "../components/RunSection";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import type { RunView } from "../state/agent";
import { useFeed } from "../state/context";
import type { Folder } from "../state/folders";
import type { App } from "../state/apps";
import { HOME, appPath } from "../state/routes";
import type { Step } from "../state/setup";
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
  run,
  onNew,
  onPrompt,
  homeless,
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
  // The folder's latest prompt, or null when there is none to show.
  run: RunView | null;
  // Ask for a new application, or for the prompt that changes one.
  onNew: () => void;
  onPrompt: (app: App) => void;
  // Whether apps have nowhere to be kept.
  homeless: boolean;
  // Whether the address names an application the folder does not have.
  missing: boolean;
  // The steps of the setup still to do, how to open it on the first, and how
  // to stop being told of them.
  left: Step[];
  onSetup: () => void;
  onSetupHide: () => void;
}) {
  const unfit = useFeed().server?.unfit ?? null;
  const { apps, archived, known, stuck, reread } = listed;
  // The application the run is about has a page once it is there, which a
  // new one's is as its prompt starts.
  const about = run?.app && (apps.find((app) => app.file === run.app) ?? null);
  return (
    <div className="stage">
      <SessionNotices session={control.session} failed={control.failed} />
      {stuck && <p className="notice notice-warn">{stuck}</p>}
      {left.length > 0 && <FinishSetup onFinish={onSetup} onHide={onSetupHide} />}
      {(missing || on === null) && <SessionPanel control={control} />}
      {missing ? (
        <p className="notice notice-warn">
          There is no app at this address. It may have been renamed, archived or removed.{" "}
          <a href={HOME}>See all apps</a>
        </p>
      ) : homeless && !folder ? (
        <FolderNeeded why={unfit} />
      ) : (
        folder && (
          <>
            {homeless && <FolderNeeded why={unfit} />}
            {run && (
              <RunSection
                key={run.id}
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
                onNew={onNew}
                onPrompt={onPrompt}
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
