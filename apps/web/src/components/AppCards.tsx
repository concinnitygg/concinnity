// A card for each application in the project: its picture and its name, which
// open its page, how its session goes, the button that plays it, stops it, or
// downloads a tool it lacks, and a menu of what else can be done with it.

import { AppMenu } from "./AppMenu";
import { Picture } from "./Picture";
import { StartButton, StopButton } from "./SessionButtons";
import type { App } from "../state/apps";
import type { Folder } from "../state/folders";
import { appPath } from "../state/routes";
import { pictureKey, type Captures } from "../views/useCaptures";
import { appState, type SessionControl } from "../views/useSession";

export function AppCards({
  folder,
  apps,
  pictures,
  on,
  control,
  onChanged,
}: {
  folder: Folder;
  apps: App[];
  // The picture of each that has one, as `pictureKey` spells them.
  pictures: Captures;
  // The file of the application the session is on, or null.
  on: string | null;
  control: SessionControl;
  onChanged: () => void;
}) {
  if (apps.length === 0) return null;

  return (
    <section className="appcards" aria-label="Applications">
      {apps.map((app) => {
        const state = appState(control, folder.path, app, on);
        const href = appPath(folder.id, app.file);
        return (
          <article key={app.file} className={`appcard is-${state.phase}`} aria-label={app.name}>
            <a className="appcard-art" href={href} tabIndex={-1} aria-hidden="true">
              <Picture shot={pictures[pictureKey(folder.path, app.file)]} />
            </a>
            <AppMenu
              folder={folder.path}
              app={app}
              phase={state.phase}
              startBlocked={state.blocked}
              onMeasure={() => void control.start(folder.path, app, apps, "bench")}
              onChanged={onChanged}
            />
            <div className="appcard-text">
              <h2 title={app.name}>
                <a href={href}>{app.name}</a>
              </h2>
              <p className="appcard-caption" role="status">
                {state.says}
              </p>
            </div>
            <div className="appcard-actions">
              {state.open ? (
                <StopButton control={control} mine />
              ) : (
                <StartButton control={control} folder={folder.path} app={app} apps={apps} state={state} />
              )}
            </div>
          </article>
        );
      })}
    </section>
  );
}
