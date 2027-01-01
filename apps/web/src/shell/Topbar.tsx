// The page's header: a breadcrumb of the open folder, a switcher to the others,
// then the application whose page is open, one too while the sidebar and its list
// of them are hidden, and at its right the machine.

import type { Captures } from "../apps/useCaptures";
import type { HostRead } from "../host/useHost";
import type { App } from "../state/apps";
import type { Folder } from "../state/folders";
import type { RunView } from "../state/runs";
import { AppPicker } from "./AppPicker";
import { AppStatus } from "./AppStatus";
import { FolderMenu } from "./FolderMenu";
import { HostMenu } from "./HostMenu";

export function Topbar({
  docked,
  folder,
  crumb,
  run,
  seen,
  busy,
  onStop,
  onPoint,
  apps,
  pictures,
  app,
  title,
  onNew,
  machine,
}: {
  // Whether the sidebar is beside the page.
  docked: boolean;
  folder: Folder | null;
  // Whether anything follows the folder.
  crumb: boolean;
  // The prompt about the application that its page shows, or null.
  run: RunView | null;
  // The failed runs the person was already led to.
  seen: string[];
  // Whether a call is in flight.
  busy: boolean;
  // Stop that prompt, told whether a key pressed it.
  onStop: (byKeyboard: boolean) => void;
  // Lead to its question, or to how it ended.
  onPoint: () => void;
  apps: App[];
  // The picture of each that has one, as `pictureKey` spells them.
  pictures: Captures;
  // The application whose page is open, or null.
  app: App | null;
  // What the page's is called, or null when the page is no application's.
  title: string | null;
  // Start a new application.
  onNew: () => void;
  machine: HostRead;
}) {
  return (
    <header className={`topbar${docked ? "" : " is-alone"}`}>
      <nav className="crumbs" aria-label="Breadcrumb">
        <FolderMenu />
        {folder && crumb && (
          <>
            <span className="crumbs-sep" aria-hidden="true">
              /
            </span>
            {run && (
              <AppStatus
                run={run}
                seen={seen}
                busy={busy}
                onStop={onStop}
                onPoint={onPoint}
              />
            )}
            {docked ? (
              title !== null && (
                <span className="crumbs-name" title={app?.file}>
                  {title}
                </span>
              )
            ) : (
              <AppPicker
                folder={folder}
                apps={apps}
                pictures={pictures}
                open={app}
                name={title}
                onNew={onNew}
              />
            )}
          </>
        )}
      </nav>
      <HostMenu machine={machine} />
    </header>
  );
}
