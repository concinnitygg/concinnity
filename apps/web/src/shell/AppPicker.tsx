// The header's application switcher, for while the sidebar and its list of them
// are hidden: the name of the one whose page is open, opening a menu of the
// folder's applications, each with its picture and what it is busy with, then a
// way to a new one and to the page of them all.

import { useCallback, useRef, useState } from "react";
import { Picture } from "../apps/Picture";
import { pictureKey, type Captures } from "../apps/useCaptures";
import { useRouter } from "../router";
import { Caret } from "../shared/Caret";
import { useDismiss } from "../shared/useDismiss";
import { workOf, type App } from "../state/apps";
import { useFeed } from "../state/context";
import type { Folder } from "../state/folders";
import { appPath, homePath } from "../state/routes";

const WORK = { running: "Running", changing: "Changing", asking: "Needs your answer" };

export function AppPicker({
  folder,
  apps,
  pictures,
  open,
  name,
  onNew,
}: {
  folder: Folder;
  apps: App[];
  // The picture of each that has one, as `pictureKey` spells them.
  pictures: Captures;
  // The application whose page is open, or null.
  open: App | null;
  // What the page's is called, or null when the page is no application's.
  name: string | null;
  // Start a new application.
  onNew: () => void;
}) {
  const { state } = useFeed();
  const { navigate } = useRouter();
  const [shown, setShown] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setShown(false), []);
  useDismiss(box, shown, close);
  const work = workOf(state.session, state.runs, folder.path, apps);
  const leave = (go: () => void) => () => {
    close();
    go();
  };

  return (
    <div className="folder-menu app-picker" ref={box}>
      <button
        type="button"
        className={`folder-menu-button${shown ? " is-open" : ""}${name === null ? " is-unset" : ""}`}
        aria-haspopup="menu"
        aria-expanded={shown}
        title={open?.file}
        onClick={() => setShown(!shown)}
      >
        <span className="folder-menu-name">{name ?? "Choose an app"}</span>
        <Caret />
      </button>
      {shown && (
        <div className="folder-menu-list app-picker-list" role="menu" aria-label="Apps">
          <div className="app-picker-apps">
            {apps.map((app) => {
              const on = app.file === open?.file;
              const doing = work.get(app.file);
              return (
                <button
                  key={app.file}
                  type="button"
                  role="menuitemradio"
                  aria-checked={on}
                  className={`folder-menu-item app-picker-item${on ? " is-open" : ""}`}
                  title={app.file}
                  onClick={leave(() => navigate(appPath(folder.id, app.file)))}
                >
                  <span className="folder-menu-check" aria-hidden="true">
                    {on ? "\u2713" : ""}
                  </span>
                  <span className="app-picker-thumb">
                    <Picture shot={pictures[pictureKey(folder.path, app.file)]} />
                  </span>
                  <span className="app-picker-name">{app.name}</span>
                  {doing && <span className={`app-picker-work is-${doing}`}>{WORK[doing]}</span>}
                </button>
              );
            })}
          </div>
          {apps.length > 0 && <div className="folder-menu-sep" role="separator" />}
          <button type="button" role="menuitem" className="folder-menu-item" onClick={leave(onNew)}>
            <span className="folder-menu-check" aria-hidden="true" />
            New app...
          </button>
          <button type="button" role="menuitem" className="folder-menu-item" onClick={leave(() => navigate(homePath(folder.id)))}>
            <span className="folder-menu-check" aria-hidden="true" />
            See all apps
          </button>
        </div>
      )}
    </div>
  );
}
