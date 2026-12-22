// The sidebar: the way home, New app, the open folder's applications, each with
// its picture and a dot while it runs or a prompt changes it, then Settings and
// Help. A dot on Settings says the server or the agent needs attention, and it
// opens the tab that deals with it.

import { useRouter } from "../router";
import { workOf, type App } from "../state/apps";
import { attention } from "../state/attention";
import { useFeed } from "../state/context";
import type { Folder } from "../state/folders";
import { HELP, HOME, PROMPT_ID, SETTINGS, appPath, within } from "../state/routes";
import { useAgentStatus } from "../views/useAgentStatus";
import { pictureKey, type Captures } from "../views/useCaptures";
import { TabIcon } from "./TabIcon";

export const SIDEBAR_ID = "sidebar";

const WORK = { running: "running", changing: "being changed" };

export function Sidebar({
  folder,
  apps,
  known,
  pictures,
  on,
  shown,
  onClose,
}: {
  folder: Folder | null;
  apps: App[];
  // Whether the folder's applications are known, so none is not said too soon.
  known: boolean;
  // The picture of each that has one, as `pictureKey` spells them.
  pictures: Captures;
  // The file of the application whose page is open, or null.
  on: string | null;
  // Whether it is out over the page, on a screen too narrow to keep it beside.
  shown: boolean;
  // Put it away, with the cursor on the element with id `focus` if given.
  onClose: (focus?: string) => void;
}) {
  const { state, link } = useFeed();
  const { path } = useRouter();
  const settings = within(path, SETTINGS);
  // Read again once the settings close, as the person may have set the agent up.
  const [status] = useAgentStatus(link === "live" && !settings);
  const picked = typeof state.settings?.agent === "string" ? state.settings.agent : null;
  const trouble = attention(link, status, picked);
  const work = workOf(state.session, state.runs, folder?.path ?? null, apps);

  return (
    <>
      {shown && <button type="button" className="sidebar-backdrop" aria-label="Close the menu" onClick={() => onClose()} />}
      <aside
        id={SIDEBAR_ID}
        className={`sidebar${shown ? " is-shown" : ""}`}
        aria-label="Apps and settings"
        // Going anywhere puts it away, with the cursor where the link says.
        onClick={(e) => {
          const link = (e.target as HTMLElement).closest("a");
          if (link) onClose(link.dataset.focus);
        }}
      >
        <a className="brand" href={HOME} aria-label="Concinnity, home">
          <img src="/favicon.svg" alt="" width={22} height={22} />
          <span className="sidebar-label">Concinnity</span>
        </a>
        <a
          className="sidebar-item sidebar-new"
          href={HOME}
          aria-label="New app"
          title="New app"
          data-focus={PROMPT_ID}
          onClick={() => document.getElementById(PROMPT_ID)?.focus()}
        >
          <TabIcon tab="new" />
          <span className="sidebar-label">New app</span>
        </a>
        <nav className="sidebar-apps" aria-label="Apps">
          <h2 className="sidebar-heading">Apps</h2>
          {folder && apps.length > 0 ? (
            <ul>
              {apps.map((app) => {
                const doing = work.get(app.file);
                const label = doing ? `${app.name}, ${WORK[doing]}` : app.name;
                const png = pictures[pictureKey(folder.path, app.file)];
                return (
                  <li key={app.file}>
                    <a
                      className="sidebar-item"
                      href={appPath(folder.id, app.file)}
                      aria-current={app.file === on ? "page" : undefined}
                      aria-label={label}
                      title={label}
                    >
                      <span className="sidebar-thumb">
                        {png && <img src={`data:image/png;base64,${png}`} alt="" />}
                        {doing && <span className={`sidebar-dot is-${doing}`} />}
                      </span>
                      <span className="sidebar-label">{app.name}</span>
                    </a>
                  </li>
                );
              })}
            </ul>
          ) : (
            known && <p className="sidebar-empty muted">No apps yet</p>
          )}
        </nav>
        <div className="sidebar-foot">
          <a
            className="sidebar-item"
            href={trouble?.tab ? `${SETTINGS}/${trouble.tab}` : SETTINGS}
            aria-current={settings ? "page" : undefined}
            aria-label={trouble ? `Settings: ${trouble.why}` : "Settings"}
            title={trouble?.why ?? "Settings"}
          >
            <span className="sidebar-icon">
              <TabIcon tab="general" />
              {trouble && <span className={`sidebar-dot is-${trouble.level}`} />}
            </span>
            <span className="sidebar-label">Settings</span>
          </a>
          <a className="sidebar-item" href={HELP} target="_blank" rel="noreferrer" aria-label="Help" title="Help: the tutorials">
            <span className="sidebar-icon">
              <TabIcon tab="help" />
            </span>
            <span className="sidebar-label">Help</span>
          </a>
        </div>
      </aside>
    </>
  );
}
