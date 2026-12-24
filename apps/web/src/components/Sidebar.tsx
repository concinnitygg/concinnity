// The sidebar: the way home, the assets of the open application, then a cog for
// Settings. A dot on the cog says the server or the agent needs attention, and
// it opens the tab that deals with it. The button that hides the sidebar stays
// where it is while the sidebar comes and goes, and has the dot while the cog is
// out of sight.

import logo from "../../../../assets/logo-small.svg";
import { useRouter } from "../router";
import { namedAgent, type AgentStatus } from "../state/agent";
import type { App } from "../state/apps";
import { attention } from "../state/attention";
import { useFeed } from "../state/context";
import { HOME, SETTINGS, within } from "../state/routes";
import { useAssets } from "../views/useAssets";
import type { SidebarView } from "../views/useSidebar";
import { AssetList } from "./AssetList";
import { TabIcon } from "./TabIcon";

export const SIDEBAR_ID = "sidebar";
export const SIDEBAR_BUTTON_ID = "sidebar-button";

export function Sidebar({
  view,
  status,
  folder,
  app,
  inApp,
}: {
  view: SidebarView;
  // The agent programs, or null until they are read.
  status: AgentStatus | null;
  // The open folder's path.
  folder: string | null;
  // The application whose page is open, or null.
  app: App | null;
  // Whether an application's page is open, if one not read yet.
  inApp: boolean;
}) {
  const { state, link } = useFeed();
  const { path } = useRouter();
  const assets = useAssets(folder, app);
  const settings = within(path, SETTINGS);
  const trouble = attention(link, status, namedAgent(state.settings));
  const { docked, over, drawer } = view;
  const seen = docked || over;
  const label = docked || drawer ? "Hide sidebar" : "Show sidebar";

  return (
    <div className={`side${docked ? " is-docked" : ""}`} onPointerEnter={view.onEnter} onPointerLeave={view.onLeave}>
      {drawer && (
        <button type="button" className="sidebar-backdrop" aria-label="Close the sidebar" onClick={view.leave} />
      )}
      <button
        type="button"
        className="sidebar-button"
        id={SIDEBAR_BUTTON_ID}
        aria-label={trouble && !seen ? `${label}. ${trouble.why}` : label}
        aria-expanded={seen}
        aria-controls={SIDEBAR_ID}
        title={label}
        onClick={view.toggle}
      >
        <TabIcon tab="sidebar" />
        {trouble && !seen && <span className={`sidebar-dot is-${trouble.level}`} />}
      </button>
      <aside
        id={SIDEBAR_ID}
        className={`sidebar${docked ? " is-docked" : ""}${over ? " is-over" : ""}`}
        aria-label="Assets and settings"
        // Going anywhere puts it away.
        onClick={(e) => {
          if ((e.target as HTMLElement).closest("a")) view.leave();
        }}
      >
        <a className="brand" href={HOME} aria-label="Concinnity, home">
          <img src={logo} alt="" width={22} height={22} />
          <span>Concinnity</span>
        </a>
        {app ? (
          // One application's search and open groups are not another's.
          <AssetList key={app.file} assets={assets} onTyping={view.onTyping} />
        ) : (
          <p className="assets assets-note">{!inApp && "Open an app to see its assets"}</p>
        )}
        <div className="sidebar-foot">
          <a
            className="sidebar-item"
            href={trouble ? `${SETTINGS}/${trouble.tab}` : SETTINGS}
            aria-current={settings ? "page" : undefined}
            aria-label={trouble ? `Settings: ${trouble.why}` : "Settings"}
            title={trouble?.why ?? "Settings"}
          >
            <span className="sidebar-icon">
              <TabIcon tab="settings" />
              {trouble && <span className={`sidebar-dot is-${trouble.level}`} />}
            </span>
          </a>
        </div>
      </aside>
    </div>
  );
}
