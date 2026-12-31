// The sidebar: a way to a new application, to the search and to the page of
// all the applications, the list of those, each with its assets, then a cog for
// Settings. A dot on the cog says the server or the agent needs attention, and
// it opens the tab that deals with it. The button that hides the sidebar stays
// where it is while the sidebar comes and goes, and has the dot while the cog is
// out of sight.

import { useRouter } from "../router";
import { namedAgent, type AgentStatus } from "../state/agent";
import { attention } from "../state/attention";
import { useFeed } from "../state/context";
import { SETTINGS, within } from "../state/routes";
import { searchKeyHint } from "../state/search";
import { isMac } from "../views/useSearchKey";
import type { SidebarView } from "../views/useSidebar";
import { AppList, type AppListProps } from "./AppList";
import { TabIcon } from "./TabIcon";

export const SIDEBAR_ID = "sidebar";
export const SIDEBAR_BUTTON_ID = "sidebar-button";

export function Sidebar({
  view,
  status,
  on,
  onNew,
  onSearch,
  ...list
}: Omit<AppListProps, "home" | "onTyping"> & {
  view: SidebarView;
  // The agent programs, or null until they are read.
  status: AgentStatus | null;
  // Which of its own pages is shown: a new application's or the home page.
  on: "new" | "home" | null;
  // Ask for a new application.
  onNew: () => void;
  // Open the search.
  onSearch: () => void;
}) {
  const { state, link } = useFeed();
  const { path } = useRouter();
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
        aria-label="Apps and settings"
        // Going anywhere puts it away.
        onClick={(e) => {
          if ((e.target as HTMLElement).closest("a")) view.leave();
        }}
      >
        <nav className="sidebar-nav" aria-label="Apps">
          <button
            type="button"
            className="sidebar-link"
            aria-current={on === "new" ? "page" : undefined}
            onClick={() => {
              onNew();
              view.leave();
            }}
          >
            <TabIcon tab="new" />
            Create
          </button>
          <button type="button" className="sidebar-link" aria-haspopup="dialog" onClick={onSearch}>
            <TabIcon tab="search" />
            Search
            <span className="search-key">{searchKeyHint(isMac())}</span>
          </button>
          <AppList {...list} home={on === "home"} onTyping={view.onTyping} />
        </nav>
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
