// The page: the sidebar beside a header and the view, over the status bar. The
// header is a breadcrumb: the open folder, which is the folder switcher, then
// the application whose page is open. An application's page has an address of
// its own, and so do the settings, a tab's under it; the settings open in a
// dialog over whichever page was open.

import { useState } from "react";
import { codeRefused, pageToken } from "./api/token";
import { RouterProvider, useRouter } from "./router";
import { FolderMenu } from "./components/FolderMenu";
import { SIDEBAR_ID, Sidebar } from "./components/Sidebar";
import { StatusBar } from "./components/StatusBar";
import { TabIcon } from "./components/TabIcon";
import { useFeed } from "./state/context";
import { FeedProvider } from "./state/FeedProvider";
import { useFolders } from "./state/folderContext";
import { FolderProvider } from "./state/FolderProvider";
import { HOME, SETTINGS, appRoute, within } from "./state/routes";
import { HomeView } from "./views/HomeView";
import { SettingsView } from "./views/SettingsView";
import { useApps } from "./views/useApps";
import { useDrawer } from "./views/useDrawer";
import { usePictures } from "./views/usePictures";
import { useTheme } from "./views/useTheme";
import "./App.css";

const MENU_BUTTON_ID = "menu-button";

export default function App() {
  if (!pageToken()) return <Locked />;
  return (
    <RouterProvider>
      <FeedProvider>
        <FolderProvider>
          <Shell />
        </FolderProvider>
      </FeedProvider>
    </RouterProvider>
  );
}

function Shell() {
  const { path, navigate } = useRouter();
  const { link } = useFeed();
  const folder = useFolders().open;
  const listed = useApps(folder?.path ?? null);
  const [pictures, captured] = usePictures(folder?.path ?? null, listed.apps);
  // The page under the settings dialog: the last one open.
  const [under, setUnder] = useState(HOME);
  const settings = within(path, SETTINGS);
  const drawer = useDrawer(SIDEBAR_ID, MENU_BUTTON_ID, settings);
  if (!settings && path !== under) setUnder(path);
  useTheme();
  if (link === "unauthorized") return <Locked />;

  // An application's page is the open folder's. Under the settings, where
  // another folder may have been opened, another's gives way to home.
  const asked = appRoute(settings ? under : path);
  const route = asked && asked.folder === folder?.id ? asked : null;
  const app = route ? (listed.apps.find((one) => one.file === route.file) ?? null) : null;
  const left = settings && !route;
  const only = app ?? (asked && !left && listed.known ? "missing" : null);

  return (
    <div className="app">
      <Sidebar
        folder={folder}
        apps={listed.apps}
        known={listed.known}
        pictures={pictures}
        on={app?.file ?? null}
        shown={drawer.shown}
        onClose={drawer.close}
      />
      <div className="app-rest" inert={drawer.shown}>
        <div className="page">
          <header className="topbar">
            <button
              type="button"
              className="menu-button"
              aria-label="Menu"
              aria-expanded={drawer.shown}
              aria-controls={SIDEBAR_ID}
              id={MENU_BUTTON_ID}
              onClick={drawer.toggle}
            >
              <TabIcon tab="menu" />
            </button>
            <nav className="crumbs" aria-label="Breadcrumb">
              <FolderMenu />
              {app && (
                <>
                  <span className="crumbs-sep" aria-hidden="true">
                    /
                  </span>
                  <span className="crumbs-app" aria-current="page" title={app.name}>
                    {app.name}
                  </span>
                </>
              )}
            </nav>
          </header>
          <HomeView folder={folder?.path ?? null} listed={listed} pictures={pictures} onCaptured={captured} only={only} />
        </div>
        <StatusBar />
      </div>
      {settings && (
        <SettingsView
          tab={path.slice(SETTINGS.length + 1) || null}
          onClose={() => navigate(route ? under : HOME)}
        />
      )}
    </div>
  );
}

// A page without the server's token, or with one from an earlier start.
function Locked() {
  return (
    <div className="locked">
      <img src="/favicon.svg" alt="" width={40} height={40} />
      <h1>Concinnity</h1>
      {codeRefused() && (
        <p>The code this page was opened with was already used or has expired.</p>
      )}
      <p>
        This page needs the address the server printed when it started, which carries its token.
        Run <code>cn</code> in a project folder to open it.
      </p>
    </div>
  );
}
