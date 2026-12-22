// The page: the sidebar beside a header and the view, over the status bar. The
// header is a breadcrumb: the open folder, which is the folder switcher, then
// the application whose page is open. The view is the home page or an
// application's own. An application's page has the prompt that changes it at
// its foot; the home page has none. There a prompt is asked for, from New or
// an application's menu, and opens in a dialog over the page. An application's
// page has an address of its own, and so do the settings, a tab's under it;
// the settings open in a dialog over whichever page was open.

import { useState } from "react";
import { codeRefused, pageToken } from "./api/token";
import { RouterProvider, useRouter } from "./router";
import { AgentPanel } from "./components/AgentPanel";
import { AskDialog, type Ask } from "./components/AskDialog";
import { FolderMenu } from "./components/FolderMenu";
import { SIDEBAR_ID, Sidebar } from "./components/Sidebar";
import { StatusBar } from "./components/StatusBar";
import { TabIcon } from "./components/TabIcon";
import { isLive } from "./state/agent";
import { onOf, phaseOf } from "./state/apps";
import { useFeed } from "./state/context";
import { draftKey, withDraft, withoutGone, type Draft, type Drafts } from "./state/drafts";
import { FeedProvider } from "./state/FeedProvider";
import { useFolders } from "./state/folderContext";
import { FolderProvider } from "./state/FolderProvider";
import { HOME, SETTINGS, appRoute, within } from "./state/routes";
import { AppView } from "./views/AppView";
import { HomeView } from "./views/HomeView";
import { SettingsView } from "./views/SettingsView";
import { useAgentStatus } from "./views/useAgentStatus";
import { useApps } from "./views/useApps";
import { pictureKey, useCaptures } from "./views/useCaptures";
import { useDrawer } from "./views/useDrawer";
import { usePictures } from "./views/usePictures";
import { usePrompt } from "./views/usePrompt";
import { useSession } from "./views/useSession";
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
  const at = folder?.path ?? null;
  const listed = useApps(at);
  const [pictures, captured] = usePictures(at, listed.apps);
  // The page under the settings dialog: the last one open.
  const [under, setUnder] = useState(HOME);
  const settings = within(path, SETTINGS);
  // What was asked on the home page of a folder, which holds there alone:
  // another page or folder drops it, so coming back shows no dialog.
  const [wanted, setWanted] = useState<{ ask: Ask; folder: string | null } | null>(null);
  const held = wanted !== null && path === HOME && wanted.folder === at;
  if (wanted && !held) setWanted(null);
  const ask = held ? wanted.ask : null;
  // What was typed in a prompt bar and not sent, by what the bar was about.
  const [drafts, setDrafts] = useState<Drafts>({});
  const draft = (key: string, to: Draft | null) => setDrafts((drafts) => withDraft(drafts, key, to));
  const drawer = useDrawer(SIDEBAR_ID, MENU_BUTTON_ID, settings || ask !== null);
  if (!settings && path !== under) setUnder(path);
  const control = useSession();
  const agents = useAgentStatus(at, settings);
  const prompt = usePrompt(at, agents, listed.reread);
  // A draft about an application the folder no longer has is dropped: one
  // moved to the trash, or undone with its prompt. An archived one may come
  // back, and while a prompt runs a file being written may not be listed.
  const settled = listed.known && !prompt.agent.runs.some((run) => isLive(run.state));
  const had = [...listed.apps, ...listed.archived].map((one) => one.file);
  const current = settled ? withoutGone(drafts, at, had) : drafts;
  if (current !== drafts) setDrafts(current);
  // The application the session is on, whose picture is taken as it plays.
  const on = onOf(control.starting, control.session, at, listed.apps);
  const playing = listed.apps.find((one) => one.file === on) ?? null;
  useCaptures(at ?? "", playing, phaseOf(control.session, control.busy), control.session, captured);
  useTheme();
  if (link === "unauthorized") return <Locked />;

  // An application's page is the open folder's. Under the settings, where
  // another folder may have been opened, another's gives way to home.
  const asked = appRoute(settings ? under : path);
  const route = asked && asked.folder === folder?.id ? asked : null;
  const app = route ? (listed.apps.find((one) => one.file === route.file) ?? null) : null;
  const left = settings && !route;
  const missing = !app && asked !== null && !left && listed.known;

  return (
    <div className="app">
      <Sidebar
        folder={folder}
        status={agents.status}
        apps={listed.apps}
        known={listed.known}
        pictures={pictures}
        on={app?.file ?? null}
        shown={drawer.shown}
        onNew={() => {
          navigate(HOME);
          setWanted({ ask: "new", folder: at });
        }}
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
          <main className="view">
            {folder && app ? (
              <AppView
                // What one application's page holds, such as why its menu
                // failed, is not shown on another's.
                key={app.file}
                folder={folder}
                app={app}
                apps={listed.apps}
                picture={pictures[pictureKey(folder.path, app.file)]}
                on={on}
                control={control}
                prompt={prompt}
                onChanged={() => {
                  listed.reread();
                  navigate(HOME);
                }}
              />
            ) : (
              <HomeView
                folder={folder}
                listed={listed}
                pictures={pictures}
                on={on}
                control={control}
                prompt={prompt}
                onAsk={(ask) => setWanted({ ask, folder: at })}
                missing={missing}
              />
            )}
            {app && (
              <div className="dock">
                <AgentPanel
                  key={`${folder?.id} ${app.file}`}
                  prompt={prompt}
                  asking={{ app }}
                  text={drafts[draftKey(at, app.file)]?.text ?? ""}
                  onText={(text) => draft(draftKey(at, app.file), { text })}
                  onSent={() => draft(draftKey(at, app.file), null)}
                />
              </div>
            )}
          </main>
        </div>
        <StatusBar />
      </div>
      {ask && !missing && (
        <AskDialog
          // Each thing asked opens afresh.
          key={askKey(at, ask)}
          folder={folder}
          prompt={prompt}
          ask={ask}
          draft={drafts[askKey(at, ask)]}
          onDraft={(to) => draft(askKey(at, ask), to)}
          onClose={() => setWanted(null)}
        />
      )}
      {settings && (
        <SettingsView
          tab={path.slice(SETTINGS.length + 1) || null}
          agents={agents}
          onClose={() => navigate(route ? under : HOME)}
        />
      )}
    </div>
  );
}

// The key of the draft about what is asked in `folder`.
function askKey(folder: string | null, ask: Ask): string {
  return ask === "new" ? draftKey(folder) : draftKey(folder, ask.app.file);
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
