// The page: the sidebar beside a header and the view, over the status bar. The
// header is a breadcrumb: the open folder, which is the folder switcher, then
// the application whose page is open. The view is the home page or an
// application's own. Neither has the prompt in it: a prompt is asked for, from
// New, an application's menu or the Change button of its page, and opens in a
// dialog over the page. An application's page has an address of its own, and
// so do the settings, a tab's under it; the settings open in a dialog over
// whichever page was open.

import { useState } from "react";
import { codeRefused, pageToken } from "./api/token";
import { RouterProvider, useRouter } from "./router";
import { AskDialog, type Ask } from "./components/AskDialog";
import { FolderMenu } from "./components/FolderMenu";
import { SetupDialog } from "./components/SetupDialog";
import { SIDEBAR_ID, Sidebar } from "./components/Sidebar";
import { StatusBar } from "./components/StatusBar";
import { TabIcon } from "./components/TabIcon";
import { setSettings } from "./api/client";
import { isLive } from "./state/agent";
import { onOf, phaseOf } from "./state/apps";
import { useFeed } from "./state/context";
import { draftKey, withDraft, withoutGone, type Draft, type Drafts } from "./state/drafts";
import { FeedProvider } from "./state/FeedProvider";
import { useFolders } from "./state/folderContext";
import { FolderProvider } from "./state/FolderProvider";
import { HOME, SETTINGS, appRoute, within } from "./state/routes";
import { setupHidden, unfinished, type Step } from "./state/setup";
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
  const { state, link, server, know } = useFeed();
  const folder = useFolders().open;
  const at = folder?.path ?? null;
  const listed = useApps(at);
  const [pictures, captured] = usePictures(at, listed.apps);
  // The page under the settings dialog: the last one open.
  const [under, setUnder] = useState(HOME);
  const settings = within(path, SETTINGS);
  // What was asked on a page of a folder.
  const [wanted, setWanted] = useState<{ ask: Ask; folder: string | null; path: string } | null>(null);
  // What was typed in a prompt bar and not sent, by what the bar was about.
  const [drafts, setDrafts] = useState<Drafts>({});
  const draft = (key: string, to: Draft | null) => setDrafts((drafts) => withDraft(drafts, key, to));
  if (!settings && path !== under) setUnder(path);
  const control = useSession();
  const agents = useAgentStatus(at, settings);
  // The setup: asked for at a step, or open by itself, on the first step
  // still to do, while one is and the person has not asked never to see it.
  // Once open it stays until it is closed, whatever gets done meanwhile, and
  // a page that closed it does not open it again. Nothing is judged before
  // the settings, the agent programs and the server are all read.
  const [wantedSetup, setWantedSetup] = useState<Step | null>(null);
  const [openedSetup, setOpenedSetup] = useState<Step | null>(null);
  const [setupClosed, setSetupClosed] = useState(false);
  const read = state.settings !== null && agents.status !== null && server !== null;
  const undone = read ? unfinished(agents.status) : [];
  const needed = undone.length > 0 && !setupHidden(state.settings);
  if (needed && !setupClosed && openedSetup === null && !settings) setOpenedSetup(undone[0]);
  const setup = settings ? null : (wantedSetup ?? (setupClosed ? null : openedSetup));
  // Close it, and with `hide` never open it unasked or say it is unfinished
  // again. A setting that cannot be kept leaves it closed for this page all
  // the same.
  const closeSetup = (hide: boolean) => {
    setWantedSetup(null);
    setSetupClosed(true);
    if (hide) know(() => setSettings({ setup_hidden: true })).catch(() => {});
  };
  // What of it is still to do, said while it is closed.
  const todo = needed && setup === null ? undone : [];
  const prompt = usePrompt(at, agents, listed.reread);
  // A draft about an application the folder no longer has is dropped: one
  // moved to the trash, or undone with its prompt. An archived one may come
  // back, and while a prompt runs a file being written may not be listed.
  const settled = listed.known && !prompt.agent.runs.some((run) => isLive(run.state));
  const had = [...listed.apps, ...listed.archived].map((one) => one.file);
  const current = settled ? withoutGone(drafts, at, had) : drafts;
  if (current !== drafts) setDrafts(current);
  // What was asked holds on its page and folder alone: another drops it, so
  // coming back shows no dialog. One about an application is dropped with
  // its draft, once the application is gone, and not while a file is only
  // being written again.
  const lost = wanted !== null && wanted.ask !== "new" && settled && !had.includes(wanted.ask.app.file);
  const held = wanted !== null && wanted.path === path && wanted.folder === at && !lost;
  // However the dialog goes, why its prompt was not sent goes with it.
  const drop = () => {
    setWanted(null);
    prompt.agent.forget();
  };
  if (wanted && !held) drop();
  const ask = held ? wanted.ask : null;
  const drawer = useDrawer(SIDEBAR_ID, MENU_BUTTON_ID, settings || ask !== null || setup !== null);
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
          setWanted({ ask: "new", folder: at, path: HOME });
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
                onPrompt={() => setWanted({ ask: { app }, folder: at, path })}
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
                onAsk={(ask) => setWanted({ ask, folder: at, path })}
                newDraft={drafts[askKey(at, "new")]}
                onNewDraft={(to) => draft(askKey(at, "new"), to)}
                missing={missing}
                left={todo}
                onSetup={() => setWantedSetup(todo[0] ?? "agent")}
                onSetupHide={() => closeSetup(true)}
              />
            )}
          </main>
        </div>
        <StatusBar />
      </div>
      {ask && !setup && (
        <AskDialog
          // Each thing asked opens afresh.
          key={askKey(at, ask)}
          folder={folder}
          prompt={prompt}
          ask={ask}
          draft={drafts[askKey(at, ask)]}
          onDraft={(to) => draft(askKey(at, ask), to)}
          onClose={drop}
        />
      )}
      {settings && (
        <SettingsView
          tab={path.slice(SETTINGS.length + 1) || null}
          agents={agents}
          onClose={() => navigate(route ? under : HOME)}
          onSetup={() => {
            navigate(route ? under : HOME);
            setWantedSetup("agent");
          }}
        />
      )}
      {setup && (
        <SetupDialog
          key={setup}
          agents={agents}
          from={setup}
          first={wantedSetup === null}
          onLeave={closeSetup}
          onClose={() => closeSetup(false)}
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
