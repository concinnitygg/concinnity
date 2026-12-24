// The page: the sidebar beside a header and the view, over the status bar. The
// header is a breadcrumb: the open folder, then the application whose page is
// open, each a switcher to the others. The view is the home page, the one a new
// application is asked for on, or an application's own. The last two hold the
// prompt at their bottom, and a prompt sent for a new application leads to that
// one's page. Each has an address of its own, and so do the settings, a tab's
// under it; the settings open in a dialog over whichever page was open.

import logo from "../../../assets/logo-small.svg";
import { useEffect, useRef, useState } from "react";
import { codeRefused, pageToken } from "./api/token";
import { RouterProvider, useRouter } from "./router";
import { AppPicker } from "./components/AppPicker";
import { FolderMenu } from "./components/FolderMenu";
import { PromptDock, type Asking } from "./components/PromptDock";
import { SetupDialog } from "./components/SetupDialog";
import { SIDEBAR_BUTTON_ID, SIDEBAR_ID, Sidebar } from "./components/Sidebar";
import { StatusBar } from "./components/StatusBar";
import { setSettings } from "./api/client";
import { earlierRuns, goneRunOf, isLive, ownRunOf, shownRun, shownRunOf } from "./state/agent";
import { onOf, phaseOf, placesKey } from "./state/apps";
import { useFeed } from "./state/context";
import { draftKey, withDraft, withoutGone, type Draft, type Drafts } from "./state/drafts";
import { FeedProvider } from "./state/FeedProvider";
import { useFolders } from "./state/folderContext";
import { FolderProvider } from "./state/FolderProvider";
import { HOME, NEW, SETTINGS, appPath, appRoute, within } from "./state/routes";
import { appsFolder, setupHidden, unfinished, type Step } from "./state/setup";
import { starterOf } from "./state/starters";
import { AppView } from "./views/AppView";
import { HomeView } from "./views/HomeView";
import { NewView } from "./views/NewView";
import { SettingsView } from "./views/SettingsView";
import { useAgentStatus } from "./views/useAgentStatus";
import { useApps } from "./views/useApps";
import { pictureKey, useCaptures } from "./views/useCaptures";
import { usePictures } from "./views/usePictures";
import { usePrompt } from "./views/usePrompt";
import { useSession } from "./views/useSession";
import { useSidebar } from "./views/useSidebar";
import { useTheme } from "./views/useTheme";
import "./App.css";
import "./styles/run.css";
import "./styles/wizard.css";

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
  const open = folder?.id ?? null;
  const listed = useApps(at);
  const [pictures, captured] = usePictures(at, listed.apps);
  // The page under the settings dialog: the last one open.
  const [under, setUnder] = useState(HOME);
  const settings = within(path, SETTINGS);
  // Which prompt was last asked for, by its draft's key, and how many times one
  // was: the bar takes the cursor for each.
  const [cue, setCue] = useState({ key: "", n: 0 });
  // What the prompt bar was last about, by its draft's key.
  const [lastAbout, setLastAbout] = useState<string | null>(null);
  // What was typed in a prompt bar and not sent, by what the bar was about.
  const [drafts, setDrafts] = useState<Drafts>({});
  const draft = (key: string, to: Draft | null) => setDrafts((drafts) => withDraft(drafts, key, to));
  if (!settings && path !== under) setUnder(path);
  const control = useSession();
  const agents = useAgentStatus(at, settings, listed.known ? placesKey(listed.apps, listed.archived) : null);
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
  // A prompt sent for a new application leads to that one's page, once its run
  // says which it is, if the person is still on the page it was sent `from`. It
  // is judged once, as the runs are read again on each connection.
  const [sent, setSent] = useState<{ run: string; folder: string; from: string } | null>(null);
  const made = sent && state.runs[sent.run]?.app;
  const led = useRef<string | null>(null);
  useEffect(() => {
    // Under the settings the page waits.
    if (!sent || !made || settings || led.current === sent.run) return;
    led.current = sent.run;
    if (path === sent.from && open === sent.folder) navigate(appPath(sent.folder, made));
  }, [sent, made, settings, path, open, navigate]);
  // The application the session is on, whose picture is taken as it plays.
  const on = onOf(control.starting, control.session, at, listed.apps);
  const playing = listed.apps.find((one) => one.file === on) ?? null;
  useCaptures(at ?? "", playing, phaseOf(control.session, control.busy), control.session, captured);
  useTheme();

  // An application's page is the open folder's. Under the settings, where
  // another folder may have been opened, another's gives way to home.
  const page = settings ? under : path;
  const asked = appRoute(page);
  const route = asked && asked.folder === folder?.id ? asked : null;
  const app = route ? (listed.apps.find((one) => one.file === route.file) ?? null) : null;
  // While the folders or the applications are not read yet the page is taken to
  // be the one its address names, so the sidebar does not come and go.
  const inApp = app !== null || (state.projects === null ? asked !== null : route !== null && !listed.known);
  const sidebar = useSidebar(SIDEBAR_ID, SIDEBAR_BUTTON_ID, inApp, settings || setup !== null);
  if (link === "unauthorized") return <Locked />;

  // The run its page shows. One that started the application stands in for it
  // while the application is not listed, before it is and after it went.
  const runOf = app ? shownRunOf : listed.known ? goneRunOf : ownRunOf;
  const run = route && runOf(prompt.agent.runs, route.file);
  const left = settings && !route;
  // Where closing the settings leads.
  const back = route || page === NEW ? under : HOME;
  const missing = !app && !run && asked !== null && !left && listed.known && prompt.agent.known;
  // Whether apps have nowhere to be kept: no folder is open, or the open one
  // is no place for them, for the reason the server gives.
  const homeless = server !== null && !appsFolder(folder, server.unfit);
  // The run the home page shows, once the folder's applications and runs were
  // both asked for, so one that is not to be shown does not show a moment.
  const latest =
    listed.tried && agents.tried ? shownRun(prompt.agent.runs, listed.known ? had : null, agents.current) : null;
  // A folder with no application, there or archived, and no run to show has,
  // for its home page, the one a new application is asked for on.
  const empty = listed.known && had.length === 0 && !latest && !homeless;
  const making = page === NEW || (!route && !missing && folder !== null && empty);
  const starting = drafts[draftKey(at)];
  // What the prompt at the bottom is about, if the page has one.
  const asking: Asking | null = making
    ? homeless || !folder
      ? null
      : { starter: starterOf(starting?.starter) }
    : app
      ? { app }
      : route && run && isLive(run.state)
        ? { app: { name: "this app", file: route.file, preview: null } }
        : null;
  const about = asking && draftKey(at, "app" in asking ? asking.app.file : undefined);
  // Why a prompt was not sent is forgotten with the bar it was sent in.
  if (about !== lastAbout) {
    setLastAbout(about);
    prompt.agent.forget();
  }
  const askFor = (to: string, key: string) => {
    navigate(to);
    setCue((cue) => ({ key, n: cue.n + 1 }));
  };
  const retried = (id: string) => folder && setSent({ run: id, folder: folder.id, from: path });
  const askNew = () => askFor(NEW, draftKey(at));

  return (
    <div className="app">
      <Sidebar view={sidebar} status={agents.status} folder={at} app={app} inApp={inApp} />
      <div className="app-rest" inert={sidebar.drawer}>
        <div className="page">
          <header className={`topbar${sidebar.docked ? "" : " is-alone"}`}>
            <nav className="crumbs" aria-label="Breadcrumb">
              <FolderMenu />
              {folder && (!route || app || listed.tried) && (
                <>
                  <span className="crumbs-sep" aria-hidden="true">
                    /
                  </span>
                  <AppPicker
                    folder={folder}
                    apps={listed.apps}
                    pictures={pictures}
                    open={app}
                    making={making || (route !== null && run !== null && isLive(run.state))}
                    onNew={askNew}
                  />
                </>
              )}
            </nav>
          </header>
          <main className="view">
            {making && (folder || homeless) ? (
              <NewView
                homeless={homeless}
                why={server?.unfit ?? null}
                control={control}
                draft={starting}
                onDraft={(to) => draft(draftKey(at), to)}
                onCue={() => setCue((cue) => ({ key: draftKey(at), n: cue.n + 1 }))}
              />
            ) : folder && route && (app || run) ? (
              <AppView
                // What one application's page holds, such as why its menu
                // failed, is not shown on another's.
                key={route.file}
                folder={folder}
                app={app}
                run={run}
                earlier={earlierRuns(prompt.agent.runs, run, route.file)}
                apps={listed.apps}
                picture={pictures[pictureKey(folder.path, route.file)]}
                on={on}
                control={control}
                prompt={prompt}
                onRetried={retried}
                onLeft={() => navigate(HOME)}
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
                run={latest}
                onRetried={retried}
                onNew={askNew}
                onPrompt={(app) => folder && askFor(appPath(folder.id, app.file), draftKey(at, app.file))}
                homeless={homeless}
                missing={missing}
                left={todo}
                onSetup={() => setWantedSetup(todo[0] ?? "agent")}
                onSetupHide={() => closeSetup(true)}
              />
            )}
            {asking && about !== null && (
              <PromptDock
                prompt={prompt}
                asking={asking}
                text={drafts[about]?.text ?? ""}
                onText={(text) => draft(about, "app" in asking ? { text } : { ...starting, text })}
                // The empty folder's home page has its cards back once a run
                // starts, so the prompt sets off from the page it stands for.
                onSending={() => making && navigate(NEW)}
                onSent={(id) => {
                  draft(about, null);
                  if (making && folder) setSent({ run: id, folder: folder.id, from: NEW });
                }}
                cue={cue.key === about ? cue.n : 0}
              />
            )}
          </main>
        </div>
        <StatusBar />
      </div>
      {settings && (
        <SettingsView
          tab={path.slice(SETTINGS.length + 1) || null}
          agents={agents}
          onClose={() => navigate(back)}
          onSetup={() => {
            navigate(back);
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

// A page without the server's token, or with one from an earlier start.
function Locked() {
  return (
    <div className="locked">
      <img src={logo} alt="" width={40} height={40} />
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
