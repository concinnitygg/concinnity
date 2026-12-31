// The page: the sidebar beside a header and the view, over the status bar. The
// header is a breadcrumb: the open folder, a switcher to the others, then the
// application whose page is open, one too while the sidebar and its list of them
// are hidden, and at its right the machine. The view is the home page, the one a
// new application is asked for on, or an application's own. The last two hold the
// prompt at their bottom, and a prompt sent for a new application leads to that
// one's page. Each has an address of its own, and so do the settings, a tab's
// under it; the settings open in a dialog over whichever page was open, which
// Back returns to.

import logo from "../../../assets/logo-small.svg";
import { useCallback, useRef, useState } from "react";
import { codeRefused, pageToken } from "./api/token";
import { RouterProvider, useRouter } from "./router";
import { AppPicker } from "./components/AppPicker";
import { AppStatus } from "./components/AppStatus";
import { FolderMenu } from "./components/FolderMenu";
import { HostMenu } from "./components/HostMenu";
import { PromptAsk, PromptDock, type Asking } from "./components/PromptDock";
import { SearchModal } from "./components/SearchModal";
import { SetupDialog } from "./components/SetupDialog";
import { SIDEBAR_BUTTON_ID, SIDEBAR_ID, Sidebar } from "./components/Sidebar";
import { StatusBar } from "./components/StatusBar";
import { useHost } from "./host/useHost";
import { earlierRuns, earlierUnmade, isLive } from "./state/agent";
import { answerWait, onOf, phaseOf, placesKey } from "./state/apps";
import type { Asset } from "./state/assets";
import { useFeed } from "./state/context";
import { draftKey } from "./state/drafts";
import { pageAt } from "./state/entry";
import { FeedProvider } from "./state/FeedProvider";
import { useFolders } from "./state/folderContext";
import { FolderProvider } from "./state/FolderProvider";
import { isExpanded } from "./state/expanded";
import { pageOf } from "./state/page";
import { SETTINGS, appPath, folderOf, folderRoute, homePath, newPath, settingsPath, settingsTab, within } from "./state/routes";
import { appsFolder } from "./state/setup";
import { signalOf, signalsOf } from "./state/signal";
import { starterOf, typed } from "./state/starters";
import { AppView } from "./views/AppView";
import { HomeView } from "./views/HomeView";
import { NewView } from "./views/NewView";
import { SettingsView } from "./views/SettingsView";
import { pointAt } from "./views/point";
import { useAgentStatus } from "./views/useAgentStatus";
import { useApps } from "./views/useApps";
import { useAssets } from "./views/useAssets";
import { useBack } from "./views/useBack";
import { pictureKey, useCaptures } from "./views/useCaptures";
import { useDrafts } from "./views/useDrafts";
import { useExpanded } from "./views/useExpanded";
import { usePictures } from "./views/usePictures";
import { usePrompt } from "./views/usePrompt";
import { useScroll } from "./views/useScroll";
import { useSearchKey } from "./views/useSearchKey";
import { useSeenFailures } from "./views/useSeenFailures";
import { useSentPrompt } from "./views/useSentPrompt";
import { useSession } from "./views/useSession";
import { useSetup } from "./views/useSetup";
import { useSidebar } from "./views/useSidebar";
import { useTheme } from "./views/useTheme";
import "./App.css";
import "./styles/run.css";
import "./styles/wizard.css";

const NO_ASSETS: Asset[] = [];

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
  const { path, entry, navigate, replace, back } = useRouter();
  const { state, link, server } = useFeed();
  const machine = useHost(link === "live", state.session?.graphics_api);
  const folder = useFolders().open;
  const at = folder?.path ?? null;
  const open = folder?.id ?? null;
  const listed = useApps(at);
  const [pictures, captured] = usePictures(at, listed.apps);
  const settings = within(path, SETTINGS);
  // Which prompt was last asked for, by its draft's key, and how many times one
  // was: the bar takes the cursor for each.
  const [cue, setCue] = useState({ key: "", n: 0 });
  // Whether the search is open, and what it last asked the assets' filter for.
  const [searching, setSearching] = useState(false);
  const [sought, setSought] = useState({ text: "", n: 0 });
  // What the prompt bar was last about, by its draft's key.
  const [lastAbout, setLastAbout] = useState<string | null>(null);
  const control = useSession(at, listed.apps);
  const agents = useAgentStatus(at, settings, listed.known ? placesKey(listed.apps, listed.archived) : null);
  const setup = useSetup(agents.status, settings);
  const prompt = usePrompt(at, agents, listed.reread);
  const had = [...listed.apps, ...listed.archived].map((one) => one.file);
  // While a prompt runs a file being written may not be listed.
  const settled = listed.known && !prompt.agent.runs.some((run) => isLive(run.state));
  const [drafts, draft] = useDrafts(at, settled ? had : null);
  // The application the session is on, whose picture is taken as it plays.
  const on = onOf(control.starting, control.session, at, listed.apps);
  const playing = listed.apps.find((one) => one.file === on) ?? null;
  useCaptures(at ?? "", playing, phaseOf(control.session, control.busy), control.session, captured);
  useTheme();

  // Whether apps have nowhere to be kept: no folder is open, or the open one
  // is no place for them, for the reason the server gives.
  const homeless = server !== null && !appsFolder(folder, server.unfit);
  const page = pageAt({ path, entry });
  const { route, app, run, own, missing, making, latest } = pageOf({
    at: page,
    covering: settings,
    folder: open,
    homeless,
    apps: listed.apps,
    had,
    known: listed.known,
    tried: listed.tried,
    runs: prompt.agent.runs,
    runsKnown: prompt.agent.known,
    runsTried: agents.tried,
    runsCurrent: agents.current,
  });
  // The prompt going on for a new application, which stands in for the form it
  // was asked in.
  const planned = making && run && isLive(run.state) ? run.id : null;
  const setSent = useSentPrompt(open, planned, settings);
  const covered = settings || setup.step !== null;
  const sidebar = useSidebar(SIDEBAR_ID, SIDEBAR_BUTTON_ID, covered || searching);
  const openPage = folder && app && appPath(folder.id, app.file);
  const { expanded, toggle, expandOpen } = useExpanded(openPage);
  // The search looks through the open application's, expanded or not.
  const assets = useAssets(folder, listed.apps, (page) => page === openPage || isExpanded(expanded, page));
  const [seen, see] = useSeenFailures();
  // A dialog that comes up over the search takes its place.
  if (covered && searching) setSearching(false);
  const openSearch = () => {
    // The drawer covers the page the search is over.
    sidebar.leave();
    setSearching(true);
  };
  const closeSearch = useCallback(() => setSearching(false), []);
  useBack(searching, closeSearch);
  useSearchKey(() => (searching ? closeSearch() : openSearch()), searching);
  const view = useRef<HTMLElement>(null);
  // What the status by the application's name leads to.
  const pointed = useRef<HTMLElement>(null);
  useScroll(view, settings, listed.tried && agents.tried);
  if (link === "unauthorized") return <Locked />;

  // Closing the settings goes back to the page they were opened over, or home
  // when they were opened by their address or another folder since.
  const named = folderOf(page);
  const closeSettings = () => {
    if (entry.under === null || (named !== null && named !== open)) replace(homePath(open));
    else back();
  };
  const starting = drafts[draftKey(at)];
  // What the prompt is about, if the page has one.
  const asking: Asking | null = making
    ? homeless || !folder || planned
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
  // Stops the application's own prompt. The button pressed goes with it, so the
  // keyboard is given the bar, or the one that comes back in its place.
  const next = making ? draftKey(at) : about;
  const stop =
    own && isLive(own.state)
      ? (byKeyboard: boolean) => {
          void prompt.agent.stop(own);
          if (byKeyboard && next !== null) setCue((cue) => ({ key: next, n: cue.n + 1 }));
        }
      : null;
  const askFor = (to: string, key: string) => {
    navigate(to);
    setCue((cue) => ({ key, n: cue.n + 1 }));
  };
  // What the application of the page is called, or null when it is no one's.
  const title = app?.name ?? (making || (route && run && isLive(run.state)) ? "New app" : null);
  // One gone with a prompt that failed has no name, but that prompt's mark.
  const marked = own !== null && signalOf(own, seen) !== null;
  const crumb = sidebar.docked ? title !== null || marked : !route || app !== null || listed.tried;
  const retried = (id: string) => folder && setSent({ run: id, folder: folder.id, from: path });
  const askNew = () => askFor(newPath(open), draftKey(at));
  // Whether the page shown is the one a new application is asked for on.
  const asksNew = making && (folder !== null || homeless);
  // The page a new application is asked for on puts the bar in its own place.
  const Bar = making ? PromptAsk : PromptDock;
  const bar = asking && about !== null && (
    <Bar
      prompt={prompt}
      asking={asking}
      unanswered={answerWait(state.runs, at, listed.apps, "app" in asking ? asking.app.file : null)}
      bare={making}
      text={drafts[about]?.text ?? ""}
      onText={(text) => draft(about, "app" in asking ? { text } : typed(starting, text))}
      // The empty folder's home page has its cards back once a run starts, so
      // the prompt sets off from the page it stands for.
      onSending={() => making && navigate(newPath(open))}
      onSent={(id) => {
        draft(about, null);
        if (making && folder) setSent({ run: id, folder: folder.id, from: newPath(open) });
      }}
      onStop={stop}
      stopFailed={stop && own ? prompt.agent.failedOn(own) : null}
      cue={cue.key === about ? cue.n : 0}
    />
  );

  return (
    <div className="app">
      <Sidebar
        view={sidebar}
        status={agents.status}
        folder={folder}
        apps={listed.apps}
        open={app}
        signals={signalsOf(listed.apps, prompt.agent.known ? prompt.agent.runs : [], seen)}
        expanded={expanded}
        assets={assets}
        onToggle={toggle}
        sought={sought}
        on={asksNew ? "new" : folderRoute(page) && !missing ? "home" : null}
        onNew={askNew}
        onSearch={openSearch}
      />
      <div className="app-rest" inert={sidebar.drawer}>
        <div className="page">
          <header className={`topbar${sidebar.docked ? "" : " is-alone"}`}>
            <nav className="crumbs" aria-label="Breadcrumb">
              <FolderMenu />
              {folder && crumb && (
                <>
                  <span className="crumbs-sep" aria-hidden="true">
                    /
                  </span>
                  {own && (
                    <AppStatus
                      run={own}
                      seen={seen}
                      busy={prompt.agent.busy}
                      onStop={(byKeyboard) => stop?.(byKeyboard)}
                      onPoint={() => {
                        pointAt(pointed.current);
                        if (own.state === "failed") see(own.id);
                      }}
                    />
                  )}
                  {sidebar.docked ? (
                    title !== null && (
                      <span className="crumbs-name" title={app?.file}>
                        {title}
                      </span>
                    )
                  ) : (
                    <AppPicker
                      folder={folder}
                      apps={listed.apps}
                      pictures={pictures}
                      open={app}
                      name={title}
                      onNew={askNew}
                    />
                  )}
                </>
              )}
            </nav>
            <HostMenu machine={machine} />
          </header>
          <main className="view" ref={view}>
            {/* Above every view, as the page shows another once its last app is gone. */}
            {listed.savesKept && (
              <p className="notice notice-warn" role="alert">
                {listed.savesKept}
              </p>
            )}
            {asksNew ? (
              <NewView
                homeless={homeless}
                why={server?.unfit ?? null}
                control={control}
                bar={bar}
                prompt={prompt}
                run={folder && run}
                earlier={earlierUnmade(prompt.agent.runs, run)}
                pointed={pointed}
                onRetried={retried}
                draft={starting}
                onDraft={(to) => draft(draftKey(at), to)}
                onCue={() => setCue((cue) => ({ key: draftKey(at), n: cue.n + 1 }))}
              />
            ) : folder && route && (app || run) ? (
              <AppView
                // What one application's page holds, such as why its menu
                // failed, is not shown on another's.
                key={appPath(folder.id, route.file)}
                folder={folder}
                file={route.file}
                app={app}
                run={run}
                earlier={earlierRuns(prompt.agent.runs, run, route.file)}
                apps={listed.apps}
                picture={pictures[pictureKey(folder.path, route.file)]}
                on={on}
                control={control}
                prompt={prompt}
                pointed={pointed}
                onRetried={retried}
                onLeft={() => navigate(homePath(open))}
                onChanged={() => {
                  listed.reread();
                  navigate(homePath(open));
                }}
              />
            ) : (
              <HomeView
                // Nor is a dialog about one folder's application shown over
                // another folder.
                key={open}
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
                left={setup.todo}
                onSetup={() => setup.ask(setup.todo[0] ?? "agent")}
                onSetupHide={() => setup.close(true)}
              />
            )}
            {!making && bar}
          </main>
        </div>
        <StatusBar />
      </div>
      {settings && (
        <SettingsView
          tab={settingsTab(path)}
          agents={agents}
          machine={machine}
          onTab={(id) => navigate(settingsPath(id))}
          onClose={closeSettings}
          onSetup={() => {
            closeSettings();
            setup.ask("agent");
          }}
        />
      )}
      {searching && (
        <SearchModal
          folder={folder}
          apps={listed.apps}
          app={app}
          assets={(openPage && assets[openPage]?.assets) || NO_ASSETS}
          onOpen={(target) => {
            if ("go" in target) {
              navigate(target.go);
            } else {
              setSought((sought) => ({ text: target.filter, n: sought.n + 1 }));
              expandOpen();
              sidebar.show();
            }
          }}
          onClose={closeSearch}
        />
      )}
      {setup.step && (
        <SetupDialog
          key={setup.step}
          agents={agents}
          from={setup.step}
          first={setup.unasked}
          onClose={setup.close}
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
        <p>The link this page was opened with was already used or has expired.</p>
      )}
      <p>
        Concinnity has to open this page itself. Run <code>cn</code> in your project folder and it opens
        here, or open the address it prints.
      </p>
    </div>
  );
}
