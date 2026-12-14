// The page: a bar with the brand and the few places to go, over the view the
// route names.

import { codeRefused, pageToken } from "./api/token";
import { DOCS } from "./docs/links";
import { RouterProvider, useRouter } from "./router";
import { StatusBar } from "./components/StatusBar";
import { useFeed } from "./state/context";
import { FeedProvider } from "./state/FeedProvider";
import { DocsView } from "./views/DocsView";
import { HomeView } from "./views/HomeView";
import { SettingsView } from "./views/SettingsView";
import type { Run } from "./views/play";
import { useRun } from "./views/useRun";
import "./App.css";
import "./docs.css";

const SETTINGS = "/settings";

const LINKS = [
  { path: DOCS, label: "Docs" },
  { path: SETTINGS, label: "Settings" },
];

export default function App() {
  if (!pageToken()) return <Locked />;
  return (
    <RouterProvider>
      <FeedProvider>
        <Shell />
      </FeedProvider>
    </RouterProvider>
  );
}

function Shell() {
  const { path } = useRouter();
  const { link, state } = useFeed();
  const [run, setRun] = useRun(state.session);
  if (link === "unauthorized") return <Locked />;
  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="/">
          <img src="/favicon.svg" alt="" width={22} height={22} />
          Concinnity
        </a>
        <nav className="nav">
          {LINKS.map((to) => (
            <a key={to.path} href={to.path} aria-current={within(path, to.path) ? "page" : undefined}>
              {to.label}
            </a>
          ))}
        </nav>
      </header>
      <View path={path} run={run} onRun={setRun} />
      <StatusBar />
    </div>
  );
}

function within(path: string, root: string): boolean {
  return path === root || path.startsWith(`${root}/`);
}

function View({ path, run, onRun }: { path: string; run: Run | null; onRun: (run: Run) => void }) {
  if (within(path, DOCS)) return <DocsView path={path} />;
  if (path === SETTINGS) return <SettingsView />;
  return <HomeView run={run} onRun={onRun} />;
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
