// The page: a bar of tabs and the server's state over the tab the route names.

import { codeRefused, pageToken } from "./api/token";
import { DOCS } from "./docs/links";
import { RouterProvider, useRouter } from "./router";
import { useFeed } from "./state/context";
import { FeedProvider } from "./state/FeedProvider";
import { DocsView } from "./views/DocsView";
import { LogView } from "./views/LogView";
import { McpView } from "./views/McpView";
import { SessionView } from "./views/SessionView";
import { SettingsView } from "./views/SettingsView";
import "./App.css";
import "./docs.css";

const TABS = [
  { path: "/", label: "Session" },
  { path: "/log", label: "Log" },
  { path: "/clients", label: "MCP" },
  { path: DOCS, label: "Docs" },
  { path: "/settings", label: "Settings" },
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
  const { link } = useFeed();
  if (link === "unauthorized") return <Locked />;
  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="/">
          <img src="/favicon.svg" alt="" width={20} height={20} />
          Concinnity
        </a>
        <nav className="tabs">
          {TABS.map((tab) => (
            <a key={tab.path} href={tab.path} className={active(path, tab.path) ? "is-active" : undefined}>
              {tab.label}
            </a>
          ))}
        </nav>
        <StatusBar />
      </header>
      <View path={path} />
    </div>
  );
}

function active(path: string, tab: string): boolean {
  return tab === "/" ? path === "/" : path === tab || path.startsWith(`${tab}/`);
}

function View({ path }: { path: string }) {
  if (path === "/log") return <LogView />;
  if (path === "/clients") return <McpView />;
  if (path === DOCS || path.startsWith(`${DOCS}/`)) return <DocsView path={path} />;
  if (path === "/settings") return <SettingsView />;
  return <SessionView />;
}

// The link to the server, the session and the errors logged, at a glance.
function StatusBar() {
  const { state, link, server } = useFeed();
  const errors = state.logs.filter((line) => line.level === "ERROR").length;
  const session = state.session;
  const mcp = (state.config?.mcp as boolean | undefined) ?? server?.mcp;
  return (
    <div className="status">
      <span className={`pill link-${link}`}>{link === "live" ? "Connected" : link === "lost" ? "Reconnecting" : "Connecting"}</span>
      <span className="pill">{session?.open ? `Open: ${session.world ?? ""}` : "No session"}</span>
      {mcp === false && <span className="pill">MCP off</span>}
      {errors > 0 && (
        <a className="pill pill-error" href="/log">
          {errors} {errors === 1 ? "error" : "errors"}
        </a>
      )}
    </div>
  );
}

// A page without the server's token, or with one from an earlier start.
function Locked() {
  return (
    <div className="locked">
      <h1>Concinnity</h1>
      {codeRefused() && (
        <p>The code this page was opened with was already used or has expired.</p>
      )}
      <p>
        This page needs the address the server printed when it started, which carries its token.
        Run <code>concinnity</code> in a project folder to open it.
      </p>
    </div>
  );
}
