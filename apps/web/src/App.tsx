// The page: a bar with the brand, the open folder and the settings, over the
// home view. The settings have an address of their own, a tab's under it, and
// open in a dialog over the rest.

import { codeRefused, pageToken } from "./api/token";
import { RouterProvider, useRouter } from "./router";
import { FolderMenu } from "./components/FolderMenu";
import { StatusBar } from "./components/StatusBar";
import { useFeed } from "./state/context";
import { FeedProvider } from "./state/FeedProvider";
import { FolderProvider } from "./state/FolderProvider";
import { HomeView } from "./views/HomeView";
import { SettingsView } from "./views/SettingsView";
import { useTheme } from "./views/useTheme";
import "./App.css";

const SETTINGS = "/settings";

const LINKS = [{ path: SETTINGS, label: "Settings" }];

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
  useTheme();
  if (link === "unauthorized") return <Locked />;
  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-start">
          <a className="brand" href="/" aria-label="Concinnity">
            <img src="/favicon.svg" alt="" width={22} height={22} />
          </a>
          <FolderMenu />
        </div>
        <nav className="nav">
          {LINKS.map((to) => (
            <a key={to.path} href={to.path} aria-current={within(path, to.path) ? "page" : undefined}>
              {to.label}
            </a>
          ))}
        </nav>
      </header>
      <HomeView />
      <StatusBar />
      {within(path, SETTINGS) && (
        <SettingsView tab={path.slice(SETTINGS.length + 1) || null} onClose={() => navigate("/")} />
      )}
    </div>
  );
}

function within(path: string, root: string): boolean {
  return path === root || path.startsWith(`${root}/`);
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
