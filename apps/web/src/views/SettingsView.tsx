// The tool's settings in a dialog, edited from the form the server declares: for
// all projects or for one, a category at a time from the list beside it. The
// page adds a Folders tab of its own, for the list of project folders.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { FieldRow } from "../components/FieldRow";
import { FoldersTab } from "../components/FoldersTab";
import { Modal } from "../components/Modal";
import { TabIcon } from "../components/TabIcon";
import { VendorSection } from "../components/VendorSection";
import { pathsKey, type AgentStatus, type ProgramSettings, type Provider } from "../state/agent";
import { useFeed } from "../state/context";
import type { Folder } from "../state/folders";
import { ALL_PROJECTS, heldNote, sectionsOf, standingOf, type Field, type Tab } from "../state/settings";
import { useSettings } from "./useSettings";

const NO_TABS: Tab[] = [];

// The page's own tab, after the server's.
const FOLDERS: Tab = { id: "folders", title: "Folders" };

// `tab` is the tab to open on, as the address names it.
export function SettingsView({ tab: opening, onClose }: { tab: string | null; onClose: () => void }) {
  const { state } = useFeed();
  const folders = state.projects ?? [];
  const [asked, setAsked] = useState(ALL_PROJECTS);
  const scope = folders.some((folder) => folder.path === asked) ? asked : ALL_PROJECTS;
  const { described, failed, change, reset } = useSettings(scope);
  // Kept while another scope is read, so the tabs stay where they are.
  const [tabs, setTabs] = useState(NO_TABS);
  if (described && tabs === NO_TABS) setTabs([...described.tabs, FOLDERS]);
  const [picked, setPicked] = useState<string | null>(opening);
  // Asked for by the address again while open.
  const [opened, setOpened] = useState(opening);
  if (opening !== opened) {
    setOpened(opening);
    if (opening) setPicked(opening);
  }
  const tab = picked ?? tabs[0]?.id ?? null;
  const [providers, recheck] = usePrograms((state.settings?.agents ?? {}) as ProgramSettings);

  const rows = (fields: Field[]) =>
    described &&
    fields.map((field) => (
      <FieldRow
        // A row belongs to its scope, so what was typed for one never reaches
        // another.
        key={`${scope} ${field.name}`}
        field={field}
        // A limit held back shows what the project asks for, and the note what
        // it gets.
        value={field.name in described.held ? described.held[field.name] : described.values[field.name]}
        note={heldNote(described, field.name)}
        standing={standingOf(field, scope, described.overridden)}
        providers={providers}
        onRecheck={recheck}
        onChange={(v) => change(field.name, v)}
        onReset={() => reset(field.name)}
      />
    ));
  const sections = described && tab ? sectionsOf(described.fields, tab) : [];

  return (
    <Modal title="Settings" onClose={onClose}>
      <div className="settings-side">
        <h1>Settings</h1>
        <Tabs tabs={tabs} tab={tab} onTab={setPicked} />
      </div>
      <div className="settings-main">
        <header className="settings-head">
          <h2>{tabs.find(({ id }) => id === tab)?.title}</h2>
          {tab !== FOLDERS.id && (
            <ScopePicker scope={scope} folders={folders} path={described?.path ?? null} onScope={setAsked} />
          )}
        </header>
        {tab !== FOLDERS.id && failed && <p className="notice notice-error">{failed}</p>}
        {tab !== FOLDERS.id && described?.ignored && <p className="notice notice-warn">{described.ignored}</p>}
        <div key={tab} className="tab-panel" role="tabpanel" id="settings-panel" aria-labelledby={tab ? tabId(tab) : undefined}>
          {tab === "apps" && (
            <p className="muted">These apply to apps you run from here. Exported apps don't read them.</p>
          )}
          {tab === FOLDERS.id ? (
            <FoldersTab />
          ) : tab === "tools" ? (
            <VendorSection>{sections.map((section) => rows(section.fields))}</VendorSection>
          ) : (
            sections.map((section) => (
              <section key={section.heading ?? ""} className="card form" aria-label={section.heading ?? undefined}>
                {section.heading && (
                  <div className="form-head">
                    <h3 className="form-heading">{section.heading}</h3>
                    <p className="muted">{section.note}</p>
                  </div>
                )}
                {rows(section.fields)}
              </section>
            ))
          )}
        </div>
      </div>
    </Modal>
  );
}

// Which projects the settings shown apply to, and the file they are kept in.
function ScopePicker({
  scope,
  folders,
  path,
  onScope,
}: {
  scope: string;
  folders: Folder[];
  path: string | null;
  onScope: (scope: string) => void;
}) {
  // A folder is named whole when another has the same name.
  const label = (folder: Folder) =>
    folders.filter((other) => other.name === folder.name).length > 1 ? folder.path : folder.name;
  return (
    <div className="scope">
      <label htmlFor="settings-scope">These settings apply to:</label>
      <select id="settings-scope" value={scope} onChange={(e) => onScope(e.target.value)}>
        <option value={ALL_PROJECTS}>All projects</option>
        {folders.map((folder) => (
          <option key={folder.id} value={folder.path} title={folder.path}>
            {label(folder)}
          </option>
        ))}
      </select>
      {path && (
        <code className="scope-path" title={path}>
          {path}
        </code>
      )}
    </div>
  );
}

const tabId = (id: string) => `settings-tab-${id}`;

function Tabs({ tabs, tab, onTab }: { tabs: Tab[]; tab: string | null; onTab: (id: string) => void }) {
  // The arrow keys move between tabs, as in any tab list.
  const move = (by: number) => {
    const at = tabs.findIndex(({ id }) => id === tab);
    const next = tabs[(at + by + tabs.length) % tabs.length];
    if (!next) return;
    onTab(next.id);
    document.getElementById(tabId(next.id))?.focus();
  };
  return (
    <div
      className="tabs"
      role="tablist"
      aria-label="Settings"
      aria-orientation="vertical"
      onKeyDown={(e) => {
        if (e.key === "ArrowDown" || e.key === "ArrowRight") move(1);
        if (e.key === "ArrowUp" || e.key === "ArrowLeft") move(-1);
      }}
    >
      {tabs.map(({ id, title }) => (
        <button
          key={id}
          id={tabId(id)}
          type="button"
          role="tab"
          className="tab"
          aria-selected={id === tab}
          aria-controls="settings-panel"
          tabIndex={id === tab ? 0 : -1}
          onClick={() => onTab(id)}
        >
          <TabIcon tab={id} />
          {title}
        </button>
      ))}
    </div>
  );
}

// The agent programs the server knows, read again when a path changes, as a
// program may then be found where it was not, and when the person asks, as
// after installing one or signing in.
function usePrograms(settings: ProgramSettings): [Provider[], () => void] {
  const [providers, setProviders] = useState<Provider[]>([]);
  const [asked, setAsked] = useState(0);
  const paths = pathsKey(settings);
  useEffect(() => {
    let current = true;
    rpc<AgentStatus>("agent/status", {}).then(
      (status) => current && setProviders(status.providers),
      () => current && setProviders([]),
    );
    return () => {
      current = false;
    };
  }, [paths, asked]);
  return [providers, () => setAsked((n) => n + 1)];
}
