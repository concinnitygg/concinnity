// The tool's settings in a dialog, edited from the form the server declares: for
// all projects or for one, a category at a time from the list beside it. The
// page adds two tabs of its own: Folders, for the list of project folders, and
// This computer, for the machine the server runs on and how the server is
// doing. Under the list, a button runs the first-run setup again.

import { useState } from "react";
import { FieldRow } from "../components/FieldRow";
import { FoldersTab } from "../components/FoldersTab";
import { HostPanel } from "../components/HostPanel";
import { Modal } from "../components/Modal";
import { StorageSection } from "../components/StorageSection";
import { TabIcon } from "../components/TabIcon";
import { VendorSection } from "../components/VendorSection";
import type { HostRead } from "../host/useHost";
import type { Provider } from "../state/agent";
import { useFeed } from "../state/context";
import type { Folder } from "../state/folders";
import {
  ALL_PROJECTS,
  COMPUTER,
  FOLDERS_TAB,
  OWN_TABS,
  heldNote,
  sectionsOf,
  standingOf,
  type Field,
  type Tab,
} from "../state/settings";
import type { AgentRead } from "./useAgentStatus";
import { useSettings } from "./useSettings";

const NO_TABS: Tab[] = [];
const NO_PROVIDERS: Provider[] = [];

// `tab` is the tab the address names, if it does, and `onTab` goes to another.
// `agents` is the page's read of the agent programs, and `machine` of the computer.
export function SettingsView({
  tab: asks,
  agents,
  machine,
  onTab,
  onClose,
  onSetup,
}: {
  tab: string | null;
  agents: AgentRead;
  machine: HostRead;
  onTab: (id: string) => void;
  onClose: () => void;
  // Close the settings and open the setup.
  onSetup: () => void;
}) {
  const { state } = useFeed();
  const folders = state.projects ?? [];
  const [asked, setAsked] = useState(ALL_PROJECTS);
  const scope = folders.some((folder) => folder.path === asked) ? asked : ALL_PROJECTS;
  const { described, failed, change, reset } = useSettings(scope);
  // The server's tabs, kept while another scope is read, so they stay where
  // they are. The page's own are there before the server answers, and when it
  // does not.
  const [served, setServed] = useState(NO_TABS);
  if (described && served === NO_TABS) setServed(described.tabs);
  const tabs = [...served, ...OWN_TABS];
  // The first in place of one there is not, once the server's are read.
  const found = served === NO_TABS || tabs.some(({ id }) => id === asks);
  const tab = (found ? asks : null) ?? served[0]?.id ?? null;
  const form = !OWN_TABS.some(({ id }) => id === tab);
  const providers = agents.status?.providers ?? NO_PROVIDERS;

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
        onRecheck={agents.recheck}
        onChange={(v) => change(field.name, v)}
        onReset={() => reset(field.name)}
      />
    ));
  const sections = described && tab ? sectionsOf(described.fields, tab) : [];

  return (
    <Modal title="Settings" onClose={onClose}>
      <div className="settings-side">
        <h1>Settings</h1>
        <Tabs tabs={tabs} tab={tab} onTab={onTab} />
        <button type="button" className="settings-setup" onClick={onSetup}>
          <TabIcon tab="setup" />
          Run setup again
        </button>
      </div>
      <div className="settings-main">
        <header className="settings-head">
          <h2>{tabs.find(({ id }) => id === tab)?.title}</h2>
          {form && <ScopePicker scope={scope} folders={folders} path={described?.path ?? null} shown={described?.shown ?? null} onScope={setAsked} />}
        </header>
        {form && failed && <p className="notice notice-error">{failed}</p>}
        {form && described?.ignored && <p className="notice notice-warn">{described.ignored}</p>}
        <div key={tab} className="tab-panel" role="tabpanel" id="settings-panel" aria-labelledby={tab ? tabId(tab) : undefined}>
          {tab === "apps" && (
            <p className="muted">These apply to apps you run from here. Exported apps don't read them.</p>
          )}
          {tab === FOLDERS_TAB.id ? (
            <FoldersTab />
          ) : tab === COMPUTER.id ? (
            <div className="card">
              <HostPanel machine={machine} />
            </div>
          ) : tab === "tools" ? (
            <VendorSection>{sections.map((section) => rows(section.fields))}</VendorSection>
          ) : tab === "storage" ? (
            <StorageSection>{sections.map((section) => rows(section.fields))}</StorageSection>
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
  shown,
  onScope,
}: {
  scope: string;
  folders: Folder[];
  path: string | null;
  shown: string | null;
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
          {shown ?? path}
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
