// The tool's config, kept in its file and edited from the form the server
// declares, and the open session's engine settings, changed through the same
// tools an agent calls.

import { useState } from "react";
import { callTool, rpc, type ToolInfo } from "../api/client";
import { useRpc } from "../api/useRpc";
import { useFeed } from "../state/context";
import { why } from "../utils";
import { choiceOf, engineControls, label, UNSET, valueOf, type Field } from "./settings";

// What `config/set` answers: the config as kept, and the folders it lists
// that cannot be opened now.
interface Changed {
  values: Record<string, unknown>;
  inactive: string[];
}

interface Described {
  path: string | null;
  fields: Field[];
  values: Record<string, unknown>;
}

export function SettingsView() {
  return (
    <div className="page">
      <ToolConfig />
      <EngineSettings />
    </div>
  );
}

function ToolConfig() {
  const { state, know } = useFeed();
  const described = useRpc<Described>("config/get");
  const [failed, setFailed] = useState<string | null>(null);
  const [inactive, setInactive] = useState<string[]>([]);
  const values = state.config ?? described.data?.values ?? {};
  // Only those the config still lists and sessions still cannot open.
  const listed = (values.projects as string[] | undefined) ?? [];
  const open = state.projects ?? [];
  const unopened = inactive.filter((folder) => listed.includes(folder) && !open.includes(folder));

  const change = async (name: string, value: unknown) => {
    setFailed(null);
    try {
      await know(async () => {
        const changed = await rpc<Changed>("config/set", { values: { [name]: value } });
        setInactive(changed.inactive);
        return { config: changed.values };
      });
    } catch (e) {
      setFailed(why(e));
    }
  };

  // Take one project out of the config as the server has it now.
  const remove = async (folder: string) => {
    setFailed(null);
    try {
      await rpc("projects/remove", { folder });
    } catch (e) {
      setFailed(why(e));
    }
  };

  return (
    <section className="card">
      <h2>Tool</h2>
      {described.data?.path && (
        <p className="muted">
          Kept in <code>{described.data.path}</code>. A flag on the command line wins over it.
        </p>
      )}
      {described.error && <p className="error">{described.error}</p>}
      <div className="form">
        {described.data?.fields.map((field) => (
          <div key={field.name} className="field">
            <div>
              <div>{field.label}</div>
              <div className="muted">
                {field.description}
                {!field.live && " Takes effect when the server next starts."}
              </div>
            </div>
            <FieldInput
              field={field}
              value={values[field.name]}
              onChange={(v) => void change(field.name, v)}
              onRemove={(folder) => void remove(folder)}
            />
          </div>
        ))}
      </div>
      {unopened.length > 0 && (
        <p className="error">Kept, but these cannot be opened now: {unopened.join(", ")}</p>
      )}
      {failed && <p className="error">{failed}</p>}
    </section>
  );
}

function FieldInput({
  field,
  value,
  onChange,
  onRemove,
}: {
  field: Field;
  value: unknown;
  onChange: (value: unknown) => void;
  onRemove: (folder: string) => void;
}) {
  const kind = field.kind;
  switch (kind.type) {
    case "flag":
      return (
        <input
          type="checkbox"
          aria-label={field.label}
          checked={value === true}
          onChange={(e) => onChange(e.target.checked)}
        />
      );
    case "maybe_flag":
    case "maybe_choice": {
      const choices = kind.type === "maybe_flag" ? ["on", "off"] : kind.choices;
      return (
        <select
          aria-label={field.label}
          value={choiceOf(value)}
          onChange={(e) => onChange(valueOf(kind, e.target.value))}
        >
          <option value={UNSET}>Default</option>
          {choices.map((choice) => (
            <option key={choice} value={choice}>
              {choice}
            </option>
          ))}
        </select>
      );
    }
    case "port":
      return <PortInput key={String(value)} label={field.label} value={Number(value)} onChange={onChange} />;
    case "folders":
      return <Folders folders={(value as string[] | undefined) ?? []} onRemove={onRemove} />;
  }
}

// A port, sent once the person leaves the field.
function PortInput({ label, value, onChange }: { label: string; value: number; onChange: (v: unknown) => void }) {
  const [text, setText] = useState(String(value));
  const commit = () => {
    const port = Number(text);
    if (Number.isInteger(port) && port > 0 && port < 65536 && port !== value) onChange(port);
  };
  return (
    <input
      aria-label={label}
      type="number"
      min={1}
      max={65535}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && commit()}
    />
  );
}

function Folders({ folders, onRemove }: { folders: string[]; onRemove: (folder: string) => void }) {
  if (folders.length === 0) {
    return <span className="muted">None; add one from the Session tab.</span>;
  }
  return (
    <ul className="folders">
      {folders.map((folder) => (
        <li key={folder}>
          <code>{folder}</code>
          <button type="button" onClick={() => onRemove(folder)}>
            Remove
          </button>
        </li>
      ))}
    </ul>
  );
}

function EngineSettings() {
  const { state } = useFeed();
  const open = state.session?.open === true;
  const listed = useRpc<{ tools: ToolInfo[] }>("tools/list");
  const [said, setSaid] = useState<string | null>(null);

  const run = async (name: string, args: Record<string, unknown>) => {
    setSaid(null);
    try {
      const reply = await callTool(name, args);
      if (!reply.ok) setSaid(reply.error ?? `${name} failed`);
    } catch (e) {
      setSaid(why(e));
    }
  };

  const controls = engineControls(listed.data?.tools ?? []);
  return (
    <section className="card">
      <h2>Engine</h2>
      <p className="muted">
        {open
          ? "Each change applies to the open session, and quality changes are kept in the project's settings."
          : "Open a session to change its settings."}
      </p>
      {listed.error && <p className="error">{listed.error}</p>}
      {said && <p className="error">{said}</p>}
      <h3>Quality</h3>
      <div className="form">
        {controls.quality.map((setting) => (
          <div key={setting} className="field">
            <div>{label(setting)}</div>
            <div className="row">
              <button type="button" disabled={!open} onClick={() => void run("quality-set", { setting, op: "prev" })}>
                Previous
              </button>
              <button type="button" disabled={!open} onClick={() => void run("quality-set", { setting, op: "next" })}>
                Next
              </button>
            </div>
          </div>
        ))}
      </div>
      <h3>View</h3>
      <div className="row">
        {controls.views.map((mode) => (
          <button key={mode} type="button" disabled={!open} onClick={() => void run("view-set", { mode })}>
            {label(mode)}
          </button>
        ))}
      </div>
      <h3>Show</h3>
      <div className="form">
        {controls.shows.map((flag) => (
          <div key={flag} className="field">
            <div>{label(flag)}</div>
            <div className="row">
              <button type="button" disabled={!open} onClick={() => void run("show-set", { flag, state: "on" })}>
                On
              </button>
              <button type="button" disabled={!open} onClick={() => void run("show-set", { flag, state: "off" })}>
                Off
              </button>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
