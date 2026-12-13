// The tool's config, kept in its file and edited from the form the server
// declares.

import { useState } from "react";
import { rpc } from "../api/client";
import { useRpc } from "../api/useRpc";
import { useFeed } from "../state/context";
import { why } from "../utils";

// One setting, as the server declares it.
interface Field {
  name: string;
  label: string;
  description: string;
  kind: { type: "flag" } | { type: "port" };
  // Whether a running server takes a change at once.
  live: boolean;
}

interface Described {
  fields: Field[];
  values: Record<string, unknown>;
}

export function SettingsView() {
  const { state, know } = useFeed();
  const described = useRpc<Described>("config/get");
  const [failed, setFailed] = useState<string | null>(null);
  const values = state.config ?? described.data?.values ?? {};

  const change = async (name: string, value: unknown) => {
    setFailed(null);
    try {
      await know(async () => {
        const changed = await rpc<Pick<Described, "values">>("config/set", { values: { [name]: value } });
        return { config: changed.values };
      });
    } catch (e) {
      setFailed(why(e));
    }
  };

  return (
    <main className="page">
      <header className="page-head">
        <h1>Settings</h1>
      </header>
      {described.error && <p className="notice notice-error">{described.error}</p>}
      {failed && <p className="notice notice-error">{failed}</p>}
      <section className="card form">
        {described.data?.fields.map((field) => (
          <div key={field.name} className="field">
            <div className="field-text">
              <div className="field-label">{field.label}</div>
              <div className="muted">
                {field.description}
                {!field.live && " Takes effect when the server next starts."}
              </div>
            </div>
            <FieldInput field={field} value={values[field.name]} onChange={(v) => void change(field.name, v)} />
          </div>
        ))}
      </section>
    </main>
  );
}

function FieldInput({
  field,
  value,
  onChange,
}: {
  field: Field;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  switch (field.kind.type) {
    case "flag":
      return (
        <input
          type="checkbox"
          className="switch"
          aria-label={field.label}
          checked={value === true}
          onChange={(e) => onChange(e.target.checked)}
        />
      );
    case "port":
      return <PortInput key={String(value)} label={field.label} value={Number(value)} onChange={onChange} />;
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
