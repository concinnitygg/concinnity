// One setting of the tool's config, as the server declares it, with the input
// that edits it.

import { useState } from "react";

// One setting, as the server declares it.
export interface Field {
  name: string;
  label: string;
  description: string;
  kind: { type: "flag" } | { type: "port" };
  // Whether a running server takes a change at once.
  live: boolean;
  // Which part of the settings page shows it.
  section: "general" | "vendor";
}

export function FieldRow({
  field,
  value,
  onChange,
}: {
  field: Field;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  return (
    <div className="field">
      <div className="field-text">
        <div className="field-label">{field.label}</div>
        <div className="muted">
          {field.description}
          {!field.live && " Takes effect when the server next starts."}
        </div>
      </div>
      <FieldInput field={field} value={value} onChange={onChange} />
    </div>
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
