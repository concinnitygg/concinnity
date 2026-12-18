// One setting of the tool's config, as the server declares it, with the input
// that edits it.

import { useState } from "react";
import { standing, stepDone, type AgentSettings, type Provider } from "../state/agent";

// One setting, as the server declares it.
export interface Field {
  name: string;
  label: string;
  description: string;
  kind:
    | { type: "flag" }
    | { type: "port" }
    | { type: "usd" }
    // A whole number from 1 to `most`.
    | { type: "count"; most: number }
    // Where each agent program is, by its id.
    | { type: "programs" };
  // Whether a running server takes a change at once.
  live: boolean;
  // Which part of the settings page shows it.
  section: "general" | "vendor" | "agent";
}

export function FieldRow({
  field,
  value,
  providers,
  onRecheck,
  onChange,
}: {
  field: Field;
  value: unknown;
  // The agent programs the server knows, for a field of them, and how to
  // look for them again.
  providers: Provider[];
  onRecheck?: () => void;
  onChange: (value: unknown) => void;
}) {
  if (field.kind.type === "programs") {
    return (
      <div className="field field-programs">
        <div className="field-text">
          <div className="field-label">{field.label}</div>
          <div className="muted">{field.description}</div>
        </div>
        <Programs label={field.label} value={value} providers={providers} onChange={onChange} />
        {providers.length > 0 && onRecheck && (
          <button type="button" className="programs-recheck" onClick={onRecheck}>
            Check again
          </button>
        )}
      </div>
    );
  }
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
    case "programs":
      return null;
    case "count":
      return (
        <CountInput
          key={String(value)}
          label={field.label}
          value={Number(value)}
          most={field.kind.most}
          onChange={onChange}
        />
      );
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
    case "usd":
      return <UsdInput key={String(value)} label={field.label} value={Number(value)} onChange={onChange} />;
  }
}

// A line of text, sent once the person leaves the field; empty clears it.
function TextInput({
  label,
  value,
  placeholder,
  onChange,
}: {
  label: string;
  value: string;
  placeholder: string;
  onChange: (v: unknown) => void;
}) {
  const [text, setText] = useState(value);
  const commit = () => {
    const next = text.trim();
    if (next !== value) onChange(next === "" ? null : next);
  };
  return (
    <input
      aria-label={label}
      className="field-line"
      placeholder={placeholder}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && commit()}
    />
  );
}

// Each agent program's path, a line each with whether it was found and signed
// in, and the steps to set it up until it can run; an empty path looks for it
// on its own.
function Programs({
  label,
  value,
  providers,
  onChange,
}: {
  label: string;
  value: unknown;
  providers: Provider[];
  onChange: (value: unknown) => void;
}) {
  const settings = (value ?? {}) as Record<string, AgentSettings>;
  const change = (id: string, path: unknown) => {
    const next: AgentSettings = { ...settings[id] };
    if (typeof path === "string") next.path = path;
    else delete next.path;
    onChange({ ...settings, [id]: next });
  };
  return (
    <div className="programs">
      {providers.map((provider) => (
        <div key={provider.id} className="program">
          <span className="program-name">{provider.name}</span>
          <span className="muted program-standing">{standing(provider)}</span>
          <TextInput
            key={settings[provider.id]?.path ?? ""}
            label={`${label}: ${provider.name}`}
            value={settings[provider.id]?.path ?? ""}
            placeholder="Found on its own"
            onChange={(path) => change(provider.id, path)}
          />
          {provider.setup.some((step) => !stepDone(provider, step)) && (
            <ol className="program-setup">
              {provider.setup.map((step) => (
                <li key={step.title} className={stepDone(provider, step) ? "done" : undefined}>
                  <span>{step.title}</span>
                  <code>{step.how}</code>
                </li>
              ))}
            </ol>
          )}
        </div>
      ))}
    </div>
  );
}

// A whole number from 1 to `most`, sent once the person leaves the field.
function CountInput({
  label,
  value,
  most,
  onChange,
}: {
  label: string;
  value: number;
  most: number;
  onChange: (v: unknown) => void;
}) {
  const [text, setText] = useState(String(value));
  const commit = () => {
    const n = Number(text);
    if (Number.isInteger(n) && n >= 1 && n <= most && n !== value) onChange(n);
  };
  return (
    <input
      aria-label={label}
      type="number"
      min={1}
      max={most}
      step={1}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && commit()}
    />
  );
}

// An amount in US dollars, sent once the person leaves the field.
function UsdInput({ label, value, onChange }: { label: string; value: number; onChange: (v: unknown) => void }) {
  const [text, setText] = useState(String(value));
  const commit = () => {
    const usd = Number(text);
    if (Number.isFinite(usd) && usd > 0 && usd !== value) onChange(usd);
  };
  return (
    <input
      aria-label={label}
      type="number"
      min={0.01}
      step={0.5}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && commit()}
    />
  );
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
