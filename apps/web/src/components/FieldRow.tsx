// One setting of the tool's config, as the server declares it, with the input
// that edits it.

import { useState } from "react";
import { nextStep, standing, stepDone, withSetting, type AgentSettings, type Provider } from "../state/agent";

// The highest port.
const PORTS = 65535;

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
  const { kind } = field;
  if (kind.type === "programs") {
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
      <FieldInput label={field.label} kind={kind} value={value} onChange={onChange} />
    </div>
  );
}

function FieldInput({
  label,
  kind,
  value,
  onChange,
}: {
  label: string;
  kind: Exclude<Field["kind"], { type: "programs" }>;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  // A value changed elsewhere starts its input afresh.
  const key = String(value);
  const number = { label, value: Number(value), onChange };
  switch (kind.type) {
    case "count":
      return <NumberInput key={key} {...number} min={1} max={kind.most} step={1} accepts={wholeTo(kind.most)} />;
    case "flag":
      return (
        <input
          type="checkbox"
          className="switch"
          aria-label={label}
          checked={value === true}
          onChange={(e) => onChange(e.target.checked)}
        />
      );
    case "port":
      return <NumberInput key={key} {...number} min={1} max={PORTS} step={1} accepts={wholeTo(PORTS)} />;
    case "usd":
      return <NumberInput key={key} {...number} min={0.01} step={0.5} accepts={aboveZero} />;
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
  onChange: (v: string | null) => void;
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
            onChange={(path) => onChange(withSetting(settings, provider.id, "path", path))}
          />
          {nextStep(provider) !== null && (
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

// Whether a number is whole and from 1 to `most`.
const wholeTo = (most: number) => (n: number) => Number.isInteger(n) && n >= 1 && n <= most;

const aboveZero = (n: number) => Number.isFinite(n) && n > 0;

// A number `accepts` takes, sent once the person leaves the field.
function NumberInput({
  label,
  value,
  min,
  max,
  step,
  accepts,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max?: number;
  step: number;
  accepts: (n: number) => boolean;
  onChange: (v: unknown) => void;
}) {
  const [text, setText] = useState(String(value));
  const commit = () => {
    const n = Number(text);
    if (accepts(n) && n !== value) onChange(n);
  };
  return (
    <input
      aria-label={label}
      type="number"
      min={min}
      max={max}
      step={step}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && commit()}
    />
  );
}
