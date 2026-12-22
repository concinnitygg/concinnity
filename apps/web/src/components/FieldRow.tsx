// One of the tool's settings, as the server declares it, with the input that
// edits it.

import { useState } from "react";
import { nextStep, standing, stepDone, withSetting, type AgentSettings, type Provider } from "../state/agent";
import type { Field, Standing } from "../state/settings";

// The highest port, and the most a limit can be.
const PORTS = 65535;
const MOST = 2 ** 32 - 1;

export function FieldRow({
  field,
  value,
  standing,
  note,
  providers,
  onRecheck,
  onChange,
  onReset,
}: {
  field: Field;
  value: unknown;
  // Whether the form's scope may set it, and whether it does.
  standing: Standing;
  // What else to say of its value.
  note: string | null;
  // The agent programs the server knows, for a field of them, and how to
  // look for them again.
  providers: Provider[];
  onRecheck?: () => void;
  onChange: (value: unknown) => void;
  onReset: () => void;
}) {
  const { kind } = field;
  const disabled = standing === "user-only";
  const text = (
    <div className="field-text">
      <div className="field-label">
        {field.label}
        {standing === "overridden" && (
          <>
            <span className="chip chip-accent">Set for this project</span>
            <button type="button" className="field-reset" aria-label={`Reset ${field.label}`} onClick={onReset}>
              Reset
            </button>
          </>
        )}
        {disabled && <span className="chip chip-off">Applies to all projects</span>}
      </div>
      <div className="muted">
        <Prose text={field.description} />
        {!field.live && " Takes effect when the server next starts."}
      </div>
      {note && <div className="field-note">{note}</div>}
    </div>
  );
  const className = disabled ? "field is-disabled" : "field";
  if (kind.type === "programs") {
    return (
      <div className={`${className} field-programs`}>
        {text}
        <Programs label={field.label} value={value} providers={providers} disabled={disabled} onChange={onChange} />
        {providers.length > 0 && onRecheck && (
          <button type="button" className="programs-recheck" onClick={onRecheck}>
            Check again
          </button>
        )}
      </div>
    );
  }
  return (
    <div className={className}>
      {text}
      <FieldInput field={field} value={value} disabled={disabled} onChange={onChange} />
    </div>
  );
}

// `text` with what it has in backquotes as code.
function Prose({ text }: { text: string }) {
  return text.split("`").map((part, i) => (i % 2 === 1 ? <code key={i}>{part}</code> : part));
}

function FieldInput({
  field,
  value,
  disabled,
  onChange,
}: {
  field: Field;
  value: unknown;
  disabled: boolean;
  onChange: (value: unknown) => void;
}) {
  const { kind, label, unset } = field;
  // A value changed elsewhere starts its input afresh.
  const key = String(value);
  const number = { label, disabled, value: typeof value === "number" ? value : null, onChange };
  switch (kind.type) {
    case "count":
      return <NumberInput key={key} {...number} min={1} max={kind.most} step={1} accepts={wholeTo(kind.most)} />;
    case "flag":
      return (
        <input
          type="checkbox"
          className="switch"
          aria-label={label}
          disabled={disabled}
          checked={value === true}
          onChange={(e) => onChange(e.target.checked)}
        />
      );
    case "port":
      return <NumberInput key={key} {...number} min={1} max={PORTS} step={1} accepts={wholeTo(PORTS)} />;
    case "tokens":
      return (
        <span className="field-limit">
          <NumberInput key={key} {...number} min={1} max={MOST} step={1} accepts={wholeTo(MOST)} />
          tokens
        </span>
      );
    case "limit":
      return (
        <span className="field-limit">
          At most
          <NumberInput key={key} {...number} min={1} max={MOST} step={1} unset={unset} accepts={wholeTo(MOST)} />
          {kind.unit}
        </span>
      );
    case "choice":
    case "switch": {
      const options =
        kind.type === "choice"
          ? kind.options
          : [
              { value: "true", label: "On" },
              { value: "false", label: "Off" },
            ];
      const chosen = (text: string) => (text === "" ? null : kind.type === "switch" ? text === "true" : text);
      return (
        <select
          aria-label={label}
          disabled={disabled}
          value={value === null || value === undefined ? "" : String(value)}
          onChange={(e) => onChange(chosen(e.target.value))}
        >
          {unset && <option value="">{unset}</option>}
          {options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      );
    }
    case "folder":
    case "folder_name":
      return (
        <TextInput
          key={key}
          label={label}
          disabled={disabled}
          value={typeof value === "string" ? value : ""}
          placeholder={unset}
          onChange={onChange}
        />
      );
    case "programs":
      return null;
  }
}

// A line of text, sent once the person leaves the field; empty clears it.
function TextInput({
  label,
  value,
  placeholder,
  disabled,
  onChange,
}: {
  label: string;
  value: string;
  placeholder: string;
  disabled: boolean;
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
      disabled={disabled}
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
  disabled,
  onChange,
}: {
  label: string;
  value: unknown;
  providers: Provider[];
  disabled: boolean;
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
            disabled={disabled}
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

// A number `accepts` takes, sent once the person leaves the field. One that may
// be `unset` shows what that means, and clearing it unsets it.
function NumberInput({
  label,
  value,
  min,
  max,
  step,
  unset,
  disabled,
  accepts,
  onChange,
}: {
  label: string;
  value: number | null;
  min: number;
  max?: number;
  step: number;
  unset?: string;
  disabled: boolean;
  accepts: (n: number) => boolean;
  onChange: (v: unknown) => void;
}) {
  const kept = value === null ? "" : String(value);
  const [text, setText] = useState(kept);
  const commit = () => {
    const next = text.trim();
    if (next === "" && unset) {
      if (value !== null) onChange(null);
    } else if (next !== "" && accepts(Number(next))) {
      if (Number(next) !== value) onChange(Number(next));
    } else {
      setText(kept);
    }
  };
  return (
    <input
      aria-label={label}
      type="number"
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      placeholder={unset}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && commit()}
    />
  );
}
