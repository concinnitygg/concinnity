// The inputs that edit a setting: a line of text, a whole number, and the paths
// of the agent programs.

import { useState } from "react";
import { nextStep, standing, withSetting, type AgentSettings, type Provider } from "../state/agent";
import { numberLeft } from "../state/settings";

// A line of text, sent once the person leaves the field; empty clears it.
export function TextInput({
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
// in; an empty path looks for it on its own.
export function Programs({
  value,
  providers,
  disabled,
  onChange,
}: {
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
          <span className={`program-standing ${nextStep(provider) === null ? "is-ready" : "muted"}`}>
            {standing(provider)}
          </span>
          <label className="program-path">
            <span>Executable path</span>
            <TextInput
              key={settings[provider.id]?.path ?? ""}
              label={`Executable path: ${provider.name}`}
              value={settings[provider.id]?.path ?? ""}
              placeholder={provider.id}
              disabled={disabled}
              onChange={(path) => onChange(withSetting(settings, provider.id, "path", path))}
            />
          </label>
        </div>
      ))}
    </div>
  );
}

// A whole number from 1 to `most`, sent once the person leaves the field. One
// typed outside that range is sent as the nearest in it. One that may be
// `unset` shows what that means, and clearing it unsets it.
export function NumberInput({
  label,
  value,
  least = 1,
  most,
  unset,
  disabled,
  onChange,
}: {
  label: string;
  value: number | null;
  least?: number;
  most: number;
  unset?: string;
  disabled: boolean;
  onChange: (v: unknown) => void;
}) {
  const kept = value === null ? "" : String(value);
  const [text, setText] = useState(kept);
  const commit = (input: HTMLInputElement) => {
    const bad = input.validity.badInput;
    const next = numberLeft(text, { bad, had: value, least, most, clears: Boolean(unset) });
    // What is no number is not in `text`, so only the input itself lets go of it.
    if (bad) input.value = "";
    setText(next === null ? "" : String(next));
    if (next !== value) onChange(next);
  };
  return (
    <input
      aria-label={label}
      type="number"
      min={least}
      max={most}
      step={1}
      disabled={disabled}
      placeholder={unset}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={(e) => commit(e.currentTarget)}
      onKeyDown={(e) => e.key === "Enter" && commit(e.currentTarget)}
    />
  );
}
