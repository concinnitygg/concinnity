// One of the tool's settings, as the server declares it, with the input that
// edits it.

import type { Provider } from "../state/agent";
import type { Field, Standing } from "../state/settings";
import { NumberInput, Programs, TextInput } from "./FieldInputs";

// The highest port, which is the most days too, and the most a limit can be.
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
        <Programs value={value} providers={providers} disabled={disabled} onChange={onChange} />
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
      return <NumberInput key={key} {...number} most={kind.most} />;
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
      return <NumberInput key={key} {...number} most={PORTS} />;
    case "days":
      return (
        <span className="field-limit">
          <NumberInput key={key} {...number} least={0} most={PORTS} />
          days
        </span>
      );
    case "limit":
      return (
        <span className="field-limit">
          At most
          <NumberInput key={key} {...number} most={MOST} unset={unset} />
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
