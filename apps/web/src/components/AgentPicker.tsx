// What the prompt runs, picked by the prompt bar: the agent program, its
// model and how hard it thinks. Each program offers its own models and
// efforts, beside its own default; another model can be named.

import { useState } from "react";
import { standing, type Provider } from "../state/agent";
import type { Pick } from "../views/useAgent";

// The option that asks for a model by name.
const OTHER = "\u0000other";

export function AgentPicker({ pick }: { pick: Pick }) {
  const { provider } = pick;
  if (!provider) return null;
  return (
    <>
      {pick.providers.length > 1 && (
        <select
          className="promptbar-folder"
          aria-label="Agent"
          value={provider.id}
          onChange={(e) => pick.setProvider(e.target.value)}
        >
          {pick.providers.map((p) => (
            <option key={p.id} value={p.id} title={standing(p)}>
              {p.name}
            </option>
          ))}
        </select>
      )}
      <ModelPicker key={provider.id} provider={provider} model={pick.model} onModel={pick.setModel} />
      {provider.efforts.length > 0 && (
        <select
          className="promptbar-folder"
          aria-label="Effort"
          value={pick.effort ?? ""}
          onChange={(e) => pick.setEffort(e.target.value || null)}
        >
          <option value="">Default effort</option>
          {provider.efforts.map((effort) => (
            <option key={effort} value={effort}>
              {effort} effort
            </option>
          ))}
        </select>
      )}
    </>
  );
}

// The model: the program's default, one it offers, or one named.
function ModelPicker({
  provider,
  model,
  onModel,
}: {
  provider: Provider;
  model: string | null;
  onModel: (model: string | null) => void;
}) {
  const [naming, setNaming] = useState(false);
  const [text, setText] = useState(model ?? "");
  if (naming) {
    const commit = () => {
      setNaming(false);
      onModel(text.trim() || null);
    };
    return (
      <input
        className="promptbar-folder promptbar-model"
        aria-label="Model"
        placeholder={`A ${provider.name} model`}
        autoFocus
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") commit();
          if (e.key === "Escape") setNaming(false);
        }}
      />
    );
  }
  const offered = model && !provider.models.includes(model) ? [...provider.models, model] : provider.models;
  return (
    <select
      className="promptbar-folder"
      aria-label="Model"
      value={model ?? ""}
      onChange={(e) => {
        if (e.target.value === OTHER) {
          setText(model ?? "");
          setNaming(true);
        } else {
          onModel(e.target.value || null);
        }
      }}
    >
      <option value="">Default model</option>
      {offered.map((m) => (
        <option key={m} value={m}>
          {m}
        </option>
      ))}
      <option value={OTHER}>Other model...</option>
    </select>
  );
}
