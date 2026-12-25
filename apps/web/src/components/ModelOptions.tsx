// How the picked model runs: a row for each option it takes, its effort, its
// speed and whether it thinks.

import type { Provider } from "../state/agent";
import { STANDARD, effortsOf, levelName, modelNamed, speedsOf, switchesThinking, type Choice, type Level } from "../state/models";
import type { SetOption } from "../views/useAgent";

const DEFAULT = "";

export function ModelOptions({
  provider,
  choice,
  onSet,
}: {
  provider: Provider;
  choice: Choice;
  onSet: SetOption;
}) {
  const model = modelNamed(provider, choice.model);
  const efforts = effortsOf(provider, choice.model);
  const own = model?.effort;
  const usual = own ? (efforts.find((e) => e.id === own) ?? { id: own, name: null, about: null }) : null;
  const speeds = speedsOf(provider, choice);
  const switches = switchesThinking(provider, choice);
  if (efforts.length === 0 && speeds.length === 0 && !switches) return null;
  return (
    <div className="agent-menu-options">
      {efforts.length > 0 && (
        <Option
          label="Effort"
          levels={[
            { id: DEFAULT, name: "Default", about: usual ? `${levelName(usual)}, unless you pick another` : null },
            ...efforts,
          ]}
          value={choice.effort ?? DEFAULT}
          onPick={(id) => onSet("effort", id || null)}
        />
      )}
      {speeds.length > 0 && (
        <Option
          label="Speed"
          levels={[STANDARD, ...speeds]}
          value={choice.speed ?? model?.speed ?? STANDARD.id}
          onPick={(id) => onSet("speed", id)}
        />
      )}
      {switches && (
        <Option
          label="Thinking"
          levels={[
            { id: "on", name: null, about: null },
            { id: "off", name: null, about: "Answers without thinking first" },
          ]}
          value={choice.thinking === false ? "off" : "on"}
          onPick={(id) => onSet("thinking", id === "on")}
        />
      )}
    </div>
  );
}

function Option({
  label,
  levels,
  value,
  onPick,
}: {
  label: string;
  levels: Level[];
  value: string;
  onPick: (id: string) => void;
}) {
  const about = levels.find((level) => level.id === value)?.about;
  return (
    <div className="agent-menu-option">
      <span className="agent-menu-label">{label}</span>
      <div className="agent-menu-levels" role="radiogroup" aria-label={label}>
        {levels.map((level) => (
          <button
            key={level.id}
            type="button"
            role="radio"
            aria-checked={level.id === value}
            className={`agent-menu-level${level.id === value ? " is-picked" : ""}`}
            title={level.about ?? undefined}
            onClick={() => onPick(level.id)}
          >
            {levelName(level)}
          </button>
        ))}
      </div>
      {about && <span className="agent-menu-note">{about}</span>}
    </div>
  );
}
