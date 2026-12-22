// The setup's first step: a card for each agent program, with whether it can
// run. One that is ready is picked by pressing it. One that is not shows the
// next thing to do, with the command to copy, and looks again when asked.
// Model and effort stay at their defaults, in the settings.

import { useState } from "react";
import { setSettings } from "../api/client";
import { namedAgent, nextStep, pickedProvider, standing, tokensText, type Provider } from "../state/agent";
import { useFeed } from "../state/context";
import { readiness, readinessLabel } from "../state/setup";
import { why } from "../utils";
import type { AgentRead } from "../views/useAgentStatus";
import { SetupFoot } from "./SetupFoot";

// How long a copy button says it copied.
const COPIED_MS = 2000;

export function SetupAgent({ agents, onNext }: { agents: AgentRead; onNext: () => void }) {
  const { state, know } = useFeed();
  const [failed, setFailed] = useState<string | null>(null);
  const named = namedAgent(state.settings);
  const picked = pickedProvider(agents.status, named);
  const ready = picked !== null && readiness(picked) === "ready";
  const limit = state.settings?.agent_token_limit;

  const choose = async (id: string) => {
    setFailed(null);
    try {
      await know(() => setSettings({ agent: id }));
      return true;
    } catch (e) {
      setFailed(why(e));
      return false;
    }
  };
  // Going on keeps the one shown as picked, which until then is only the
  // first one ready.
  const go = async () => {
    if (!picked || picked.id === named || (await choose(picked.id))) onNext();
  };

  return (
    <>
      <div className="setup-body">
        <h2 tabIndex={-1}>Choose your AI helper</h2>
        <p className="muted">
          You describe what you want, and an AI helper on this computer builds it. Pick the one you use.
        </p>
        <div className="setup-agents">
          {(agents.status?.providers ?? []).map((provider) =>
            readiness(provider) === "ready" ? (
              <button
                key={provider.id}
                type="button"
                className={`setup-agent${provider.id === picked?.id ? " is-picked" : ""}`}
                aria-pressed={provider.id === picked?.id}
                onClick={() => void choose(provider.id)}
              >
                <AgentName provider={provider} />
                <span className="muted">{standing(provider)}</span>
              </button>
            ) : (
              <div key={provider.id} className="setup-agent">
                <AgentName provider={provider} />
                <ToDo provider={provider} agents={agents} />
              </div>
            ),
          )}
        </div>
        {failed && <p className="notice notice-error">{failed}</p>}
        {agents.failed && <p className="notice notice-error">{agents.failed}</p>}
        {typeof limit === "number" && (
          <p className="muted setup-note">
            A prompt may use up to {tokensText(limit)}. You can change that in Settings.
          </p>
        )}
      </div>
      <SetupFoot>
        <button type="button" className="setup-quiet" onClick={onNext}>
          Skip this step
        </button>
        <button type="button" className="button-accent" disabled={!ready} onClick={() => void go()}>
          Continue
        </button>
      </SetupFoot>
    </>
  );
}

function AgentName({ provider }: { provider: Provider }) {
  const state = readiness(provider);
  return (
    <span className="setup-agent-name">
      {provider.name}
      <span className={state === "ready" ? "chip chip-accent" : "chip"}>{readinessLabel(state)}</span>
    </span>
  );
}

// What to do next for a program that cannot run yet.
function ToDo({ provider, agents }: { provider: Provider; agents: AgentRead }) {
  const next = nextStep(provider);
  return (
    <>
      {next ? (
        <>
          <span className="muted">{next.title}. Run this in a terminal:</span>
          <Command text={next.how} />
        </>
      ) : (
        provider.login?.state === "unknown" && <span className="muted">{provider.login.why}</span>
      )}
      <button type="button" className="setup-recheck" disabled={agents.checking} onClick={agents.recheck}>
        {agents.checking ? "Checking..." : "Check again"}
      </button>
    </>
  );
}

// A command to run, with a button that copies it.
function Command({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), COPIED_MS);
    } catch {
      // A page that may not write the clipboard leaves the text to select.
    }
  };
  return (
    <span className="setup-command">
      <code>{text}</code>
      <button type="button" onClick={() => void copy()}>
        {copied ? "Copied" : "Copy"}
      </button>
      {/* Said when it copies, and not when the button reads Copy again. */}
      <span className="sr-only" role="status">
        {copied && "Copied"}
      </span>
    </span>
  );
}
