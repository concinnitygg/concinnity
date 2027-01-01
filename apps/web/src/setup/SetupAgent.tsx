// The setup's first step: a card for each agent program, with whether it can
// run. One that is not ready shows the next thing to do, with the command to
// copy, and looks again when asked. Every one that is ready can run a prompt:
// the prompt bar picks among them, and starts on the one the settings name,
// else the first.

import { useState } from "react";
import type { AgentRead } from "../prompt/useAgentStatus";
import { nextStep, standing, type Provider } from "../state/agent";
import { readiness, readinessLabel } from "../state/setup";
import { SetupFoot } from "./SetupFoot";

// How long a copy button says it copied.
const COPIED_MS = 2000;

export function SetupAgent({ agents, onNext }: { agents: AgentRead; onNext: () => void }) {
  const providers = agents.status?.providers ?? [];
  const ready = providers.some((provider) => readiness(provider) === "ready");

  return (
    <>
      <div className="setup-body">
        <h2 tabIndex={-1}>Set up your AI</h2>
        <p className="muted">
          Concinnity doesn&apos;t sell AI usage. It builds with the AI helpers you already have, on your own
          subscriptions. Set up one or both, and choose which to use each time you send a prompt.
        </p>
        <div className="setup-agents">
          {providers.map((provider) => (
            <div key={provider.id} className="setup-agent">
              <AgentName provider={provider} />
              {readiness(provider) === "ready" ? (
                <span className="muted">{standing(provider)}</span>
              ) : (
                <ToDo provider={provider} agents={agents} />
              )}
            </div>
          ))}
        </div>
        {agents.failed && <p className="notice notice-error">{agents.failed}</p>}
      </div>
      <SetupFoot>
        <button type="button" className="setup-quiet" onClick={onNext}>
          Skip
        </button>
        <button type="button" className="button-accent" disabled={!ready} onClick={onNext}>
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
