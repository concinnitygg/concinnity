// The first-run setup, which holds what is the person's own and not a
// project's: its steps, which of them are still to do, on the first of which
// it opens by itself, and how each agent program stands in the first. One
// agent program that can run a prompt is enough: another that is missing is
// no step to do. Where apps are kept is a project's matter, which the home
// page sees to.

import type { AgentStatus, Provider } from "./agent";
import type { Folder } from "./folders";

// The steps, in order: the agent program a prompt runs, and the shader
// compiler an export needs, which is optional.
export type Step = "agent" | "tools";

export const STEPS: Step[] = ["agent", "tools"];

// The component the last step offers, as `vendor-list` names it.
export const SHADER_TOOL = "dxc";

// Whether the person asked never to be shown the setup unasked: it then
// neither opens by itself nor is said to be unfinished.
export function setupHidden(settings: Record<string, unknown> | null): boolean {
  return settings?.setup_hidden === true;
}

// Whether a program can run a prompt, and if not, what it lacks.
export type Readiness = "ready" | "signed-out" | "missing" | "unreadable";

export function readiness(provider: Provider): Readiness {
  if (!provider.found) return "missing";
  if (provider.login?.state === "out") return "signed-out";
  if (provider.login?.state === "unknown") return "unreadable";
  return "ready";
}

const READINESS: Record<Readiness, string> = {
  ready: "Ready",
  "signed-out": "Not signed in",
  missing: "Not installed",
  unreadable: "Sign-in not known",
};

export function readinessLabel(state: Readiness): string {
  return READINESS[state];
}

// The folder apps are kept in, when it is fit for them: the open one, unless
// the server started in it and says why it is `unfit`.
export function appsFolder(open: Folder | null, unfit: string | null): Folder | null {
  return open && !(open.started && unfit) ? open : null;
}

// The steps still to do before a prompt can run, in order. The last step is
// optional, so it is never one of them. Any agent program that can run a
// prompt will do for the first: the prompt bar picks among them.
export function unfinished(status: AgentStatus | null): Step[] {
  return status?.providers.some((provider) => readiness(provider) === "ready") ? [] : ["agent"];
}
