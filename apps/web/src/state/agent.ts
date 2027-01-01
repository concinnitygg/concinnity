// The agent programs the prompt can run, as `agent/status` reports them: whether
// each is set up, what the settings say of it, which one is picked, and why no
// prompt can be sent with it.

import type { Offers } from "./models";

// An agent program the prompt can run: what the page calls it, what it offers
// to pick, where it is, and whether it is signed in.
export interface Provider {
  id: string;
  name: string;
  // What the user does to set it up, in order; signing in is theirs, with
  // the program's own command.
  setup: SetupStep[];
  // Its models, as the program lists them; none when it could not say.
  offers: Offers;
  // The efforts a model it does not list may take, least first.
  efforts: string[];
  found: { path: string; version: string } | null;
  login: { state: "in"; method: string } | { state: "out" } | { state: "unknown"; why: string } | null;
}

// The agent programs, and the one the prompt runs unless another is picked.
export interface AgentStatus {
  providers: Provider[];
  provider: string | null;
  // How many of a prompt's tasks may run at once.
  workers?: number;
  // What is wrong with the agent settings, which keeps any prompt from
  // starting until it is fixed in Settings.
  problem?: string | null;
  // Why no prompt can run in the folder asked about, whatever runs it.
  refusal?: string | null;
}

// One step of setting an agent program up, and what shows it done.
export interface SetupStep {
  title: string;
  how: string;
  done: "found" | "signed_in";
}

// Whether `step` is done for `provider`. A sign-in that cannot be read is
// taken as done, as the program says when it is not.
function stepDone(provider: Provider, step: SetupStep): boolean {
  if (step.done === "found") return provider.found !== null;
  return provider.found !== null && provider.login?.state !== "out";
}

// The first setup step not done yet, or null once the program can run.
export function nextStep(provider: Provider): SetupStep | null {
  return provider.setup.find((step) => !stepDone(provider, step)) ?? null;
}

// One agent program's settings, as the tool's settings keep them by its id.
export interface AgentSettings {
  path?: string;
  model?: string;
  effort?: string;
  speed?: string;
  thinking?: boolean;
}

// Each program's settings, by its id.
export type ProgramSettings = Record<string, AgentSettings>;

// `settings` with program `id`'s `key` set to `value`, or cleared for its
// default when there is none.
export function withSetting<K extends keyof AgentSettings>(
  settings: ProgramSettings,
  id: string,
  key: K,
  value: AgentSettings[K] | null,
): ProgramSettings {
  const next: AgentSettings = { ...settings[id] };
  if (value === null || value === "") delete next[key];
  else next[key] = value;
  return { ...settings, [id]: next };
}

// Where each program is set to be, as one value to compare: a changed path can
// find a program where it was not.
export function pathsKey(settings: ProgramSettings): string {
  return JSON.stringify(Object.entries(settings).map(([id, s]) => [id, s.path ?? null]));
}

// Whether a program can run, in a few words.
export function standing(provider: Provider): string {
  if (!provider.found) return "Not found";
  if (provider.login?.state === "out") return "Not signed in";
  return `Version ${provider.found.version}`;
}

// The id of the agent program `settings` name, or null when they name none.
export function namedAgent(settings: Record<string, unknown> | null): string | null {
  return typeof settings?.agent === "string" ? settings.agent : null;
}

// The agent program the prompt runs: the one picked, else the server's.
export function pickedProvider(status: AgentStatus | null, picked: string | null): Provider | null {
  if (!status) return null;
  const id = picked ?? status.provider;
  return status.providers.find((p) => p.id === id) ?? status.providers[0] ?? null;
}

// Why no prompt can be sent while another runs, which is nothing gone wrong.
export const WAIT_FOR_RUN = "A prompt is running. This one can be sent once it ends.";

// Why no prompt can be sent with `provider`, or null when one can:
// all the server would refuse it for, said before it is sent.
export function blocked(
  status: AgentStatus | null,
  provider: Provider | null,
  live: boolean,
): string | null {
  if (!status) return "Looking for the agent programs";
  if (status.problem) return `The agent settings are wrong: ${status.problem}. Fix them in Settings.`;
  if (status.refusal) return `No prompt can run here: ${status.refusal}`;
  if (!provider) return "No agent program is known";
  const next = nextStep(provider);
  if (next) return `${provider.name} is not set up. Next: ${next.title}, with ${next.how}. Settings walks you through it.`;
  if (provider.login?.state === "unknown") {
    return `${provider.name}'s sign-in could not be read: ${provider.login.why}`;
  }
  if (live) return WAIT_FOR_RUN;
  return null;
}
