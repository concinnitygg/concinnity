// The prompt's runs as the page knows them: from the feed's `agent` events and
// from `agent/status`. Each run carries a revision the server raises on every
// change, so an older copy never replaces a newer one. A run is one prompt: a
// coordinator that reads it first, a planner that plans its tasks once the
// coordinator passes it on, and the tasks, several at once where the plan lets
// them.

import { fmtUptime } from "../utils";
import type { Offers } from "./models";

export type RunState =
  | "starting"
  | "pending"
  | "planning"
  | "working"
  | "asking"
  | "checking"
  | "done"
  | "failed"
  | "stopped"
  | "undone"
  | "skipped";

export interface Question {
  question: string;
  choices: string[];
  // Whether it says that what was asked for will not be built as asked, rather
  // than only wanting a detail.
  issue: boolean;
}

export type FileChangeKind = "added" | "changed" | "removed";

export interface FileChange {
  path: string;
  change: FileChangeKind;
}

// What a run's task holds: areas by name, and files outside them.
export interface Claim {
  areas: string[];
  files: string[];
}

// What a run has used: the tokens its agents read afresh and wrote.
export interface Spend {
  tokens: number;
}

// One of a run's agents: its coordinator, its planner, or one task's worker.
export interface TaskView {
  // The run's id for the coordinator, `RUN.plan` for the planner and `RUN.N`
  // for a task.
  id: string;
  // What the user sees of the task.
  title: string;
  // Which of the prompt's plans it came from, counted from 1; absent in a
  // record from before plans.
  plan?: number;
  // Whether it is the look at the whole that the server adds after the plan's
  // tasks; absent when not.
  polish?: boolean;
  // Whether it is a small fix the coordinator sent straight to a worker, and
  // whether that worker handed it to the planner; absent when not.
  fix?: "sent" | "handed";
  // How long its agent worked, in milliseconds; absent while it has not.
  took?: number;
  state: RunState;
  rev: number;
  steps: string[];
  said: string | null;
  asked: Question | null;
  spend: Spend;
  summary: string | null;
  decisions: string[];
  // The files its agent changed.
  files: FileChange[];
  error: string | null;
  // What the task holds.
  claim: Claim;
  elsewhere: string[];
  elsewhere_count: number;
  // The areas and files its last check found no application uses; absent when
  // there are none.
  unused?: string[];
  // What each of its latest failed checks found, oldest first; absent when
  // none failed.
  failed_checks?: string[];
}

// One run, as the server reports it.
export interface RunView {
  id: string;
  folder: string;
  // The file of the application it is about, as the project names it; none
  // on a prompt about the folder at large, or on one for a new application
  // until its plan names that.
  app?: string;
  // Whether it asks for a new application; absent when not.
  new?: boolean;
  // What that application's file was started with, when it was started for
  // the prompt, which asked for a new one.
  new_app?: string;
  prompt: string;
  state: RunState;
  rev: number;
  started: number;
  ended: number | null;
  // The agent that reads the prompt first; none on a run kept before there
  // was one.
  coordinator?: TaskView | null;
  // The agent that plans its tasks, once the coordinator passed the prompt on
  // or a task failed.
  planner?: TaskView | null;
  // Its tasks in the order they run.
  tasks?: TaskView[];
  // The id of the agent whose question is shown, while one waits: the one that
  // asked first.
  asker?: string;
  // What all its agents have used.
  spend: Spend;
  summary: string | null;
  decisions: string[];
  // The files its agents changed, which an undo puts back.
  files: FileChange[];
  // The files something else changed while it ran, which no undo touches.
  others: FileChange[];
  error: string | null;
  undoable: boolean;
  // The files it changed that changed again since, so its undo would be
  // refused; absent when none did.
  changed_since?: string[];
  // Whether the user closed its line once it ended; unset on an older record.
  dismissed?: boolean;
  // What its last check found outside what its task holds and did not break.
  elsewhere: string[];
  // How many problems were left elsewhere in all; `elsewhere` keeps the first
  // 50 and a line counting the rest.
  elsewhere_count: number;
  // The areas and files its last check found no application uses, whose
  // problems are left out; absent when there are none.
  unused?: string[];
}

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

// Runs by their id.
export type Runs = Record<string, RunView>;

// `runs` with each of `views` folded in where it is newer. One `read` from
// `agent/status` also replaces a copy of its own revision, as what changed since
// a run is told there alone and raises no revision.
export function foldRuns(runs: Runs, views: RunView[], read = false): Runs {
  let next = runs;
  for (const view of views) {
    const kept = next[view.id];
    if (kept && (read ? kept.rev > view.rev : kept.rev >= view.rev)) continue;
    if (next === runs) next = { ...runs };
    next[view.id] = view;
  }
  return next;
}

// The runs of `folder`, newest first.
export function runsOf(runs: Runs, folder: string | null): RunView[] {
  return Object.values(runs)
    .filter((run) => folder === null || run.folder === folder)
    .sort((a, b) => b.started - a.started || Number(b.id) - Number(a.id));
}

// Why no application in `folder` can be archived or trashed while a prompt runs
// in it, or null when none does.
export function runWait(runs: Runs, folder: string): string | null {
  return runsOf(runs, folder).some((run) => isLive(run.state)) ? "Wait for the prompt to end, or stop it first" : null;
}

// Whether the run is still going.
export function isLive(state: RunState): boolean {
  return (
    state === "starting" || state === "planning" || state === "working" || state === "asking" || state === "checking"
  );
}

const LABELS: Record<RunState, string> = {
  starting: "Starting",
  pending: "Waiting",
  planning: "Planning",
  working: "Working",
  asking: "Needs your answer",
  checking: "Checking",
  done: "Done",
  failed: "Didn't work",
  stopped: "Stopped",
  undone: "Undone",
  skipped: "Skipped",
};

export function stateLabel(state: RunState): string {
  return LABELS[state];
}

// Where a run's task works, as its line says it: its first area's folder, or
// its first file, and how many more it holds. Null before it claims anything.
export function claimText(claim: Claim): string | null {
  const held = [...claim.areas, ...claim.files];
  if (held.length === 0) return null;
  return held.length === 1 ? held[0] : `${held[0]} +${held.length - 1}`;
}

// The tasks running now, in the order they started.
export function runningTasks(run: RunView): TaskView[] {
  return (run.tasks ?? []).filter((task) => isLive(task.state));
}

// The agent whose question is shown, the coordinator's, the planner's or a
// task's: the server names the one that has waited longest, so a later
// question never takes the place of one being answered.
export function askingAgent(run: RunView): TaskView | null {
  const agents = [run.coordinator, run.planner, ...(run.tasks ?? [])];
  return agents.find((agent) => agent?.asked && agent.id === run.asker) ?? null;
}

// A count of tokens as a person reads it: whole under a thousand, then in
// thousands or millions to three figures at most.
export function tokensText(tokens: number): string {
  const short = (n: number, unit: string) => `${n >= 100 ? Math.round(n) : Number(n.toFixed(1))}${unit}`;
  // What would round up to a thousand of one unit is said in the next.
  if (tokens < 1000) return `${Math.round(tokens)} tokens`;
  return `${tokens < 999_500 ? short(tokens / 1000, "k") : short(tokens / 1_000_000, "M")} tokens`;
}

// What a run has used, as a person reads it, or nothing while it has used none.
export function spendText(spend: Spend): string {
  return spend.tokens > 0 ? tokensText(spend.tokens) : "";
}

// Whether a run's line shows over the bar: not once the user has closed it,
// and a run they stopped or undid says nothing they do not know, unless it
// left changes to undo.
export function worthShowing(run: RunView): boolean {
  if (run.dismissed) return false;
  return !(run.state === "stopped" || run.state === "undone") || run.undoable;
}

// Whether `run` started an application and took it away again, having kept
// nothing: all it leaves is what it said.
function tookBack(run: RunView): boolean {
  const kept = run.state !== "undone" && (run.undoable || run.files.length > 0);
  return run.new_app !== undefined && !kept;
}

// Whether `run`, about an application the folder no longer has, left nothing to
// show or do: it ended, and the server says its undo would be refused. One that
// failed still says why and can be tried again, and one that took its
// application back may have answered a question. An undo is taken to be refused
// until it is `current`, read since the application went.
function outlived(run: RunView, current: boolean): boolean {
  if (isLive(run.state) || run.state === "failed" || !run.app) return false;
  if (tookBack(run)) return false;
  return !current || !run.undoable || (run.changed_since ?? []).length > 0;
}

// The run the home page shows of `runs`, a folder's with the newest first: the
// latest, when it is worth showing and no application's page is there to show
// it. `had` is the files of the folder's applications and its archive's, or null
// until they are known. One about any of those is left to that one's page, which
// an archived one has again once it is restored. `current` is whether the runs
// were read since those files last changed.
export function shownRun(runs: RunView[], had: string[] | null, current: boolean): RunView | null {
  const latest = runs[0];
  if (!latest || !worthShowing(latest)) return null;
  if (!had) return latest;
  return (latest.app && had.includes(latest.app)) || outlived(latest, current) ? null : latest;
}

// The run the page a new application is asked for on shows of `runs`, a
// folder's with the newest first: the latest, when it asks for one and none is
// made, until the user closes it. No application's page has it, and its words
// are nowhere else.
export function unmadeRunOf(runs: RunView[]): RunView | null {
  const latest = runs[0];
  return latest?.new && !latest.app && !latest.dismissed ? latest : null;
}

// The run the page of the application in `file` shows of `runs`, a folder's
// with the newest first: the one going on now, whatever it is about, as it is
// answered and stopped there too; else its own.
export function shownRunOf(runs: RunView[], file: string): RunView | null {
  const latest = runs[0];
  return latest && isLive(latest.state) ? latest : ownRunOf(runs, file);
}

// The latest of `runs` about the application in `file`, when it is worth
// showing. One that started the application is until the user closes it, as an
// application gone with it leaves nothing else to say what became of it.
export function ownRunOf(runs: RunView[], file: string): RunView | null {
  const own = runs.find((run) => run.app === file);
  if (!own) return null;
  return worthShowing(own) || (own.new_app !== undefined && !own.dismissed) ? own : null;
}

// The run that stands in for the application in `file` where the folder does not
// have it, or null: its latest, while that goes on, or when it started the
// application and took it away again, having kept nothing. Any other left an
// application that was renamed, archived or removed since.
export function goneRunOf(runs: RunView[], file: string): RunView | null {
  const own = ownRunOf(runs, file);
  if (!own || isLive(own.state)) return own;
  return tookBack(own) ? own : null;
}

// The prompts about the application in `file` that ended, before `shown` if
// there is one, a folder's with the newest first. One the user closed is among
// them, so it can still be read.
// None is older than the one that started the application: the file may have
// been another's before, which was undone.
export function earlierRuns(runs: RunView[], shown: RunView | null, file: string): RunView[] {
  const about = runs.filter((run) => run.app === file);
  const first = about.findIndex((run) => run.new_app !== undefined);
  const own = first < 0 ? about : about.slice(0, first + 1);
  const from = shown ? runs.indexOf(shown) + 1 : 0;
  return own.filter((run) => runs.indexOf(run) >= from && !isLive(run.state));
}

// The prompts for a new application that ended with none, right before `shown`,
// one more such, in a folder's with the newest first: what was said on the page
// that asks for one, back to where the user closed it.
export function earlierUnmade(runs: RunView[], shown: RunView | null): RunView[] {
  if (!shown) return [];
  const before = runs.slice(runs.indexOf(shown) + 1);
  const end = before.findIndex((run) => !run.new || run.app !== undefined || run.dismissed);
  return end < 0 ? before : before.slice(0, end);
}

// What a run or a task changed and used, in a few words.
export function tallyText({ files, spend }: Pick<TaskView, "files" | "spend">): string {
  return [filesText(files), spendText(spend)].filter(Boolean).join(" \u00b7 ");
}

// How a task stands, to who sees it: a small fix handed to the planner did not
// fail as such, so it shows as set aside, as a skipped task does.
export function shownState(task: Pick<TaskView, "state" | "fix">): RunState {
  return task.fix === "handed" ? "skipped" : task.state;
}

// How long an agent worked, or nothing while it has not.
export function tookText({ took }: Pick<TaskView, "took">): string {
  return took ? fmtUptime(took) : "";
}

// How many files changed, or nothing when none did.
export function filesText(files: FileChange[]): string {
  if (files.length === 0) return "";
  return files.length === 1 ? "1 file" : `${files.length} files`;
}

// What a run that went well says to the user, in full, or null. What one that
// did not says is no reply: its work may not be there.
export function replyOf(run: RunView): string | null {
  return run.state === "done" ? run.summary?.trim() || null : null;
}

// Whether a run only answered: it made no plan and left nothing to tell of but
// its reply.
export function onlyAnswered(run: RunView): boolean {
  const did = (run.tasks?.length ?? 0) + run.files.length + run.elsewhere_count + (run.unused?.length ?? 0);
  return did === 0 && run.error === null && replyOf(run) !== null;
}

// Why a run that failed did, in plain words that blame no one: what the
// server says of it is kept for the detail.
export function failureText(error: string | null): string {
  if (error?.includes("the server stopped before the prompt ended")) {
    return "This change was interrupted before it finished";
  }
  if (error?.includes("token limit")) return "This change stopped at its token limit";
  return "This change didn't finish";
}

// Why a task that failed did, in a few plain words: what the server says of it,
// which may list every problem found, is kept for the detail. A small fix
// handed to the planner did not fail as such.
export function taskFailureText({ error, fix }: Pick<TaskView, "error" | "fix">): string {
  if (fix === "handed") return "Passed to the planner, as it needed more";
  if (error?.startsWith("the check still fails")) return "It couldn't get past the project check";
  if (error?.includes("token limit")) return "It stopped at the token limit";
  return "It didn't finish";
}

// A finished run in one line under its reply: how it ended, unless it went well,
// what it changed and how long it took. A run that failed says so in plain
// words, with what its server said left to the detail.
export function resultLine(run: RunView): string {
  const files = filesText(run.files);
  const parts = [files ? `${files} changed` : run.state === "done" && "No files changed"];
  if (run.state !== "done") parts.unshift(run.state === "failed" ? failureText(run.error) : stateLabel(run.state));
  const left = run.elsewhere_count;
  if (left > 0) parts.push(`not cooked: ${left === 1 ? "1 problem" : `${left} problems`} elsewhere`);
  if (run.ended !== null) parts.push(fmtUptime(run.ended - run.started));
  return parts.filter(Boolean).join(" \u00b7 ");
}

// The files of `paths` named in a few words: the first, and how many more.
function namedFiles(paths: string[]): string {
  const more = paths.length - 1;
  return more > 0 ? `${paths[0]} and ${more} more` : (paths[0] ?? "a file");
}

// Why a run's changes cannot be put back though they are kept, or null when
// they can: files of it were changed again since, which an undo never
// overwrites.
export function undoBarred(run: RunView): string | null {
  const since = run.changed_since ?? [];
  if (!run.undoable || since.length === 0) return null;
  return `Can't undo: ${namedFiles(since)} changed since`;
}

// Why an undo that was asked for was refused, in plain words, or null when
// `why` is something else.
export function undoRefused(why: string): string | null {
  const since = /^these files changed during or after the run, so it was not undone: (.+)$/.exec(why);
  if (!since) return null;
  return `Nothing was undone, as ${namedFiles(since[1].split(", "))} changed after this change was made`;
}

// What a run's reply and its line leave unsaid: its error, or the summary of one
// whose summary is no reply, each problem the check found that is not the run's,
// which keep the application from cooking, and what no app uses.
export function resultDetail(run: RunView): string | undefined {
  const said = run.error ?? (replyOf(run) === null ? run.summary : null);
  const parts = said ? [said] : [];
  if (run.elsewhere.length > 0) {
    parts.push(["Not cooked, as these are left elsewhere:", ...run.elsewhere].join("\n"));
  }
  if (run.unused?.length) parts.push(`Not used by any current app: ${run.unused.join(", ")}`);
  return parts.length > 0 ? parts.join("\n\n") : undefined;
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
