import { describe, expect, it } from "vitest";
import {
  askingAgent,
  blocked,
  claimText,
  earlierRuns,
  earlierUnmade,
  foldRuns,
  goneRunOf,
  isLive,
  onlyAnswered,
  ownRunOf,
  pickedProvider,
  replyOf,
  resultDetail,
  resultLine,
  runWait,
  runsOf,
  shownRun,
  shownRunOf,
  spendText,
  tallyText,
  shownState,
  taskFailureText,
  tookText,
  failureText,
  undoBarred,
  undoRefused,
  standing,
  nextStep,
  pathsKey,
  withSetting,
  worthShowing,
  type AgentStatus,
  type Provider,
  type RunView,
  type TaskView,
} from "./agent";

const run = (id: string, rev: number, more: Partial<RunView> = {}): RunView => ({
  id,
  folder: "/work/arena",
  prompt: "add a lamp",
  state: "working",
  rev,
  started: Number(id),
  ended: null,
  coordinator: null,
  tasks: [],
  spend: { tokens: 0 },
  summary: null,
  decisions: [],
  files: [],
  others: [],
  error: null,
  undoable: false,
  elsewhere: [],
  elsewhere_count: 0,
  ...more,
});

const task = (id: string, title: string, more: Partial<TaskView> = {}): TaskView => ({
  id,
  title,
  state: "pending",
  rev: 1,
  steps: [],
  said: null,
  asked: null,
  spend: { tokens: 0 },
  summary: null,
  decisions: [],
  files: [],
  error: null,
  claim: { areas: [], files: [] },
  elsewhere: [],
  elsewhere_count: 0,
  ...more,
});

const found: Provider = {
  id: "codex",
  name: "Codex",
  setup: [
    { title: "Install Codex", how: "npm install -g @openai/codex", done: "found" },
    { title: "Sign in", how: "codex login", done: "signed_in" },
  ],
  offers: { models: [], default_model: null },
  efforts: ["low", "high"],
  found: { path: "/bin/codex", version: "0.179.0" },
  login: { state: "in", method: "subscription" },
};
const status: AgentStatus = { providers: [{ ...found, id: "claude", name: "Claude Code" }, found], provider: "codex" };

describe("foldRuns", () => {
  it("takes a newer revision and keeps the same object when nothing is newer", () => {
    const runs = foldRuns({}, [run("1", 2)]);
    expect(foldRuns(runs, [run("1", 1, { state: "done" })])).toBe(runs);
    expect(foldRuns(runs, [run("1", 2, { state: "done" })])).toBe(runs);
    expect(foldRuns(runs, [run("1", 3, { state: "done" })])["1"].state).toBe("done");
  });

  it("takes from a read what changed since a run, and that it no longer has", () => {
    const since = { changed_since: ["app.jsonl"] };
    const read = foldRuns(foldRuns({}, [run("1", 2)]), [run("1", 2, since)], true);
    expect(read["1"].changed_since).toEqual(["app.jsonl"]);
    expect(foldRuns(read, [run("1", 2)])).toBe(read);
    expect(foldRuns(read, [run("1", 1)], true)).toBe(read);
    expect(foldRuns(read, [run("1", 2)], true)["1"].changed_since).toBeUndefined();
  });
});

describe("runsOf", () => {
  it("lists a folder's runs, newest first", () => {
    const runs = foldRuns({}, [run("1", 1), run("3", 1), run("2", 1, { folder: "/work/other" })]);
    expect(runsOf(runs, "/work/arena").map((r) => r.id)).toEqual(["3", "1"]);
    expect(runsOf(runs, null)).toHaveLength(3);
  });
});

describe("states", () => {
  it("marks the live states", () => {
    expect(["starting", "planning", "working", "asking", "checking"].every((s) => isLive(s as RunView["state"]))).toBe(
      true,
    );
    expect(isLive("done") || isLive("undone") || isLive("pending") || isLive("skipped")).toBe(false);
  });
});

describe("askingAgent", () => {
  it("finds the agent the run names, the coordinator, the planner or a task, whichever else asks", () => {
    const asked = { question: "Which?", choices: [], issue: false };
    const tasks = ["Lamps", "Stalls"].map((title, i) => task(`1.${i + 1}`, title, { state: "asking", asked }));
    expect(askingAgent(run("1", 1, { state: "asking", tasks, asker: "1.2" }))?.title).toBe("Stalls");
    const fromCoordinator = run("2", 1, { state: "asking", coordinator: task("2", "Planning", { asked }), asker: "2" });
    expect(askingAgent(fromCoordinator)?.asked).toEqual(asked);
    const fromPlanner = run("4", 1, { state: "asking", planner: task("4.plan", "Planner", { asked }), asker: "4.plan" });
    expect(askingAgent(fromPlanner)?.title).toBe("Planner");
    expect(askingAgent(run("3", 1))).toBeNull();
  });
});

describe("worthShowing", () => {
  it("hides a run the user stopped or undid unless it left changes to undo", () => {
    expect(worthShowing(run("1", 1, { state: "stopped" }))).toBe(false);
    expect(worthShowing(run("1", 1, { state: "undone" }))).toBe(false);
    expect(worthShowing(run("1", 1, { state: "stopped", undoable: true }))).toBe(true);
    expect(worthShowing(run("1", 1, { state: "done" })) && worthShowing(run("1", 1))).toBe(true);
  });

  it("hides a run the user closed, whatever it left", () => {
    expect(worthShowing(run("1", 1, { state: "failed", dismissed: true }))).toBe(false);
    expect(worthShowing(run("1", 1, { state: "done", undoable: true, dismissed: true }))).toBe(false);
  });
});

describe("resultLine", () => {
  const files = [
    { path: "app.jsonl", change: "changed" as const },
    { path: "hall.jsonl", change: "added" as const },
  ];

  it("says what a run changed and how long it took, and how it ended unless well", () => {
    const done = run("1", 5, { state: "done", files, ended: 160_001, spend: { tokens: 12_640 }, summary: "Added a hall." });
    expect(resultLine(done)).toBe("2 files changed \u00b7 2m 40s");
    expect(resultLine(run("2", 5, { state: "done" }))).toBe("No files changed");
    expect(resultLine(run("3", 5, { state: "stopped", files: files.slice(1) }))).toBe("Stopped \u00b7 1 file changed");
    expect(resultLine(run("4", 5, { state: "stopped" }))).toBe("Stopped");
  });

  it("counts the problems left elsewhere, which are listed in full with what no app uses", () => {
    const left = run("4", 5, {
      state: "done",
      files: files.slice(1),
      summary: "Added a market.",
      elsewhere: ["scenes/mine.jsonl:1: Prop 'Prop#0': mesh 'cone' not found"],
      elsewhere_count: 1,
      unused: ["assets/areas/car", "assets/areas/coins"],
    });
    expect(resultLine(left)).toBe("1 file changed \u00b7 not cooked: 1 problem elsewhere");
    expect(resultLine({ ...left, elsewhere_count: 120 })).toMatch(/120 problems elsewhere$/);
    expect(resultDetail(left)).toBe(
      "Not cooked, as these are left elsewhere:\nscenes/mine.jsonl:1: Prop 'Prop#0': mesh 'cone' not found\n\n" +
        "Not used by any current app: assets/areas/car, assets/areas/coins",
    );
    expect(resultDetail(run("5", 5, { state: "done" }))).toBeUndefined();
  });
});

describe("replyOf", () => {
  const said = run("1", 5, { state: "done", summary: " It's Space.\nW works too. " });

  it("is all a run that went well says, and the detail of any other", () => {
    expect(replyOf(said)).toBe("It's Space.\nW works too.");
    expect(resultDetail(said)).toBeUndefined();
    const undone = run("2", 5, { state: "undone", summary: "Added a lamp." });
    expect(replyOf(undone)).toBeNull();
    expect(resultDetail(undone)).toBe("Added a lamp.");
    expect(replyOf(run("3", 5, { state: "done", summary: " " }))).toBeNull();
  });

  it("is all there is of a run that planned and changed nothing", () => {
    expect(onlyAnswered(said)).toBe(true);
    expect(onlyAnswered({ ...said, summary: null })).toBe(false);
    expect(onlyAnswered({ ...said, state: "failed" })).toBe(false);
    expect(onlyAnswered({ ...said, tasks: [task("1.1", "Look")] })).toBe(false);
    expect(onlyAnswered({ ...said, files: [{ path: "app.jsonl", change: "changed" }] })).toBe(false);
  });
});

describe("earlierUnmade", () => {
  it("lists what was asked before for a new application, back to what was closed or made one", () => {
    const asked = (id: string, more: Partial<RunView> = {}) => run(id, 1, { new: true, state: "done", ...more });
    const ids = (runs: RunView[], shown: RunView | null) => earlierUnmade(runs, shown).map((one) => one.id);
    const runs = [asked("5"), asked("4"), asked("3", { state: "stopped" }), asked("2", { dismissed: true }), asked("1")];
    expect(ids(runs, runs[0])).toEqual(["4", "3"]);
    expect(ids(runs, runs[4])).toEqual([]);
    expect(ids(runs, null)).toEqual([]);
    const made = [asked("3"), asked("2", { app: "pong.jsonl" }), asked("1")];
    expect(ids(made, made[0])).toEqual([]);
  });
});

describe("claimText", () => {
  it("names the first area or file a task holds and counts the rest", () => {
    expect(claimText({ areas: [], files: [] })).toBeNull();
    expect(claimText({ areas: ["assets/areas/market"], files: [] })).toBe("assets/areas/market");
    expect(claimText({ areas: [], files: ["app.jsonl"] })).toBe("app.jsonl");
    expect(claimText({ areas: ["assets/areas/market", "assets/areas/lamps"], files: ["app.jsonl"] })).toBe("assets/areas/market +2");
  });
});

describe("ownRunOf", () => {
  it("keeps a run that started the application, however it ended, until it is closed", () => {
    const started = run("1", 1, { app: "app.jsonl", new_app: "", state: "stopped" });
    expect(ownRunOf([started], "app.jsonl")).toBe(started);
    expect(ownRunOf([{ ...started, state: "undone" }], "app.jsonl")).not.toBeNull();
    expect(ownRunOf([{ ...started, dismissed: true }], "app.jsonl")).toBeNull();
    expect(ownRunOf([{ ...started, new_app: undefined }], "app.jsonl")).toBeNull();
  });
});

describe("earlierRuns of a file used again", () => {
  it("lists nothing older than the run that started the application", () => {
    const about = (id: string, more: Partial<RunView> = {}) => run(id, 1, { app: "app-2.jsonl", state: "done", ...more });
    const made = about("3", { new_app: "", dismissed: true });
    const runs = [about("5"), about("4"), made, about("2", { state: "undone", new_app: "" }), about("1")];
    expect(earlierRuns(runs, runs[0], "app-2.jsonl").map((one) => one.id)).toEqual(["4", "3"]);
    expect(earlierRuns([made, runs[3]], null, "app-2.jsonl").map((one) => one.id)).toEqual(["3"]);
    expect(earlierRuns(runs.slice(2), made, "app-2.jsonl")).toEqual([]);
  });
});

describe("goneRunOf", () => {
  const file = { path: "app.jsonl", change: "added" as const };
  const started = run("1", 1, { app: "app.jsonl", new_app: "", state: "done", files: [file], undoable: true });
  it("stands in for an application only while its run goes on or once that took it away", () => {
    const of = (more: Partial<RunView>) => goneRunOf([{ ...started, ...more }], "app.jsonl") !== null;
    expect(of({ state: "working" })).toBe(true);
    expect(of({ state: "undone", undoable: false })).toBe(true);
    expect(of({ state: "failed", files: [], undoable: false })).toBe(true);
    expect(of({})).toBe(false);
    expect(of({ undoable: false })).toBe(false);
    expect(of({ state: "failed", files: [], undoable: false, new_app: undefined })).toBe(false);
  });
});

describe("taskFailureText", () => {
  it("says in a few words what the server says at length", () => {
    const problems = Array.from({ length: 30 }, (_, i) => `app.jsonl:${i}: bad field`).join("\n");
    expect(taskFailureText({ error: `the check still fails: ${problems}` })).toBe("It couldn't get past the project check");
    expect(taskFailureText({ error: "the prompt reached its token limit; its changes were put back" })).toBe(
      "It stopped at the token limit",
    );
    expect(taskFailureText({ error: "the agent ended without finishing" })).toBe("It didn't finish");
  });

  it("says a small fix handed to the planner was passed on, not that it failed", () => {
    const error = "it needs more than a small fix: a new area; its changes were put back";
    expect(taskFailureText({ error, fix: "handed" })).toBe("Passed to the planner, as it needed more");
  });
});

describe("shownState", () => {
  it("shows a fix handed to the planner as set aside, not failed", () => {
    expect(shownState({ state: "failed", fix: "handed" })).toBe("skipped");
    expect(shownState({ state: "failed", fix: "sent" })).toBe("failed");
    expect(shownState({ state: "working" })).toBe("working");
  });
});

describe("tookText", () => {
  it("says how long an agent worked, or nothing while it has not", () => {
    expect(tookText({ took: 72_000 })).toBe("1m 12s");
    expect(tookText({})).toBe("");
  });
});

describe("tallyText", () => {
  it("counts files and tokens, and leaves out what there is none of", () => {
    const file = { path: "app.jsonl", change: "changed" as const };
    expect(tallyText({ files: [], spend: { tokens: 0 } })).toBe("");
    expect(tallyText({ files: [file], spend: { tokens: 0 } })).toBe("1 file");
    expect(tallyText({ files: [file, file], spend: { tokens: 1500 } })).toBe("2 files \u00b7 1.5k tokens");
  });
});

describe("runWait", () => {
  it("holds a folder's applications only while a prompt runs in that folder", () => {
    expect(runWait({ "1": run("1", 1) }, "/work/arena")).not.toBeNull();
    expect(runWait({ "1": run("1", 1) }, "/work/other")).toBeNull();
    expect(runWait({ "1": run("1", 1, { state: "done" }) }, "/work/arena")).toBeNull();
  });
});

describe("earlierRuns", () => {
  it("lists what the application was asked before the run shown, with what was closed", () => {
    const about = (id: string, more: Partial<RunView> = {}) => run(id, 1, { app: "app.jsonl", state: "done", ...more });
    const shown = about("5");
    const runs = [about("6"), shown, about("4", { app: "other.jsonl" }), about("3", { dismissed: true }), about("2")];
    expect(earlierRuns(runs, shown, "app.jsonl").map((one) => one.id)).toEqual(["3", "2"]);
    expect(earlierRuns(runs, null, "app.jsonl").map((one) => one.id)).toEqual(["6", "5", "3", "2"]);
  });
});

describe("spendText", () => {
  it("says nothing of none, and counts in thousands and millions", () => {
    expect(spendText({ tokens: 0 })).toBe("");
    expect(spendText({ tokens: 850 })).toBe("850 tokens");
    expect(spendText({ tokens: 12_440 })).toBe("12.4k tokens");
    expect(spendText({ tokens: 500_000 })).toBe("500k tokens");
    expect(spendText({ tokens: 999_600 })).toBe("1M tokens");
    expect(spendText({ tokens: 1_250_000 })).toBe("1.3M tokens");
  });
});

describe("a failed run", () => {
  it("says in plain words why, and keeps what the server said for the detail", () => {
    const cut = run("1", 5, {
      state: "failed",
      files: [{ path: "app.jsonl", change: "changed" }],
      error: "the server stopped before the prompt ended",
    });
    expect(resultLine(cut)).toBe("This change was interrupted before it finished \u00b7 1 file changed");
    expect(resultDetail(cut)).toBe("the server stopped before the prompt ended");
    expect(failureText("the prompt reached its token limit")).toBe("This change stopped at its token limit");
    expect(failureText("the coordinator exited")).toBe("This change didn't finish");
  });

  it("offers no undo that would be refused, and says a refused one plainly", () => {
    const kept = run("1", 5, { state: "failed", undoable: true });
    expect(undoBarred(kept)).toBeNull();
    expect(undoBarred({ ...kept, changed_since: ["app.jsonl", "a.jsonl"] })).toBe(
      "Can't undo: app.jsonl and 1 more changed since",
    );
    expect(undoRefused("these files changed during or after the run, so it was not undone: app.jsonl")).toBe(
      "Nothing was undone, as app.jsonl changed after this change was made",
    );
    expect(undoRefused("a prompt is running in this project; stop it first")).toBeNull();
  });
});

describe("blocked", () => {
  it("says why no prompt can go, and nothing when one can", () => {
    expect(blocked(null, null, false)).toMatch(/Looking/);
    expect(blocked(status, null, false)).toMatch(/No agent/);
    expect(blocked({ ...status, problem: "agent_workers is 9" }, found, false)).toBe(
      "The agent settings are wrong: agent_workers is 9. Fix them in Settings.",
    );
    expect(blocked(status, { ...found, found: null, login: null }, false)).toBe(
      "Codex is not set up. Next: Install Codex, with npm install -g @openai/codex. Settings walks you through it.",
    );
    expect(blocked(status, { ...found, login: { state: "out" } }, false)).toBe(
      "Codex is not set up. Next: Sign in, with codex login. Settings walks you through it.",
    );
    expect(blocked(status, found, true)).toMatch(/running/);
    expect(blocked(status, found, false)).toBeNull();
  });

  it("says what the server would refuse a prompt for", () => {
    expect(blocked({ ...status, refusal: "/work is read-only" }, found, false)).toBe(
      "No prompt can run here: /work is read-only",
    );
    expect(blocked(status, { ...found, login: { state: "unknown", why: "timed out" } }, false)).toBe(
      "Codex's sign-in could not be read: timed out",
    );
  });
});

describe("standing", () => {
  it("says whether a program can run", () => {
    expect(standing(found)).toBe("Version 0.179.0");
    expect(standing({ ...found, login: { state: "out" } })).toBe("Not signed in");
    expect(standing({ ...found, found: null })).toBe("Not found");
  });
});

describe("withSetting", () => {
  it("sets or clears one setting of one program and keeps the rest", () => {
    const settings = { codex: { path: "/bin/codex", effort: "low" }, claude: { model: "opus" } };
    expect(withSetting(settings, "codex", "effort", "high")).toEqual({
      codex: { path: "/bin/codex", effort: "high" },
      claude: { model: "opus" },
    });
    expect(withSetting(settings, "claude", "model", null)).toEqual({ codex: settings.codex, claude: {} });
    expect(withSetting({}, "claude", "thinking", false)).toEqual({ claude: { thinking: false } });
    expect(withSetting({}, "codex", "path", "/opt/codex")).toEqual({ codex: { path: "/opt/codex" } });
    expect(settings.codex.effort).toBe("low");
  });
});

describe("pathsKey", () => {
  it("changes with a path and with nothing else", () => {
    const settings = { codex: { path: "/bin/codex" } };
    expect(pathsKey(withSetting(settings, "codex", "model", "m"))).toBe(pathsKey(settings));
    expect(pathsKey(withSetting(settings, "codex", "path", null))).not.toBe(pathsKey(settings));
  });
});

describe("nextStep", () => {
  it("is the first step not done, and none once the program can run", () => {
    expect(nextStep({ ...found, found: null, login: null })?.title).toBe("Install Codex");
    expect(nextStep({ ...found, login: { state: "out" } })?.title).toBe("Sign in");
    expect(nextStep(found)).toBeNull();
    expect(nextStep({ ...found, login: { state: "unknown", why: "?" } })).toBeNull();
  });
});

describe("pickedProvider", () => {
  it("is the one picked, else the server's, else the first", () => {
    expect(pickedProvider(null, null)).toBeNull();
    expect(pickedProvider(status, null)?.id).toBe("codex");
    expect(pickedProvider(status, "claude")?.id).toBe("claude");
    expect(pickedProvider(status, "gone")?.id).toBe("claude");
  });
});

describe("shownRun", () => {
  const file = "app-2.jsonl";
  const files = [{ path: "app-2.jsonl", change: "changed" as const }];
  const made = run("2", 1, { app: file, new_app: "", state: "done", files, undoable: true });
  const since = { changed_since: ["app-2.jsonl"] };
  const shows = (more: Partial<RunView>, had: string[] | null = [], current = true) =>
    shownRun([{ ...made, ...more }, run("1", 1, { app: "app.jsonl", state: "done" })], had, current)?.id ?? null;

  it("is none while the folder has its application, whose page shows it", () => {
    expect(shows({}, [file])).toBe(null);
    expect(shows({ state: "working" }, [file])).toBe(null);
    expect(shows({ state: "failed" }, [file])).toBe(null);
  });

  it("is none once its application was deleted, even where another is left", () => {
    expect(shows(since)).toBe(null);
    expect(shows(since, ["app.jsonl"])).toBe(null);
    expect(shows({ undoable: false })).toBe(null);
    expect(shows({ ...since, state: "stopped" })).toBe(null);
  });

  it("stays while its undo would work, though its application is not listed", () => {
    // The run moved the application to another file.
    const moved = [...files, { path: "main.jsonl", change: "added" as const }];
    expect(shows({ files: moved }, ["main.jsonl"])).toBe("2");
  });

  it("waits for a read of its undo once its application is gone, but not to say it goes on or failed", () => {
    expect(shows({}, [], false)).toBe(null);
    expect(shows({ state: "working" }, [], false)).toBe("2");
    expect(shows({ state: "failed" }, [], false)).toBe("2");
  });

  it("stays until the applications are known, while it goes on, and when it failed", () => {
    expect(shows(since, null)).toBe("2");
    expect(shows({ state: "working" })).toBe("2");
    expect(shows({ ...since, state: "failed" })).toBe("2");
  });

  it("stays when it only answered, its unused application taken away with it", () => {
    expect(shows({ files: [], undoable: false })).toBe("2");
    expect(shows({ files: [], undoable: false, new_app: undefined })).toBe(null);
  });

  it("stays when it names no application", () => {
    expect(shows({ ...since, app: undefined })).toBe("2");
  });
});

describe("shownRunOf", () => {
  const ARENA = "arena.jsonl";
  const about = (id: string, app: string | undefined, state: RunView["state"] = "done"): RunView =>
    run(id, 1, { app, state });

  it("is the application's own latest prompt, passing by the others'", () => {
    const runs = [about("4", "garden.jsonl"), about("3", undefined), about("2", ARENA), about("1", ARENA)];
    expect(shownRunOf(runs, ARENA)?.id).toBe("2");
    expect(shownRunOf(runs, "bench.jsonl")).toBeNull();
  });

  it("is the prompt going on now, whatever it is about", () => {
    const runs = [about("3", "garden.jsonl", "working"), about("2", ARENA)];
    expect(shownRunOf(runs, ARENA)?.id).toBe("3");
  });

  it("is none once the person closed the application's latest", () => {
    expect(shownRunOf([{ ...about("2", ARENA), dismissed: true }, about("1", ARENA)], ARENA)).toBeNull();
  });
});
