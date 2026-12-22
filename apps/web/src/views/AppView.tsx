// An application's own page, over the prompt that changes it: its picture,
// large, beside its name, how its session goes and the buttons that play,
// restart and stop it, then its own latest prompt, or the one going on now:
// its tasks while it runs, and once it ends what it changed, with its Undo. A
// session on another application is shown over these, to be stopped.

import { AppMenu } from "../components/AppMenu";
import { CappedChip } from "../components/CappedChip";
import { LatestRun } from "../components/LatestRun";
import { Picture } from "../components/Picture";
import { RestartButton, StartButton, StopButton } from "../components/SessionButtons";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import { isLive, shownRunOf, type RunView } from "../state/agent";
import type { App } from "../state/apps";
import type { Folder } from "../state/folders";
import { baseName } from "../utils";
import type { Prompt } from "./usePrompt";
import { appState, type SessionControl } from "./useSession";

export function AppView({
  folder,
  app,
  apps,
  picture,
  on,
  control,
  prompt,
  onChanged,
}: {
  folder: Folder;
  app: App;
  // The folder's applications, this one among them.
  apps: App[];
  // Its picture, a PNG in base64, if it has one.
  picture: string | undefined;
  // The file of the application the session is on, or null.
  on: string | null;
  control: SessionControl;
  prompt: Prompt;
  // Told once the application has been archived or trashed.
  onChanged: () => void;
}) {
  const state = appState(control, folder.path, app, on);
  const mine = app.file === on;
  const run = shownRunOf(prompt.agent.runs, app.file);
  // The prompt going on now may be about another application, which is named.
  const other = run?.app && run.app !== app.file ? run.app : null;
  const otherName = other && (apps.find((a) => a.file === other)?.name ?? baseName(other));

  return (
    <div className="stage">
      <SessionNotices session={control.session} failed={control.failed} />
      {!mine && <SessionPanel control={control} />}
      <article className={`appview is-${state.phase}`} aria-label={app.name}>
        <div className="appview-art" aria-hidden="true">
          <Picture shot={picture} />
        </div>
        <div className="appview-side">
          <h1 title={app.name}>{app.name}</h1>
          <p className="appview-caption" role="status">
            {state.says}
          </p>
          {state.open && <CappedChip control={control} />}
          <div className="appview-controls">
            <StartButton control={control} folder={folder.path} app={app} apps={apps} state={state} />
            <RestartButton control={control} mine={state.open} />
            <StopButton control={control} mine={state.open} />
            <AppMenu
              folder={folder.path}
              app={app}
              phase={state.phase}
              startBlocked={state.blocked}
              onMeasure={() => void control.start(folder.path, app, apps, "bench")}
              onChanged={onChanged}
            />
          </div>
        </div>
      </article>
      {run && (
        <section className="appview-run" aria-labelledby="appview-run-title">
          <h2 id="appview-run-title">
            {runHeading(run)} {otherName && `${otherName}: `}
            <q>{run.prompt}</q>
          </h2>
          <LatestRun prompt={prompt} run={run} />
        </section>
      )}
    </div>
  );
}

// What the page calls the prompt it shows: at work, or what it left.
function runHeading(run: RunView): string {
  if (isLive(run.state)) return "Working on";
  return run.files.length > 0 ? "Last change:" : "Last prompt:";
}
