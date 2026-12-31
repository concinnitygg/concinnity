// An application's own page: the application itself first, its picture, large,
// over its name, how its session goes and the button that plays it, or while it
// is open those that restart and stop it. The picture is smaller, beside the
// rest, over how a prompt ended, and all that is one slim row while a prompt goes
// on, to leave the page to its agents. Under it are the prompts: the one
// going on now, with its agents, or its own latest and how that ended. The
// prompt that changes it is at the bottom of the page. Another application's
// prompt or session errors are never shown here, but a session open on one is
// named over these, to be stopped, as only one is open at a time.

import { useEffect, useRef, type RefObject } from "react";
import { AppMenu } from "../components/AppMenu";
import { CappedChip } from "../components/CappedChip";
import { EarlierRuns } from "../components/EarlierRuns";
import { Picture } from "../components/Picture";
import { RunSection } from "../components/RunSection";
import { RestartButton, StartButton, StopButton } from "../components/SessionButtons";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import { askingAgent, isLive, type RunView } from "../state/agent";
import { reportsOn, type App } from "../state/apps";
import type { Folder } from "../state/folders";
import type { Prompt } from "./usePrompt";
import { useKeptFocus } from "./useKeptFocus";
import { appState, type SessionControl } from "./useSession";

export function AppView({
  folder,
  file,
  app,
  run,
  earlier,
  apps,
  picture,
  on,
  control,
  prompt,
  pointed,
  onRetried,
  onLeft,
  onChanged,
}: {
  folder: Folder;
  // The file its address names.
  file: string;
  // Null while the folder does not list it, as when its prompt only started or
  // left nothing.
  app: App | null;
  // The prompt about the application that the page shows, if any, and those
  // before it.
  run: RunView | null;
  earlier: RunView[];
  // The folder's applications, this one among them.
  apps: App[];
  // Its picture, a PNG in base64, if it has one.
  picture: string | undefined;
  // The file of the application the session is on, or null.
  on: string | null;
  control: SessionControl;
  prompt: Prompt;
  // Holds the question an agent asks, or how the prompt ended, for what leads to
  // it.
  pointed: RefObject<HTMLElement | null>;
  // Told the prompt was sent again, and the id of its new run.
  onRetried: (run: string) => void;
  // Told the prompt is being closed where it is all there is.
  onLeft: () => void;
  // Told once the application has been archived or trashed.
  onChanged: () => void;
}) {
  // A question asked while the page is open is brought into sight. What the
  // page opened with, once the runs are read, is left where it is.
  const asker = run && askingAgent(run);
  const asking = run && asker?.asked ? `${run.id}\n${asker.id}\n${asker.asked.question}` : null;
  const { known } = prompt.agent;
  const seen = useRef<string | null | undefined>(undefined);
  useEffect(() => {
    if (!known) return;
    const had = seen.current;
    seen.current = asking;
    if (had !== undefined && asking !== null && asking !== had) pointed.current?.scrollIntoView({ block: "nearest" });
  }, [known, asking, pointed]);

  const { session, failed, failedStart } = control;
  const reports = reportsOn(session, folder.path, apps, file, run !== null && isLive(run.state));
  // Why a start failed is for the page of what was started.
  const elsewhere = failedStart !== null && (failedStart.folder !== folder.path || failedStart.file !== file);

  // One still being made has nothing to show or play yet.
  const making = run !== null && isLive(run.state) && run.new_app !== undefined;
  const head = app && !making && (
    <AppHead
      folder={folder}
      app={app}
      run={run}
      size={run === null ? "large" : isLive(run.state) ? "slim" : "beside"}
      apps={apps}
      picture={picture}
      on={on}
      control={control}
      onChanged={onChanged}
    />
  );
  return (
    <div className="stage is-app">
      <SessionNotices session={reports ? session : null} failed={elsewhere ? null : failed} />
      {(!head || app.file !== on) && <SessionPanel control={control} />}
      {run ? (
        <RunSection
          key={run.id}
          pointed={pointed}
          prompt={prompt}
          run={run}
          // It is stopped from the header and the bar.
          stops={false}
          earlier={earlier}
          onRetried={onRetried}
          onDismissed={app ? undefined : onLeft}
        >
          {head}
        </RunSection>
      ) : (
        <div className="run">
          <div className="run-box">
            {head}
            <EarlierRuns runs={earlier} />
          </div>
        </div>
      )}
    </div>
  );
}

// The application itself: its picture, its name and what drives its session.
function AppHead({
  folder,
  app,
  run,
  size,
  apps,
  picture,
  on,
  control,
  onChanged,
}: {
  folder: Folder;
  app: App;
  // The prompt about it that the page shows, or null.
  run: RunView | null;
  // How much of the page it takes: all of it, its top over how a prompt ended,
  // or one row over the agents at work.
  size: "large" | "beside" | "slim";
  apps: App[];
  picture: string | undefined;
  on: string | null;
  control: SessionControl;
  onChanged: () => void;
}) {
  const state = appState(control, folder.path, app, on);
  const controls = useRef<HTMLDivElement>(null);
  const pressed = useKeptFocus(controls);
  return (
    <article className={`appview is-${state.phase} is-${size}`} aria-label={app.name}>
      <div className="appview-art" aria-hidden="true" data-k="art">
        <Picture shot={picture} />
      </div>
      <div className="appview-side">
        <div className="appview-text">
          <h1 title={app.name}>{app.name}</h1>
          <p className="appview-caption" role="status">
            {state.says ?? (run && outcome(run))}
          </p>
        </div>
        {state.open && size !== "slim" && <CappedChip control={control} />}
        <div className="appview-controls" ref={controls} onClick={pressed}>
          {state.open ? (
            <>
              <RestartButton control={control} />
              <StopButton control={control} />
            </>
          ) : (
            <StartButton control={control} folder={folder.path} app={app} apps={apps} state={state} />
          )}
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
  );
}

// What a prompt that ended left of the application, or null when it left it as
// it was or its reply says so.
function outcome(run: RunView): string | null {
  if (run.files.length === 0) return null;
  if (run.state === "stopped") return "Stopped before it was finished. What was done so far is kept.";
  if (run.state !== "done") return null;
  return run.new_app === undefined ? null : "Your app is ready to play.";
}
