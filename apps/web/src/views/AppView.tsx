// An application's own page: its picture, large, beside its name, how its
// session goes and the buttons that play, restart, stop and change it, then
// its own latest prompt, or the one going on now: its tasks while it runs, its
// question to answer, and once it ends what it changed, with its Undo. Change
// opens the prompt in a dialog over the page. A session on another
// application is shown over these, to be stopped.

import { useEffect, useRef } from "react";
import { AppMenu } from "../components/AppMenu";
import { CappedChip } from "../components/CappedChip";
import { Picture } from "../components/Picture";
import { RunSection } from "../components/RunSection";
import { RestartButton, StartButton, StopButton } from "../components/SessionButtons";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import { askingAgent, isLive, shownRunOf } from "../state/agent";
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
  onPrompt,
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
  // Open the prompt that changes the application.
  onPrompt: () => void;
  // Told once the application has been archived or trashed.
  onChanged: () => void;
}) {
  const state = appState(control, folder.path, app, on);
  const mine = app.file === on;
  const run = shownRunOf(prompt.agent.runs, app.file);
  // The prompt going on now may be about another application, which is named.
  const other = run?.app && run.app !== app.file ? run.app : null;
  const otherName = other && (apps.find((a) => a.file === other)?.name ?? baseName(other));
  // A prompt that starts while the page is open, and each question it then
  // asks, is brought into sight, as a small window may hold it under the
  // picture. What the page opened with, once the runs are read, is left
  // where it is.
  const shown = useRef<HTMLElement>(null);
  const started = run && isLive(run.state) ? run.id : null;
  const asker = run && askingAgent(run);
  const asking = run && asker?.asked ? `${run.id}\n${asker.id}\n${asker.asked.question}` : null;
  const { known } = prompt.agent;
  const seen = useRef<{ started: string | null; asking: string | null } | null>(null);
  useEffect(() => {
    if (!known) return;
    const had = seen.current;
    seen.current = { started, asking };
    if (!had) return;
    const fresh = (started !== null && started !== had.started) || (asking !== null && asking !== had.asking);
    if (fresh) shown.current?.scrollIntoView({ block: "nearest" });
  }, [known, started, asking]);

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
            <button type="button" aria-haspopup="dialog" onClick={onPrompt}>
              Change...
            </button>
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
      {run && <RunSection ref={shown} prompt={prompt} run={run} about={otherName} />}
    </div>
  );
}
