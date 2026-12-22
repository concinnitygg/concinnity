// The buttons that drive an application's session, on its card and on its
// page: Play, or Download for a tool its last start lacked, Restart and Stop.

import { phaseOf, type App } from "../state/apps";
import type { AppState, SessionControl } from "../views/useSession";

export function StartButton({
  control,
  folder,
  app,
  apps,
  state,
}: {
  control: SessionControl;
  // The path of the application's project folder, and the applications in it.
  folder: string;
  app: App;
  apps: App[];
  state: AppState;
}) {
  if (state.lacks) {
    return (
      <button
        type="button"
        className="session-start"
        aria-busy={control.downloading}
        disabled={state.blocked !== null}
        onClick={() => void control.download()}
      >
        {control.downloading ? "Downloading" : "Download"}
      </button>
    );
  }
  return (
    <button
      type="button"
      className="session-start"
      title={state.blocked ?? undefined}
      disabled={state.blocked !== null}
      onClick={() => void control.start(folder, app, apps, "play")}
    >
      Play
    </button>
  );
}

// Stops the open session and starts it again as it was. `mine` says the
// session is this button's to restart.
export function RestartButton({ control, mine }: { control: SessionControl; mine: boolean }) {
  const running = mine && phaseOf(control.session, control.busy) === "running";
  return (
    <button type="button" disabled={!running} onClick={() => void control.restart()}>
      Restart
    </button>
  );
}

// Stops the open session, which `mine` says is this button's to stop.
export function StopButton({ control, mine }: { control: SessionControl; mine: boolean }) {
  return (
    <button
      type="button"
      className="session-stop"
      disabled={!mine || control.busy !== null || control.session?.state === "stopping"}
      onClick={() => void control.stop()}
    >
      Stop
    </button>
  );
}
