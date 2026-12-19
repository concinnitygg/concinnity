// The session as the page drives it: start an application, stop or restart
// what is open, and install the tool an open was refused for lacking.

import { useState } from "react";
import { callTool, type Reply } from "../api/client";
import { missingTool, opens, type App, type Busy, type Mode } from "../state/apps";
import { useFeed } from "../state/context";
import type { SessionStatus } from "../state/feed";
import { useAction } from "./useAction";
import { install } from "./vendor";

// An application the page asked to run, and how.
interface Start {
  folder: string;
  app: App;
  apps: App[];
  mode: Mode;
}

export interface SessionControl {
  session: SessionStatus | null;
  busy: Busy;
  failed: string | null;
  // The application being started, by its folder and file.
  starting: { folder: string; file: string } | null;
  // The tool the last start lacked, and what it was starting.
  missing: { component: string; folder: string; file: string } | null;
  downloading: boolean;
  start: (folder: string, app: App, apps: App[], mode: Mode) => Promise<void>;
  // Install the missing tool, then start again as asked.
  download: () => Promise<void>;
  stop: () => Promise<void>;
  restart: () => Promise<void>;
}

export function useSession(): SessionControl {
  const { state, know } = useFeed();
  const [failed, setFailed] = useState<string | null>(null);
  const [busy, act] = useAction<NonNullable<Busy>>(setFailed);
  const [downloading, fetching] = useAction<true>(setFailed);
  const [last, setLast] = useState<Start | null>(null);
  const [missing, setMissing] = useState<string | null>(null);

  // Read the session as it stands now.
  const reread = () =>
    know(async () => ({ session: (await callTool("session-status")) as unknown as SessionStatus }), true);

  const opened = async (reply: Reply) => {
    const component = missingTool(reply);
    if (component) setMissing(component);
    else if (!reply.ok) setFailed(reply.error ?? "The session did not open");
    await reread();
  };

  const run = async (asked: Start) => {
    setLast(asked);
    setMissing(null);
    await act("open", async () =>
      opened(
        await callTool("session-open", {
          project: asked.folder,
          ...opens(asked.app, asked.apps),
          [asked.mode]: true,
        }),
      ),
    );
  };

  const download = async () => {
    if (!missing || !last) return;
    if (await fetching(true, () => install(missing))) await run(last);
  };

  // Close the session and keep its report, which a later status no longer
  // carries.
  const stop = async () => {
    await act("close", () =>
      know(async () => {
        const reply = await callTool("session-close");
        if (!reply.ok) throw new Error(reply.error ?? "The session did not close");
        return { session: { ...reply, open: false } as unknown as SessionStatus };
      }),
    );
  };

  // Stop the session and open it again as it was.
  const restart = async () => {
    setLast(null);
    await act("open", async () => opened(await callTool("session-restart")));
  };

  const asked = last && { folder: last.folder, file: last.app.file };
  return {
    session: state.session,
    busy,
    failed,
    starting: busy === "open" ? asked : null,
    missing: missing && asked ? { component: missing, ...asked } : null,
    downloading: downloading !== null,
    start: (folder, app, apps, mode) => run({ folder, app, apps, mode }),
    download,
    stop,
    restart,
  };
}
