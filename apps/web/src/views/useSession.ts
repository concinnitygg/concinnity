// The session as the page drives it: start an application, stop or restart
// what is open, and install the tool an open was refused for lacking.

import { useState } from "react";
import { callTool, type Reply } from "../api/client";
import { missingTool, opens, type App, type Busy, type Mode } from "../state/apps";
import { useFeed } from "../state/context";
import type { SessionStatus } from "../state/feed";
import { why } from "../utils";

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
  const [busy, setBusy] = useState<Busy>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [last, setLast] = useState<Start | null>(null);
  const [missing, setMissing] = useState<string | null>(null);
  const [downloading, setDownloading] = useState(false);

  const act = async (kind: Busy, run: () => Promise<void>) => {
    setBusy(kind);
    setFailed(null);
    try {
      await run();
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(null);
    }
  };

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
    setDownloading(true);
    setFailed(null);
    let installed = false;
    try {
      const reply = await callTool("vendor-fetch", { name: missing });
      installed = reply.ok;
      if (!reply.ok) setFailed(reply.error ?? `${missing} did not install`);
    } catch (e) {
      setFailed(why(e));
    } finally {
      setDownloading(false);
    }
    if (installed) await run(last);
  };

  // Close the session and keep its report, which a later status no longer
  // carries.
  const stop = () =>
    act("close", () =>
      know(async () => {
        const reply = await callTool("session-close");
        if (!reply.ok) throw new Error(reply.error ?? "The session did not close");
        return { session: { ...reply, open: false } as unknown as SessionStatus };
      }),
    );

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
    downloading,
    start: (folder, app, apps, mode) => run({ folder, app, apps, mode }),
    download,
    stop,
    restart,
  };
}
