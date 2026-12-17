// The page's first screen: the demo's card, which shows its preview and plays
// it, benchmarks it, restarts it and stops it, over what the session says,
// beside the system panel, and at the page's foot the bar that asks an agent
// to build in a project. The scene draws in its own window.

import { useState } from "react";
import { callTool } from "../api/client";
import { AgentPanel } from "../components/AgentPanel";
import { HostPanel } from "../components/HostPanel";
import { PlayCard } from "../components/PlayCard";
import { useFeed } from "../state/context";
import type { SessionStatus } from "../state/feed";
import { why } from "../utils";
import {
  CARDS,
  DEMO,
  TAKEN,
  caption,
  cardPhase,
  crashOutput,
  missingNote,
  missingTool,
  phaseOf,
  restartable,
  type Busy,
  type Card,
  type Mode,
  type Run,
} from "./play";
import { useDemoPreview } from "./usePreview";

export function HomeView({
  run,
  onRun,
}: {
  // The last run a card had, which the page's shell keeps.
  run: Run | null;
  onRun: (run: Run) => void;
}) {
  const { state, know, link } = useFeed();
  const session = state.session;
  const preview = useDemoPreview(link === "live");
  const [busy, setBusy] = useState<Busy>(null);
  const [failed, setFailed] = useState<string | null>(null);
  // A shader tool the last open lacked, and how that open meant to run.
  const [missing, setMissing] = useState<{ component: string; mode: Mode } | null>(null);
  const [downloading, setDownloading] = useState(false);

  const open = session?.open === true;
  const phase = phaseOf(session, busy);
  const errors = session?.errors ?? [];
  const output = crashOutput(session);

  const canRestart = restartable(phase, busy);

  // Read the session as it stands now.
  const reread = () =>
    know(async () => ({ session: (await callTool("session-status")) as unknown as SessionStatus }), true);

  const start = async (card: Card, mode: Mode) => {
    onRun({ id: card.id, mode });
    setBusy("open");
    setFailed(null);
    setMissing(null);
    try {
      const reply = await callTool("session-open", {
        demo: true,
        ...(mode === "bench" ? { bench: true } : { play: true }),
      });
      const component = missingTool(reply);
      if (component) setMissing({ component, mode });
      else if (!reply.ok) setFailed(reply.error ?? "The session did not open");
      await reread();
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(null);
    }
  };

  // Install the tool the last open lacked, then open again as it meant to.
  const download = async (card: Card) => {
    if (!missing) return;
    setDownloading(true);
    setFailed(null);
    let installed = false;
    try {
      const reply = await callTool("vendor-fetch", { name: missing.component });
      installed = reply.ok;
      if (!reply.ok) setFailed(reply.error ?? `${missing.component} did not install`);
    } catch (e) {
      setFailed(why(e));
    } finally {
      setDownloading(false);
    }
    if (installed) await start(card, missing.mode);
  };

  // Close the session and keep its report, which a later status no longer
  // carries.
  const stop = async () => {
    setBusy("close");
    setFailed(null);
    try {
      await know(async () => {
        const reply = await callTool("session-close");
        if (!reply.ok) throw new Error(reply.error ?? "The session did not close");
        return { session: { ...reply, open: false } as unknown as SessionStatus };
      });
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(null);
    }
  };

  // Stop the session and open it again as it was.
  const restart = async () => {
    setBusy("open");
    setFailed(null);
    try {
      const reply = await callTool("session-restart");
      if (!reply.ok) setFailed(reply.error ?? "The session did not restart");
      await reread();
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <main className="home">
      <div className="stage">
        <div className="playcards">
          {CARDS.map((card) => {
            const mine = run?.id === card.id;
            const taken = open && !mine;
            const shown = cardPhase(card.id, run?.id ?? null, phase);
            const lacks = mine && !open && missing !== null;
            return (
              <PlayCard
                key={card.id}
                card={card}
                image={card.id === DEMO.id ? preview : null}
                phase={shown}
                running={mine ? run.mode : "play"}
                caption={
                  taken
                    ? TAKEN
                    : lacks
                      ? missingNote(missing.component, downloading)
                      : caption(shown, mine ? session : null)
                }
                // One session is open at a time.
                disabled={busy !== null || taken}
                onStart={(mode) => void start(card, mode)}
                onStop={() => void stop()}
                onRestart={mine && !taken && canRestart ? () => void restart() : undefined}
                download={lacks ? { busy: downloading, onClick: () => void download(card) } : undefined}
              />
            );
          })}
        </div>
        {failed && <p className="notice notice-error">{failed}</p>}
        {errors.length > 0 && (
          <ul className="notice notice-error">
            {errors.map((e) => (
              <li key={e.key}>
                {e.message}
                {e.count > 1 && <span className="muted"> x{e.count}</span>}
              </li>
            ))}
          </ul>
        )}
        {output && (
          <details className="notice notice-error crash-output">
            <summary>What the session wrote before it crashed</summary>
            <pre>{output}</pre>
          </details>
        )}
      </div>
      <HostPanel />
      <AgentPanel />
    </main>
  );
}
