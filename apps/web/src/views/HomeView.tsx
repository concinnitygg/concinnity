// The page's first screen: the demo's card, which plays it, benchmarks it and
// stops it, over what the session says, beside the system panel. The scene
// draws in its own window.

import { useState } from "react";
import { callTool } from "../api/client";
import { HostPanel } from "../components/HostPanel";
import { PlayCard } from "../components/PlayCard";
import { useFeed } from "../state/context";
import type { SessionStatus } from "../state/feed";
import { why } from "../utils";
import {
  CARDS,
  TAKEN,
  caption,
  cardPhase,
  liveRun,
  phaseOf,
  sameRun,
  type Busy,
  type Card,
  type Mode,
  type Run,
} from "./play";

export function HomeView() {
  const { state, know } = useFeed();
  const session = state.session;
  // The last run a card had, started from this page or by another client.
  const [run, setRun] = useState<Run | null>(null);
  const [busy, setBusy] = useState<Busy>(null);
  const [failed, setFailed] = useState<string | null>(null);

  const open = session?.open === true;
  // An open session no card is on takes the last run's place too.
  const live = open ? liveRun(session) : null;
  if (open && !sameRun(live, run)) setRun(live);

  const phase = phaseOf(session, busy);
  const errors = session?.errors ?? [];

  const start = async (card: Card, mode: Mode) => {
    setRun({ id: card.id, mode });
    setBusy("open");
    setFailed(null);
    try {
      const reply = await callTool("session-open", {
        demo: true,
        ...(mode === "bench" ? { bench: true } : { play: true }),
      });
      if (!reply.ok) setFailed(reply.error ?? "The session did not open");
      await know(
        async () => ({ session: (await callTool("session-status")) as unknown as SessionStatus }),
        true,
      );
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(null);
    }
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

  return (
    <main className="home">
      <div className="stage">
        <div className="playcards">
          {CARDS.map((card) => {
            const mine = run?.id === card.id;
            const taken = open && !mine;
            const shown = cardPhase(card.id, run?.id ?? null, phase);
            return (
              <PlayCard
                key={card.id}
                card={card}
                phase={shown}
                running={mine ? run.mode : "play"}
                caption={taken ? TAKEN : caption(shown, mine ? session : null)}
                // One session is open at a time.
                disabled={busy !== null || taken}
                onStart={(mode) => void start(card, mode)}
                onStop={() => void stop()}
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
      </div>
      <HostPanel />
    </main>
  );
}
