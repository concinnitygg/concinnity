// The server's feed at `/events`, read with fetch so it can carry the token,
// and read again after a pause whenever the connection drops.

import { authorization } from "./client";
import { SseParser } from "./sse";
import type { FeedEvent } from "../state/feed";

export type Link = "connecting" | "live" | "unauthorized" | "lost";

const RETRY_MS = [500, 1000, 2000, 5000];

// Hand each event to `onEvent` until the returned function is called. A new
// connection starts again from the server's kept events, so `onEvent` is told
// with `fresh` before them.
export function follow(
  onEvent: (event: FeedEvent) => void,
  onLink: (link: Link, fresh: boolean) => void,
): () => void {
  const stop = new AbortController();
  let attempt = 0;

  const read = async () => {
    while (!stop.signal.aborted) {
      onLink("connecting", false);
      try {
        const response = await fetch("/events", {
          headers: authorization(),
          signal: stop.signal,
        });
        if (response.status === 401) {
          onLink("unauthorized", false);
          return;
        }
        if (!response.ok || !response.body) {
          throw new Error(`${response.status}`);
        }
        onLink("live", true);
        attempt = 0;
        const parser = new SseParser();
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          for (const data of parser.push(value)) {
            onEvent(JSON.parse(data) as FeedEvent);
          }
        }
      } catch {
        if (stop.signal.aborted) return;
      }
      onLink("lost", false);
      const pause = RETRY_MS[Math.min(attempt++, RETRY_MS.length - 1)];
      await new Promise((resume) => setTimeout(resume, pause));
    }
  };

  void read();
  return () => stop.abort();
}
