// The server's feed at `/events`, opened again after a pause whenever the
// connection drops. It is a WebSocket because a browser opens only about six
// HTTP connections to the server for all its tabs, and each holds its feed.

import { ApiError, rpc } from "./client";
import { pageToken } from "./token";
import type { FeedEvent } from "../state/feed";

export type Link = "connecting" | "live" | "unauthorized" | "lost";

const RETRY_MS = [500, 1000, 2000, 5000];

// A WebSocket carries no header of the page's own, so the token goes as a
// subprotocol beside the one the server picks.
function connect(): WebSocket {
  const token = pageToken();
  const protocols = ["concinnity", ...(token ? [`bearer.${token}`] : [])];
  return new WebSocket(`ws://${window.location.host}/events`, protocols);
}

// Whether the server refuses the page's token, which a WebSocket that did not
// open does not say.
async function refused(): Promise<boolean> {
  try {
    await rpc("feed/state-seq");
    return false;
  } catch (e) {
    return e instanceof ApiError && e.unauthorized;
  }
}

// Hand each event to `onEvent` until the returned function is called. A new
// connection starts again from the server's kept events, so `onEvent` is told
// with `fresh` before them.
export function follow(
  onEvent: (event: FeedEvent) => void,
  onLink: (link: Link, fresh: boolean) => void,
): () => void {
  let stopped = false;
  let attempt = 0;
  let socket: WebSocket | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const open = () => {
    onLink("connecting", false);
    let opened = false;
    socket = connect();
    socket.onopen = () => {
      opened = true;
      attempt = 0;
      onLink("live", true);
    };
    socket.onmessage = (message: MessageEvent<string>) => onEvent(JSON.parse(message.data) as FeedEvent);
    socket.onclose = () => void closed(opened);
  };

  const closed = async (opened: boolean) => {
    const unauthorized = !stopped && !opened && (await refused());
    if (stopped) return;
    if (unauthorized) {
      onLink("unauthorized", false);
      return;
    }
    onLink("lost", false);
    timer = setTimeout(open, RETRY_MS[Math.min(attempt++, RETRY_MS.length - 1)]);
  };

  open();
  return () => {
    stopped = true;
    clearTimeout(timer);
    socket?.close();
  };
}
