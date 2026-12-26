// Reads something from the server, and again after a pause for as long as that
// fails.

const PAUSE_MS = 5000;

// Hands what `read` gives to `onRead`, or why it failed to `onFailed` each time it
// does, until the returned function is called.
export function readUntilDone<T>(
  read: () => Promise<T>,
  onRead: (value: T) => void,
  onFailed: (e: unknown) => void,
): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const go = () => {
    read().then(
      (value) => {
        if (!stopped) onRead(value);
      },
      (e: unknown) => {
        if (stopped) return;
        timer = setTimeout(go, PAUSE_MS);
        onFailed(e);
      },
    );
  };
  go();
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}
