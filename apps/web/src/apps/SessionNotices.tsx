// What went wrong in the session: why the last call about it failed, the
// errors it reports, and what it wrote if it crashed.

import { crashOutput, type SessionStatus } from "../state/feed";

export function SessionNotices({ session, failed }: { session: SessionStatus | null; failed: string | null }) {
  const errors = session?.errors ?? [];
  const output = crashOutput(session);
  return (
    <>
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
    </>
  );
}
