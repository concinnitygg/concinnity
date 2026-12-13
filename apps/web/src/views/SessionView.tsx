// The session: which project it opens, opening, stepping and closing it, what
// it reports, and what the reloads of its files did. The scene draws in its own
// window beside the page.

import { useState, type FormEvent } from "react";
import { callTool, rpc, type Reply } from "../api/client";
import { useFeed } from "../state/context";
import { reloads, type SessionStatus } from "../state/feed";
import { fmtTime, why } from "../utils";

export function SessionView() {
  const { state, server, know } = useFeed();
  const session = state.session;
  const [project, setProject] = useState("");
  const [file, setFile] = useState("");
  const [frames, setFrames] = useState(60);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);

  const chosen = project || server?.folder || "";
  const open = session?.open === true;
  // A session that ended by itself is closed to read its report.
  const closable = open || Boolean(session?.ended);

  // Run one tool, then read the session's status again.
  const run = async (name: string, args: Record<string, unknown> = {}) => {
    setBusy(true);
    setFailed(null);
    try {
      const reply: Reply = await callTool(name, args);
      if (!reply.ok) setFailed(reply.error ?? `${name} failed`);
      await know(async () => ({ session: (await callTool("session-status")) as unknown as SessionStatus }), true);
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(false);
    }
  };

  // Close the session and show its report, which a later status no longer
  // carries.
  const close = async () => {
    setBusy(true);
    setFailed(null);
    try {
      await know(async () => {
        const reply = await callTool("session-close");
        if (!reply.ok) throw new Error(reply.error ?? "session-close failed");
        return { session: { ...reply, open: false } as unknown as SessionStatus };
      });
    } catch (e) {
      setFailed(why(e));
    } finally {
      setBusy(false);
    }
  };

  const openSession = (e: FormEvent) => {
    e.preventDefault();
    const args: Record<string, unknown> = { project: chosen };
    if (file.trim()) args.file = file.trim();
    void run("session-open", args);
  };

  return (
    <div className="page">
      <section className="card">
        <h2>Project</h2>
        <ProjectPicker
          folders={state.projects ?? (server ? [server.folder] : [])}
          chosen={chosen}
          onChoose={setProject}
          disabled={open}
        />
      </section>

      <section className="card">
        <h2>Session</h2>
        <form className="row" onSubmit={openSession}>
          <label>
            File
            <input
              value={file}
              onChange={(e) => setFile(e.target.value)}
              placeholder="the project's application"
              disabled={open || busy}
            />
          </label>
          <button type="submit" disabled={open || busy || !chosen}>
            Open
          </button>
          <label>
            Frames
            <input
              type="number"
              min={1}
              value={frames}
              onChange={(e) => setFrames(Math.max(1, Number(e.target.value)))}
              disabled={!open || busy}
            />
          </label>
          <button type="button" onClick={() => void run("session-step", { frames })} disabled={!open || busy}>
            Step
          </button>
          <button type="button" onClick={() => void close()} disabled={!closable || busy}>
            Close
          </button>
        </form>
        {failed && <p className="error">{failed}</p>}
        <Status session={session} />
      </section>

      <section className="card">
        <h2>Reloads</h2>
        <Reloads />
      </section>
    </div>
  );
}

function ProjectPicker({
  folders,
  chosen,
  onChoose,
  disabled,
}: {
  folders: string[];
  chosen: string;
  onChoose: (folder: string) => void;
  disabled: boolean;
}) {
  const [adding, setAdding] = useState("");
  const [failed, setFailed] = useState<string | null>(null);

  const add = async (e: FormEvent) => {
    e.preventDefault();
    setFailed(null);
    try {
      const added = await rpc<{ folder: string }>("projects/add", { folder: adding.trim() });
      onChoose(added.folder);
      setAdding("");
    } catch (error) {
      setFailed(why(error));
    }
  };

  return (
    <>
      <div className="row">
        <select value={chosen} onChange={(e) => onChoose(e.target.value)} disabled={disabled}>
          {folders.map((folder) => (
            <option key={folder} value={folder}>
              {folder}
            </option>
          ))}
        </select>
      </div>
      <form className="row" onSubmit={add}>
        <input
          value={adding}
          onChange={(e) => setAdding(e.target.value)}
          placeholder="Another project's folder"
        />
        <button type="submit" disabled={!adding.trim()}>
          Add
        </button>
      </form>
      {failed && <p className="error">{failed}</p>}
    </>
  );
}

function Status({ session }: { session: SessionStatus | null }) {
  if (!session) return <p className="muted">Reading the session...</p>;
  const end = session.end ?? session.ended;
  const errors = session.errors ?? [];
  return (
    <>
      <dl className="facts">
        <dt>State</dt>
        <dd>{session.open ? "Open" : "Closed"}</dd>
        {session.world && (
          <>
            <dt>World</dt>
            <dd>{session.world}</dd>
          </>
        )}
        {session.graphics_api && (
          <>
            <dt>Graphics</dt>
            <dd>
              {session.graphics_api}
              {session.graphics_validation ? ", validated" : ""}
            </dd>
          </>
        )}
        {session.frame !== undefined && (
          <>
            <dt>Frames</dt>
            <dd>{session.frame}</dd>
          </>
        )}
        {end && (
          <>
            <dt>Ended</dt>
            <dd>{end}</dd>
          </>
        )}
      </dl>
      {errors.length > 0 && (
        <ul className="errors">
          {errors.map((e) => (
            <li key={e.key}>
              {e.message}
              {e.count > 1 && <span className="muted"> x{e.count}</span>}
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

const SHOWN_RELOADS = 20;

function Reloads() {
  const { state } = useFeed();
  const lines = reloads(state.logs).slice(-SHOWN_RELOADS).reverse();
  if (lines.length === 0) {
    return <p className="muted">Saving a file the open session reads reloads it, and shows here.</p>;
  }
  return (
    <ul className="lines">
      {lines.map((line) => (
        <li key={line.seq} className={`level-${line.level.toLowerCase()}`}>
          <span className="muted">{fmtTime(line.at)}</span> {line.message}
        </li>
      ))}
    </ul>
  );
}
