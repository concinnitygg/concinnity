// MCP clients: whether the server admits them, which have greeted it, and every
// tool call made, by them or by this page.

import { useState } from "react";
import { rpc } from "../api/client";
import { useFeed } from "../state/context";
import type { CallEntry, Source } from "../state/feed";
import { fmtDuration, fmtTime, why } from "../utils";

export function McpView() {
  const { state, server } = useFeed();
  const admitted = (state.config?.mcp as boolean | undefined) ?? server?.mcp ?? true;
  const [failed, setFailed] = useState<string | null>(null);

  const turn = async (on: boolean) => {
    setFailed(null);
    try {
      await rpc("config/set", { values: { mcp: on } });
    } catch (e) {
      setFailed(why(e));
    }
  };

  return (
    <div className="page">
      <section className="card">
        <h2>MCP</h2>
        <label className="switch">
          <input type="checkbox" checked={admitted} onChange={(e) => void turn(e.target.checked)} />
          {admitted ? "MCP clients are admitted" : "MCP clients are refused"}
        </label>
        <p className="muted">
          An agent reaches this server through <code>concinnity mcp</code>, which carries this
          server&apos;s token. Turning MCP off refuses every client that joins over HTTP.
        </p>
        {failed && <p className="error">{failed}</p>}
      </section>

      <section className="card">
        <h2>Clients</h2>
        {state.clients.length === 0 ? (
          <p className="muted">No MCP client has greeted this server since the page connected.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Client</th>
                <th>Version</th>
                <th>First seen</th>
                <th>Last seen</th>
              </tr>
            </thead>
            <tbody>
              {state.clients.map((c) => (
                <tr key={`${c.name} ${c.version}`}>
                  <td>{c.name}</td>
                  <td>{c.version}</td>
                  <td>{fmtTime(c.first)}</td>
                  <td>{fmtTime(c.last)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="card">
        <h2>Calls</h2>
        <Calls calls={state.calls} />
      </section>
    </div>
  );
}

type Shown = Source | "all";

function Calls({ calls }: { calls: CallEntry[] }) {
  const [shown, setShown] = useState<Shown>("all");
  const listed = calls.filter((c) => shown === "all" || c.source === shown).reverse();
  return (
    <>
      <div className="row toolbar">
        <select value={shown} onChange={(e) => setShown(e.target.value as Shown)} aria-label="Made by">
          <option value="all">Every client</option>
          <option value="mcp">MCP clients</option>
          <option value="ui">This page</option>
        </select>
      </div>
      {listed.length === 0 && <p className="muted">No calls yet.</p>}
      <ul className="calls">
        {listed.map((call) => (
          <Call key={call.id} call={call} />
        ))}
      </ul>
    </>
  );
}

function Call({ call }: { call: CallEntry }) {
  const answer = call.answer;
  const state = !answer ? "running" : answer.ok ? "ok" : "failed";
  return (
    <li className={`call is-${state}`}>
      <details>
        <summary>
          <span className="muted">{fmtTime(call.at)}</span>
          <span className="badge">{call.source === "mcp" ? "MCP" : "Page"}</span>
          <code>{call.name}</code>
          <span className="muted">{answer ? fmtDuration(answer.ms) : "running"}</span>
        </summary>
        <pre>{JSON.stringify(call.arguments, null, 2)}</pre>
        {answer && <pre>{JSON.stringify(answer.reply, null, 2)}</pre>}
      </details>
    </li>
  );
}
