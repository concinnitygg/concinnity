// What the server logs, live, newest first.

import { useState } from "react";
import { useFeed } from "../state/context";
import { fmtTime } from "../utils";
import { atLeast, LEVELS, type Level } from "./levels";

export function LogView() {
  const { state } = useFeed();
  const [level, setLevel] = useState<Level>("WARN");
  const [text, setText] = useState("");

  const needle = text.trim().toLowerCase();
  const lines = state.logs
    .filter((line) => atLeast(line.level, level))
    .filter((line) => !needle || `${line.target} ${line.message}`.toLowerCase().includes(needle))
    .reverse();

  return (
    <div className="page">
      <div className="row toolbar">
        <select value={level} onChange={(e) => setLevel(e.target.value as Level)} aria-label="Level">
          {LEVELS.map((l) => (
            <option key={l} value={l}>
              {l === "INFO" ? "Everything" : l === "WARN" ? "Warnings and errors" : "Errors"}
            </option>
          ))}
        </select>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Filter" />
        <span className="muted">{lines.length} lines</span>
      </div>
      <table className="log">
        <tbody>
          {lines.map((line) => (
            <tr key={line.seq} className={`level-${line.level.toLowerCase()}`}>
              <td className="muted">{fmtTime(line.at)}</td>
              <td>{line.level}</td>
              <td className="muted">{line.target}</td>
              <td className="message">{line.message}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {lines.length === 0 && <p className="muted">Nothing logged at this level yet.</p>}
    </div>
  );
}
