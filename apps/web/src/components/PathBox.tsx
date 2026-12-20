// Where a folder's path is typed, shown only when the server's machine can show
// no folder dialog. The server checks the path as it does a folder picked.

import { useState } from "react";
import type { Adding } from "../views/useAddFolder";

export function PathBox({ adding }: { adding: Adding }) {
  const [path, setPath] = useState("");
  if (adding.typing === null) return null;
  return (
    <form
      className="pathbox"
      onSubmit={(e) => {
        e.preventDefault();
        if (path.trim()) adding.submit(path.trim());
      }}
    >
      <p className="muted">
        This computer can't show a folder picker{adding.typing ? ` (${adding.typing})` : ""}. Type the folder's full
        path instead.
      </p>
      <div className="pathbox-row">
        <input
          aria-label="Folder path"
          placeholder="/path/to/my-games"
          autoFocus
          value={path}
          onChange={(e) => setPath(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              e.stopPropagation();
              adding.stop();
            }
          }}
        />
        <button type="submit" disabled={adding.busy || !path.trim()}>
          Add
        </button>
      </div>
    </form>
  );
}
