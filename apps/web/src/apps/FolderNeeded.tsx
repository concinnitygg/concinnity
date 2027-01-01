// What the home page has in place of the prompt for a new application while
// the open folder is no place for apps, such as the home folder, or no folder
// is open: one calm line on why, and how to pick or make another, with the
// folder picker every other place uses.

import { PathBox } from "../shared/PathBox";
import { useAddFolder } from "../shared/useAddFolder";
import { SETTINGS } from "../state/routes";

export function FolderNeeded({ why }: { why: string | null }) {
  const adding = useAddFolder();
  return (
    <section className="folder-needed" aria-label="Folder for your apps">
      <p>{why ? `${why} ` : ""}Pick or make a folder just for your apps.</p>
      <div className="folder-needed-row">
        <button type="button" className="button-accent" disabled={adding.busy} onClick={adding.start}>
          {adding.busy && adding.typing === null ? "Waiting for the folder picker..." : "Choose a folder..."}
        </button>
        <a href={`${SETTINGS}/folders`}>See your folders</a>
      </div>
      {adding.refused && (
        <p className="folder-menu-refused" role="alert">
          {adding.refused}
        </p>
      )}
      <PathBox adding={adding} />
    </section>
  );
}
