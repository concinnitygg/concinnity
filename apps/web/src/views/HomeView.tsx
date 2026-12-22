// The home page, over the prompt: a card for each application in the open
// folder, under what went wrong in the session, then the folder's archive. A
// session that is on none of the cards is shown over them, to be stopped. At
// an address that names an application the folder does not have, it says so
// in place of the cards.

import { AppCards } from "../components/AppCards";
import { ArchivedApps } from "../components/ArchivedApps";
import { SessionNotices } from "../components/SessionNotices";
import { SessionPanel } from "../components/SessionPanel";
import type { Folder } from "../state/folders";
import { HOME } from "../state/routes";
import type { Apps } from "./useApps";
import type { Captures } from "./useCaptures";
import type { SessionControl } from "./useSession";

export function HomeView({
  folder,
  listed,
  pictures,
  on,
  control,
  missing,
}: {
  folder: Folder | null;
  listed: Apps;
  pictures: Captures;
  // The file of the application the session is on, or null.
  on: string | null;
  control: SessionControl;
  // Whether the address names an application the folder does not have.
  missing: boolean;
}) {
  const { apps, archived, reread } = listed;
  return (
    <div className="stage">
      <SessionNotices session={control.session} failed={control.failed} />
      {(missing || on === null) && <SessionPanel control={control} />}
      {missing ? (
        <p className="notice notice-warn">
          There is no app at this address. It may have been renamed, archived or removed.{" "}
          <a href={HOME}>See all apps</a>
        </p>
      ) : (
        folder && (
          <>
            <AppCards folder={folder} apps={apps} pictures={pictures} on={on} control={control} onChanged={reread} />
            <ArchivedApps folder={folder.path} archived={archived} onChanged={reread} />
          </>
        )
      )}
    </div>
  );
}
