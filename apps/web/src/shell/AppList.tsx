// The open folder's applications in the sidebar, under the link to the page of
// them all: a row for each, which opens its page, with an arrow that expands it
// to its assets and a mark for how the prompt about it goes. The open one has the
// filter over its assets. The link has the mark of a row scrolled out of sight.

import { useEffect, useId, useRef, useState, type RefObject } from "react";
import { SignalMark } from "../shared/SignalMark";
import { Slide } from "../shared/Slide";
import { Turn } from "../shared/icons";
import { TabIcon } from "../shared/TabIcon";
import type { App } from "../state/apps";
import { isExpanded, type Expanded } from "../state/expanded";
import type { Folder } from "../state/folders";
import { appPath, homePath } from "../state/routes";
import { neediest, type AppSignal } from "../state/signal";
import { AssetFilter } from "./AssetFilter";
import { AssetList } from "./AssetList";
import { UNREAD, type Assets } from "./useAssets";
import { useSight } from "./useSight";

// What the page's search last asked the filter to hold, and how many times it
// has asked.
export interface Sought {
  text: string;
  n: number;
}

export interface AppListProps {
  folder: Folder | null;
  apps: App[];
  // The application whose page is open, or null.
  open: App | null;
  // Whether the page of them all is.
  home: boolean;
  // How the prompt about each goes, by file.
  signals: Map<string, AppSignal>;
  // Which show their assets, and those, by the address of each one's page.
  expanded: Expanded;
  assets: Record<string, Assets>;
  onToggle: (page: string) => void;
  sought: Sought;
  // Told when the filter takes the cursor and when it loses it.
  onTyping: (typing: boolean) => void;
}

export function AppList(props: AppListProps) {
  const { folder, apps, open, home, signals, expanded, assets, onToggle, sought, onTyping } = props;
  const list = useRef<HTMLUListElement>(null);
  const box = useRef<HTMLInputElement>(null);
  const at = folder && open && appPath(folder.id, open.file);
  // What the filter holds, which is of the open application alone.
  const [filter, setFilter] = useState({ at, text: "", n: sought.n });
  if (filter.n !== sought.n) setFilter({ at, text: sought.text, n: sought.n });
  else if (filter.at !== at) setFilter({ at, text: "", n: sought.n });

  const files = apps.map((app) => app.file);
  const read = at !== null && isRead(assets[at] ?? UNREAD);
  const sight = useSight(list, files, [...signals.keys()], open?.file ?? null, read, sought.n);
  const away = neediest(sight.hidden.flatMap((file) => signals.get(file) ?? []));

  // What the search asked for is shown with the cursor in the filter.
  const asked = useRef(sought.n);
  useEffect(() => {
    if (asked.current === sought.n) return;
    asked.current = sought.n;
    box.current?.focus({ preventScroll: true });
  }, [sought.n]);

  return (
    <>
      <a className="sidebar-link" href={homePath(folder?.id ?? null)} aria-current={home ? "page" : undefined}>
        <TabIcon tab="apps" />
        Apps
        {away && <RowMark signal={away} says={`${away.name}: ${away.says}`} />}
      </a>
      {folder && apps.length > 0 && (
        <ul
          ref={list}
          // Without its bullets Safari takes it for no list.
          role="list"
          className={`applist${sight.above ? " is-cut-above" : ""}${sight.below ? " is-cut-below" : ""}`}
          aria-label={`Apps in ${folder.name || folder.path}`}
        >
          {apps.map((app) => {
            const page = appPath(folder.id, app.file);
            const on = page === at;
            return (
              <AppRow
                key={page}
                app={app}
                page={page}
                on={on}
                expanded={isExpanded(expanded, page)}
                signal={signals.get(app.file)}
                assets={assets[page] ?? UNREAD}
                onToggle={() => onToggle(page)}
                box={on ? box : undefined}
                filter={on ? filter.text : ""}
                onFilter={(text) => setFilter((filter) => ({ ...filter, text }))}
                onTyping={onTyping}
              />
            );
          })}
        </ul>
      )}
    </>
  );
}

// Whether there is something to show of an application's assets, which slide
// open only then.
function isRead({ assets, failed }: Assets): boolean {
  return assets !== null || failed !== null;
}

function AppRow({
  app,
  page,
  on,
  expanded,
  signal,
  assets,
  onToggle,
  box,
  filter,
  onFilter,
  onTyping,
}: {
  app: App;
  // The address of its page, and whether that is open.
  page: string;
  on: boolean;
  expanded: boolean;
  signal: AppSignal | undefined;
  assets: Assets;
  onToggle: () => void;
  box: RefObject<HTMLInputElement | null> | undefined;
  filter: string;
  onFilter: (text: string) => void;
  onTyping: (typing: boolean) => void;
}) {
  const body = useId();
  const count = assets.assets?.length ?? 0;
  return (
    <li className={`applist-app${expanded ? " is-expanded" : ""}${on ? " is-open" : ""}`}>
      <div className="applist-row" data-app={app.file}>
        <button
          type="button"
          className="applist-turn"
          aria-expanded={expanded}
          aria-controls={body}
          aria-label={`Assets of ${app.name}`}
          onClick={onToggle}
        >
          <Turn />
        </button>
        <a className="applist-link" href={page} aria-current={on ? "page" : undefined}>
          <span className="applist-name" title={app.name}>
            {app.name}
          </span>
          {signal && <RowMark signal={signal} says={signal.says} />}
        </a>
      </div>
      <Slide id={body} open={expanded && isRead(assets)}>
        {count > 0 && (
          <Slide open={on}>
            <AssetFilter
              box={box}
              count={count}
              text={filter}
              shown={on && expanded}
              onText={onFilter}
              onTyping={onTyping}
            />
          </Slide>
        )}
        <AssetList name={app.name} assets={assets} search={filter} />
      </Slide>
    </li>
  );
}

// How a prompt goes, at the right of a row.
function RowMark({ signal, says }: { signal: AppSignal; says: string }) {
  return (
    <span className="row-mark" title={says}>
      <SignalMark signal={signal.signal} />
      <span className="sr-only">{says}</span>
    </span>
  );
}
