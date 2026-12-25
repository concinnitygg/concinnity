// The assets of the open application in the sidebar: a filter over groups by
// what each is, closed until opened. A filter opens every group it finds
// something in.

import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { groupsOf, type Group } from "../state/assets";
import type { Assets } from "../views/useAssets";

export interface Sought {
  text: string;
  n: number;
}

export function AssetList({
  assets: { assets, problems, failed },
  sought,
  onTyping,
}: {
  assets: Assets;
  // What the page's search last asked the filter to hold, and how many times
  // it has asked.
  sought: Sought;
  // Told when the filter takes the cursor and when it loses it.
  onTyping: (typing: boolean) => void;
}) {
  const [search, setSearch] = useState("");
  // One asked for before this application's page was open is another's.
  const [took, setTook] = useState(sought.n);
  const [first] = useState(sought.n);
  const box = useRef<HTMLInputElement>(null);
  if (sought.n !== took) {
    setTook(sought.n);
    setSearch(sought.text);
  }
  // What the search asked for is shown with the cursor in the filter.
  useEffect(() => {
    if (sought.n !== first) box.current?.focus();
  }, [sought.n, first]);
  const [open, setOpen] = useState<ReadonlySet<string>>(new Set());
  const searching = search.trim() !== "";
  const groups = groupsOf(assets ?? [], search);
  const fold = (key: string) => ({
    open: searching || open.has(key),
    // What a search opened stays open while it lasts.
    onToggle: () => {
      if (searching) return;
      const next = new Set(open);
      if (!next.delete(key)) next.add(key);
      setOpen(next);
    },
  });

  return (
    <>
      {assets && assets.length > 0 && (
        <SearchBox box={box} count={assets.length} search={search} onSearch={setSearch} onTyping={onTyping} />
      )}
      <nav className="assets" aria-label="Assets by type">
        {failed && (
          <p className="assets-note error" role="alert">
            The assets could not be read: {failed}
          </p>
        )}
        {!failed && problems.length > 0 && (
          <div className="assets-note error" role="alert">
            Some assets may be missing:
            {problems.map((problem, i) => (
              <p key={i}>{problem}</p>
            ))}
          </div>
        )}
        {groups.map((group) => (
          <Fold key={group.name} name={group.name} count={group.count} {...fold(group.name)}>
            <Parts group={group} fold={fold} />
          </Fold>
        ))}
        {assets && groups.length === 0 && (
          <p className="assets-note">{searching ? "No asset has that in its name" : "This app has no assets yet"}</p>
        )}
      </nav>
    </>
  );
}

function SearchBox({
  box,
  count,
  search,
  onSearch,
  onTyping,
}: {
  box: RefObject<HTMLInputElement | null>;
  count: number;
  search: string;
  onSearch: (search: string) => void;
  onTyping: (typing: boolean) => void;
}) {
  // One taken away with the cursor in it is told of no blur.
  useEffect(() => () => onTyping(false), [onTyping]);

  return (
    <input
      ref={box}
      type="search"
      className="assets-search"
      aria-label="Filter assets"
      placeholder={`Filter ${count} ${count === 1 ? "asset" : "assets"}`}
      value={search}
      onChange={(e) => onSearch(e.target.value)}
      onFocus={() => onTyping(true)}
      onBlur={() => onTyping(false)}
    />
  );
}

type FoldOf = (key: string) => { open: boolean; onToggle: () => void };

// What a group holds: its assets, or its areas when it is split by them.
function Parts({ group, fold }: { group: Group; fold: FoldOf }) {
  const split = group.parts.some((part) => part.area !== null);
  return group.parts.map(({ area, rows }) => {
    const list = (
      <ul key={area ?? ""}>
        {rows.map((row) => (
          <li key={row.id} className="assets-row" title={row.id}>
            {row.label}
          </li>
        ))}
      </ul>
    );
    if (!split) return list;
    // What is in no area is in the application's own files.
    const name = area ?? "Not in an area";
    return (
      <Fold key={area ?? ""} name={name} count={rows.length} inner {...fold(`${group.name}/${area ?? ""}`)}>
        {list}
      </Fold>
    );
  });
}

function Fold({
  name,
  count,
  inner = false,
  open,
  onToggle,
  children,
}: {
  name: string;
  count: number;
  // Whether it is in another.
  inner?: boolean;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}) {
  return (
    <div className={`assets-fold${inner ? " is-inner" : ""}`}>
      <button type="button" className="assets-head" aria-expanded={open} onClick={onToggle}>
        <svg className="assets-turn" width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
          <path d="M3 1l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
        </svg>
        <span className="assets-name">{name}</span>
        <span className="assets-count">{count}</span>
      </button>
      {open && children}
    </div>
  );
}
