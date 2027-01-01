// The assets of an application in the sidebar: groups by what each is, closed
// until opened. A filter opens every group it finds something in.

import { useState, type ReactNode } from "react";
import { Turn } from "../shared/icons";
import { groupsOf, type Group } from "../state/assets";
import type { Assets } from "./useAssets";

export function AssetList({
  name,
  assets: { assets, problems, failed },
  search,
}: {
  // The application's.
  name: string;
  assets: Assets;
  // What the filter holds, or nothing.
  search: string;
}) {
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
    <div className="assets" role="group" aria-label={`Assets of ${name}`}>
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
    </div>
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
        <Turn />
        <span className="assets-name">{name}</span>
        <span className="assets-count">{count}</span>
      </button>
      {open && children}
    </div>
  );
}
