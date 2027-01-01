// The search, in a dialog: one box over what it finds among the open folder's
// applications, the open application's assets and the settings, a group for
// each. The arrow keys move through what is found, Enter or a click opens one,
// and Escape closes the dialog.

import { useEffect, useId, useState } from "react";
import { useSettings } from "../settings/useSettings";
import { Modal } from "../shared/Modal";
import { TabIcon } from "../shared/TabIcon";
import type { App } from "../state/apps";
import type { Asset } from "../state/assets";
import type { Folder } from "../state/folders";
import { find, stepped, type Hit, type Target } from "../state/search";
import { ALL_PROJECTS, OWN_TABS, type Field } from "../state/settings";

const NO_FIELDS: Field[] = [];

export function SearchModal({
  folder,
  apps,
  app,
  assets,
  onOpen,
  onClose,
}: {
  // The open folder and its applications.
  folder: Folder | null;
  apps: App[];
  // The application whose page is open, or null, and its assets.
  app: App | null;
  assets: Asset[];
  // Open what was picked. The dialog is closed first.
  onOpen: (target: Target) => void;
  onClose: () => void;
}) {
  const { described } = useSettings(ALL_PROJECTS);
  const [typed, setTyped] = useState("");
  // The hit the keys are on, counted through every group.
  const [index, setIndex] = useState(0);
  const id = useId();
  const found = find(typed, {
    folder,
    apps,
    app,
    assets,
    tabs: [...(described?.tabs ?? []), ...OWN_TABS],
    fields: described?.fields ?? NO_FIELDS,
  });
  const hits = found.flatMap((group) => group.hits);
  const on = Math.min(index, hits.length - 1);
  const optionId = (at: number) => `${id}-${at}`;
  const open = (hit: Hit | undefined) => {
    if (!hit) return;
    onClose();
    onOpen(hit.target);
  };

  // One the keys reach out of sight is brought into it.
  useEffect(() => {
    document.getElementById(`${id}-${on}`)?.scrollIntoView({ block: "nearest" });
  }, [id, on]);

  let count = 0;
  return (
    <Modal title="Search" className="is-search" plain onClose={onClose}>
      <div className="search-top">
        <TabIcon tab="search" />
        <input
          className="search-box"
          role="combobox"
          aria-label="Search apps, assets and settings"
          aria-expanded
          aria-controls={`${id}-list`}
          aria-activedescendant={hits.length > 0 ? optionId(on) : undefined}
          aria-autocomplete="list"
          placeholder="Search apps, assets and settings"
          autoComplete="off"
          spellCheck={false}
          autoFocus
          value={typed}
          onChange={(e) => {
            setTyped(e.target.value);
            setIndex(0);
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown" || e.key === "ArrowUp") {
              e.preventDefault();
              setIndex(stepped(on, e.key === "ArrowDown" ? 1 : -1, hits.length));
            } else if (e.key === "Enter" && !e.nativeEvent.isComposing) {
              e.preventDefault();
              open(hits[on]);
            }
          }}
        />
        <button type="button" className="search-key" aria-label="Close" onClick={onClose}>
          Esc
        </button>
      </div>
      <div className="search-list" id={`${id}-list`} role="listbox" aria-label="Found">
        {found.map((group, i) => (
          <div
            key={group.name}
            role="group"
            aria-label={group.name}
            aria-describedby={group.more > 0 ? `${id}-more-${i}` : undefined}
          >
            <div className="search-group" aria-hidden="true">
              {group.name}
            </div>
            {group.hits.map((hit) => {
              const at = count++;
              return (
                <div
                  key={hit.key}
                  id={optionId(at)}
                  role="option"
                  aria-selected={at === on}
                  className={`search-hit${at === on ? " is-on" : ""}`}
                  // Not its entering, which a list scrolled under a still mouse causes too.
                  onPointerMove={() => setIndex(at)}
                  onClick={() => open(hit)}
                >
                  <TabIcon tab={hit.icon} />
                  <Label hit={hit} length={typed.trim().length} />
                  <span className="search-hint">{hit.hint}</span>
                  {at === on && (
                    <span className="search-key" aria-hidden="true">
                      Enter
                    </span>
                  )}
                </div>
              );
            })}
            {group.more > 0 && (
              <div className="search-more" id={`${id}-more-${i}`}>
                {group.more} more, keep typing
              </div>
            )}
          </div>
        ))}
      </div>
      <p className="search-none" role="status">
        {hits.length === 0 && "Nothing has that in its name"}
      </p>
      <div className="search-foot" aria-hidden="true">
        <span>
          <span className="search-key">{"\u2191"}</span>
          <span className="search-key">{"\u2193"}</span>
          Move
        </span>
        <span>
          <span className="search-key">Enter</span>
          Open
        </span>
        <span>
          <span className="search-key">Esc</span>
          Close
        </span>
      </div>
    </Modal>
  );
}

// A hit's name, with the `length` letters that were typed marked in it.
function Label({ hit: { label, at }, length }: { hit: Hit; length: number }) {
  if (at < 0 || length === 0) return <span className="search-name">{label}</span>;
  return (
    <span className="search-name">
      {label.slice(0, at)}
      <b>{label.slice(at, at + length)}</b>
      {label.slice(at + length)}
    </span>
  );
}
