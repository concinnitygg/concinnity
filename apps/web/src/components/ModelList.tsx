// The models the picked program offers, to pick from: its default, then its
// own, then those a newer one replaced. A long list has a search over it. A
// model it does not list can be named.

import { useEffect, useRef, useState } from "react";
import type { Provider } from "../state/agent";
import { modelNamed, search, type Model } from "../state/models";

// The most models listed without a search.
const FEW = 8;

export function ModelList({
  provider,
  model,
  onPick,
}: {
  provider: Provider;
  model: string | null;
  onPick: (model: string | null) => void;
}) {
  const [typed, setTyped] = useState("");
  const list = useRef<HTMLDivElement>(null);
  // It opens with the picked model in sight.
  useEffect(() => {
    list.current?.querySelector('[aria-checked="true"]')?.scrollIntoView({ block: "nearest" });
  }, []);
  const { models } = provider.offers;
  const many = models.length > FEW;
  const text = typed.trim();
  const picked = model === null ? null : modelNamed(provider, model);
  const usual = modelNamed(provider, null);
  // A short list stays whole, as its field only names another.
  const { current, older, naming, enter } = search(models, typed, !many);
  // What Enter picks stays in sight as it changes.
  useEffect(() => {
    if (enter !== null) list.current?.querySelector(".is-next")?.scrollIntoView({ block: "nearest" });
  }, [enter]);
  const pick = (id: string | null) => {
    setTyped("");
    onPick(id);
  };
  const row = (m: Model) => (
    <Row key={m.id} name={m.name} about={m.about} on={picked === m} next={enter === m.id} onPick={() => pick(m.id)} />
  );
  const field = (
    <input
      type="search"
      className="agent-menu-search"
      aria-label={many ? "Search models" : "Another model's name"}
      placeholder={many ? "Search models" : "Another model's name"}
      value={typed}
      onChange={(e) => setTyped(e.target.value)}
      onKeyDown={(e) => {
        if (e.key !== "Enter" || enter === null) return;
        e.preventDefault();
        pick(enter);
      }}
    />
  );

  return (
    <>
      {many && field}
      <div ref={list} className="agent-menu-models" role="radiogroup" aria-label={`${provider.name} model`}>
        {!(many && text) && (
          <Row
            name="Default"
            about={usual ? `${usual.name}, what ${provider.name} runs by itself` : `What ${provider.name} runs by itself`}
            on={model === null}
            onPick={() => pick(null)}
          />
        )}
        {model !== null && !picked && !(many && text) && (
          <Row name={model} about={`Not in ${provider.name}'s list`} on onPick={() => pick(model)} />
        )}
        {current.map(row)}
        {older.length > 0 && <div className="agent-menu-head">Older models</div>}
        {older.map(row)}
        {naming && <Row name={`Use "${text}"`} about="A model by its full name" on={false} next={enter === text} onPick={() => pick(text)} />}
      </div>
      {!many && field}
    </>
  );
}

function Row({
  name,
  about,
  on,
  next = false,
  onPick,
}: {
  name: string;
  about: string;
  on: boolean;
  // Whether Enter in the search picks it.
  next?: boolean;
  onPick: () => void;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={on}
      className={`agent-menu-item${on ? " is-picked" : ""}${next ? " is-next" : ""}`}
      onClick={onPick}
    >
      <span className="agent-menu-words">
        <span className="agent-menu-model">{name}</span>
        <span className="agent-menu-about" title={about}>
          {about}
        </span>
      </span>
      {next && <span className="agent-menu-enter">Enter</span>}
      <span className="agent-menu-check" aria-hidden="true">
        {on ? "\u2713" : ""}
      </span>
    </button>
  );
}
