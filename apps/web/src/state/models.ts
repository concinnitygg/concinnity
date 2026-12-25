// What an agent program offers to run, as it reports it: its models, and the
// effort, speed and thinking each one takes; and what is picked of them.

import type { AgentSettings, Provider } from "./agent";

// An effort or a speed: what the program calls it, and what the page does.
export interface Level {
  id: string;
  name: string | null;
  about: string | null;
}

export interface Model {
  id: string;
  // Its full name, when `id` is a short one.
  full: string | null;
  name: string;
  about: string;
  // Whether a newer model has taken its place.
  older: boolean;
  // Least first; empty when it takes no effort.
  efforts: Level[];
  // The effort it runs at when none is picked, when the program says: it may be
  // one that is not offered.
  effort: string | null;
  // The speeds it has beside the standard one.
  speeds: Level[];
  // The speed it runs at when none is picked, when not the standard one.
  speed: string | null;
  // Whether its thinking can be turned off.
  thinking: boolean;
}

export interface Offers {
  models: Model[];
  default_model: string | null;
}

// The speed every model has.
export const STANDARD: Level = { id: "default", name: "Standard", about: null };

// What a program runs, each null for its own default.
export interface Choice {
  model: string | null;
  effort: string | null;
  speed: string | null;
  thinking: boolean | null;
}

// The model of `provider` that `id` names, or its default for null; null when
// it does not list it.
export function modelNamed({ offers }: Provider, id: string | null): Model | null {
  const named = id ?? offers.default_model;
  if (named === null) return null;
  return offers.models.find((m) => m.id === named) ?? offers.models.find((m) => m.full === named) ?? null;
}

const unnamed = (id: string): Level => ({ id, name: null, about: null });

// The efforts `provider` takes with the model `id`. One it does not list may
// take any effort the program knows.
export function effortsOf(provider: Provider, id: string | null): Level[] {
  const model = modelNamed(provider, id);
  return model ? model.efforts : provider.efforts.map(unnamed);
}

// Whether `provider` could not list its models, so what they take is not known.
function unread({ offers }: Provider): boolean {
  return offers.models.length === 0;
}

// The options to show for `choice`: what its model takes, or, when that is not
// known, what is set, so it can be unset.
export function speedsOf(provider: Provider, { model, speed }: Choice): Level[] {
  if (unread(provider)) return speed && speed !== STANDARD.id ? [unnamed(speed)] : [];
  return modelNamed(provider, model)?.speeds ?? [];
}

export function switchesThinking(provider: Provider, { model, thinking }: Choice): boolean {
  return unread(provider) ? thinking === false : (modelNamed(provider, model)?.thinking ?? false);
}

// What `provider` runs with `settings`: what its model does not take is left
// out, as the server does, unless what it takes is not known.
export function choiceOf(provider: Provider | null, settings: AgentSettings): Choice {
  const id = settings.model ?? null;
  if (!provider) return { model: id, effort: null, speed: null, thinking: null };
  if (unread(provider)) {
    const { effort = null, speed = null, thinking = null } = settings;
    return { model: id, effort, speed, thinking };
  }
  const model = modelNamed(provider, id);
  const taken = (levels: Level[], level: string | undefined) => levels.find((l) => l.id === level)?.id ?? null;
  return {
    model: id,
    effort: taken(effortsOf(provider, id), settings.effort),
    speed: taken([STANDARD, ...(model?.speeds ?? [])], settings.speed),
    thinking: model?.thinking ? (settings.thinking ?? null) : null,
  };
}

const NAMES: Record<string, string> = { xhigh: "Extra high" };

// What the page calls `level`.
export function levelName({ id, name }: Level): string {
  return name ?? NAMES[id] ?? id.charAt(0).toUpperCase() + id.slice(1);
}

const names = (m: Model) => [m.name, m.id, m.full].map((name) => name?.toLowerCase());

// What the list shows for what is `typed`, and what Enter picks then.
export interface Search {
  // The models found, those a newer one replaced apart. One named in full comes
  // first, whichever it is.
  current: Model[];
  older: Model[];
  // Whether what is typed may be the full name of a model not listed: it is not
  // exactly the name of one that is.
  naming: boolean;
  // The id Enter picks: the first model shown, else the one named; null when
  // nothing is typed.
  enter: string | null;
}

// Look in `models` for those whose name, id or description has every word
// `typed`. When `whole`, all of them stay listed, as what is typed only names
// one.
export function search(models: Model[], typed: string, whole: boolean): Search {
  const words = typed.toLowerCase().split(/\s+/).filter(Boolean);
  const exact = models.find((m) => names(m).includes(words.join(" ")));
  const found = whole
    ? models
    : models.filter((m) => {
        const text = [...names(m), m.about.toLowerCase()].join(" ");
        return words.every((word) => text.includes(word));
      });
  const first = whole ? undefined : exact;
  const rest = found.filter((m) => m !== first);
  const current = [...(first ? [first] : []), ...rest.filter((m) => !m.older)];
  const older = rest.filter((m) => m.older);
  const picked = whole ? exact : (current[0] ?? older[0]);
  return {
    current,
    older,
    naming: words.length > 0 && !exact,
    enter: words.length > 0 ? (picked?.id ?? typed.trim()) : null,
  };
}

// What the prompt bar's button says is picked: the model, and what of its
// options was picked.
export function pickedLabel(provider: Provider, choice: Choice): { model: string; options: string } {
  const model = modelNamed(provider, choice.model);
  const effort = choice.effort && (effortsOf(provider, choice.model).find((e) => e.id === choice.effort) ?? unnamed(choice.effort));
  const speed = speedsOf(provider, choice).find((s) => s.id === (choice.speed ?? model?.speed));
  const options = [effort && levelName(effort), speed && levelName(speed), choice.thinking === false && "No thinking"];
  return { model: model?.name ?? choice.model ?? provider.name, options: options.filter(Boolean).join(", ") };
}
