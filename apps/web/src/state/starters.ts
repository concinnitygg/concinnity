// What a new application can start from, asked once New is pressed: the
// kinds, in the order shown, each with the extras offered once it is picked.
// This list is all there is to change. Picking a kind puts its sentence in
// the prompt and an extra joins the sentence, which the person goes on from
// or replaces. The agent is told the kind's label; the extras reach it in the
// prompt's own text. An extra is here only when the engine has the assets to
// do it well.

export interface Starter {
  label: string;
  // How the prompt begins.
  sentence: string;
  // What it can be made with, each worded to follow "with".
  extras: string[];
}

export const STARTERS: Starter[] = [
  {
    label: "Racing",
    sentence: "A racing app",
    extras: ["a timer", "obstacles", "a day and night cycle", "a big open map", "neon lights", "sound effects"],
  },
  {
    label: "Platformer",
    sentence: "A platformer",
    extras: ["things to collect", "a score to beat", "enemies", "low gravity", "a timer", "sound effects"],
  },
  {
    label: "Puzzle",
    sentence: "A puzzle app",
    extras: ["a timer", "a score to beat", "things to collect", "glowing lights", "fog", "sound effects"],
  },
  {
    label: "Explore a world",
    sentence: "A world to explore",
    extras: ["a day and night cycle", "a big open map", "water", "fog", "things to collect", "a spooky mood"],
  },
];

// What is picked for a new application: a kind, or none, and the extras
// picked with it, in the order they were.
export interface Picked {
  starter: Starter | null;
  extras: string[];
}

// The starter labeled `label`, or null.
export function starterOf(label: string | undefined): Starter | null {
  return STARTERS.find((one) => one.label === label) ?? null;
}

// `picked` with the kind `starter`, or none: the extras the new kind offers
// too stay picked.
export function withStarter(picked: Picked, starter: Starter | null): Picked {
  return { starter, extras: picked.extras.filter((extra) => starter?.extras.includes(extra)) };
}

// `picked` with `extra` picked if it was not, and let go if it was.
export function toggled(picked: Picked, extra: string): Picked {
  const had = picked.extras.includes(extra);
  const extras = had ? picked.extras.filter((one) => one !== extra) : [...picked.extras, extra];
  return { ...picked, extras };
}

// The sentence `picked` makes: "A racing app with a timer, obstacles and
// neon lights".
export function sentenceOf({ starter, extras }: Picked): string {
  if (!starter) return "";
  if (extras.length === 0) return starter.sentence;
  const last = extras[extras.length - 1];
  const list = extras.length === 1 ? last : `${extras.slice(0, -1).join(", ")} and ${last}`;
  return `${starter.sentence} with ${list}`;
}

// An extra as it is added to a prompt the person has made their own.
function added(extra: string): string {
  return `, with ${extra}`;
}

// Whether `text` ends with the words of `extra`, in any case, and not with a
// longer word that ends as it does: "underwater" does not say "water".
function endsSaying(text: string, extra: string): boolean {
  const end = text.trimEnd().toLowerCase();
  const said = extra.toLowerCase();
  return end.endsWith(said) && !/[\p{L}\p{N}]$/u.test(end.slice(0, end.length - said.length));
}

// A prompt's text, with the extras that were added to its end as it is,
// which alone are taken out of it again.
export interface Told {
  text: string;
  added: string[];
}

// The prompt once what is picked moves from `from` to `to`. Nothing the
// person typed is lost. An empty prompt takes the sentence of `to`. One that
// still begins with the sentence of `from` has that part made the sentence of
// `to`, and what was typed after it stays. In any other, the person's own by
// now, an extra newly picked is added at the end, unless the end says it
// already, and one let go is taken out only if it was added so, where it was
// added last: the same words typed by the person stay.
export function retold(told: Told, from: Picked, to: Picked): Told {
  const { text } = told;
  if (text.trim() === "") return { text: sentenceOf(to), added: [] };
  const before = sentenceOf(from);
  const next = text.charAt(before.length);
  if (before !== "" && text.startsWith(before) && !/[\p{L}\p{N}]/u.test(next)) {
    const after = sentenceOf(to);
    const rest = text.slice(before.length);
    return { text: after === "" ? rest.trimStart() : after + rest, added: [] };
  }
  let now = text;
  let kept = told.added;
  for (const extra of from.extras) {
    if (to.extras.includes(extra) || !kept.includes(extra)) continue;
    kept = kept.filter((one) => one !== extra);
    const at = now.lastIndexOf(added(extra));
    if (at >= 0) now = now.slice(0, at) + now.slice(at + added(extra).length);
  }
  for (const extra of to.extras) {
    if (from.extras.includes(extra)) continue;
    if (endsSaying(now, extra)) continue;
    now = now.trimEnd() + added(extra);
    kept = [...kept, extra];
  }
  return { text: now, added: kept };
}
