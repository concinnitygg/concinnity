// What a new application can start from: the kinds, in the order shown, and the
// modifiers offered once one is picked, in groups. These lists are all there is
// to change. Picking a kind puts its sentence in the prompt and a modifier
// joins the sentence, which the person goes on from or replaces; letting one go
// takes out its words, while they are as they were put in. The agent is
// told the kind's label; the modifiers reach it in the prompt's own text. A
// modifier is here only when the engine has the assets to do it well.

import type { Draft, Span } from "./drafts";

export interface Starter {
  id: string;
  label: string;
  // How the prompt begins.
  sentence: string;
  // The path of its line icon, in a box of 24.
  icon: string;
  // The hue of its icon, in degrees. Every icon has the lightness and the
  // strength of color its theme gives (`wizard.css`), so none stands out.
  hue: number;
}

export const STARTERS: Starter[] = [
  {
    id: "racing",
    label: "Racing",
    sentence: "A racing app",
    icon: "M5 21V4M5 5h13l-3 4 3 4H5",
    hue: 25,
  },
  {
    id: "platformer",
    label: "Platformer",
    sentence: "A platformer",
    icon: "M3 20h6v-5h6v-5h6M6 11a2 2 0 1 0 .01 0",
    hue: 55,
  },
  {
    id: "marble",
    label: "Marble run",
    sentence: "A marble run",
    icon: "M12 4a5 5 0 1 0 .01 0M3 20c6 0 7-4 18-4",
    hue: 250,
  },
  {
    id: "puzzle",
    label: "Puzzle",
    sentence: "A puzzle app",
    icon: "M4 4h7v7H4zM13 4h7v7h-7zM13 13h7v7h-7z",
    hue: 300,
  },
  {
    id: "arcade",
    label: "Arcade",
    sentence: "A small arcade app",
    icon: "M4 7v7M20 10v7M12 10a2 2 0 1 0 .01 0",
    hue: 350,
  },
  {
    id: "adventure",
    label: "Adventure",
    sentence: "An adventure",
    icon: "M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z",
    hue: 85,
  },
  {
    id: "explore",
    label: "Explore a world",
    sentence: "A world to explore",
    icon: "M3 20 9 7l5 8 2-3 5 8z",
    hue: 150,
  },
  {
    id: "blocks",
    label: "Block world",
    sentence: "A world made of blocks",
    icon: "M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9",
    hue: 195,
  },
  {
    id: "story",
    label: "Story",
    sentence: "An interactive story",
    icon: "M12 6c-2-2-5-2-8-2v14c3 0 6 0 8 2 2-2 5-2 8-2V4c-3 0-6 0-8 2zM12 6v14",
    hue: 275,
  },
  {
    id: "showcase",
    label: "Show something",
    sentence: "A showcase for a 3D model",
    icon: "M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M12 8l4 2v4l-4 2-4-2v-4zM8 10l4 2 4-2M12 12v4",
    hue: 225,
  },
];

export interface Group {
  id: string;
  label: string;
  // Whether picking one of its modifiers lets go of another.
  one: boolean;
}

export const GROUPS: Group[] = [
  { id: "where", label: "Where", one: true },
  { id: "when", label: "When", one: true },
  { id: "mood", label: "Mood", one: true },
  { id: "view", label: "Seen from", one: true },
  { id: "play", label: "Goals and challenges", one: false },
  { id: "extra", label: "Extras", one: false },
];

export interface Modifier {
  // The id of its group.
  group: string;
  label: string;
  // Its words in the prompt: straight after the kind's sentence when it
  // `joins` that, else worded to follow "with".
  say: string;
  joins?: boolean;
  // The ids of the kinds it is offered for, or every kind when unset.
  kinds?: string[];
}

// Kinds that offer many of the same modifiers.
const MOVING = ["racing", "platformer", "marble", "adventure"];
const WORLDS = [...MOVING, "explore"];
const PLAYED = [...MOVING, "puzzle", "arcade"];

export const MODIFIERS: Modifier[] = [
  { group: "where", label: "Desert", say: "in a desert", joins: true, kinds: [...WORLDS, "story"] },
  { group: "where", label: "Grassy hills", say: "in grassy hills", joins: true, kinds: [...WORLDS, "story", "showcase"] },
  { group: "where", label: "Islands", say: "on islands in the sea", joins: true, kinds: [...WORLDS, "blocks", "story"] },
  { group: "where", label: "Small planet", say: "on a small planet", joins: true, kinds: ["racing", "marble", "adventure", "explore"] },
  { group: "where", label: "Indoors", say: "in a big hall", joins: true, kinds: ["platformer", "marble", "puzzle", "adventure", "story", "showcase"] },
  { group: "where", label: "Space", say: "among the stars", joins: true, kinds: ["platformer", "marble", "puzzle", "arcade", "story", "showcase"] },
  { group: "when", label: "Day", say: "by day", joins: true },
  { group: "when", label: "Sunset", say: "at sunset", joins: true },
  { group: "when", label: "Night", say: "at night", joins: true },
  { group: "when", label: "Day and night cycle", say: "a day and night cycle", kinds: [...WORLDS, "blocks", "showcase"] },
  { group: "mood", label: "Cheerful", say: "a cheerful look" },
  { group: "mood", label: "Calm", say: "a calm mood" },
  { group: "mood", label: "Spooky", say: "a spooky mood" },
  { group: "mood", label: "Neon", say: "neon lights" },
  { group: "view", label: "Through their eyes", say: "seen in first person", joins: true, kinds: ["racing", "adventure", "explore", "blocks"] },
  { group: "view", label: "Behind", say: "seen from behind", joins: true, kinds: MOVING },
  { group: "view", label: "Above", say: "seen from above", joins: true, kinds: ["racing", "marble", "puzzle", "arcade", "adventure"] },
  { group: "view", label: "The side", say: "seen from the side", joins: true, kinds: ["platformer", "arcade"] },
  { group: "play", label: "Timer", say: "a timer", kinds: PLAYED },
  { group: "play", label: "Score to beat", say: "a score to beat", kinds: PLAYED },
  { group: "play", label: "Things to collect", say: "things to collect", kinds: [...WORLDS, "puzzle", "blocks"] },
  { group: "play", label: "Obstacles", say: "obstacles", kinds: [...MOVING, "arcade"] },
  { group: "play", label: "Enemies", say: "enemies", kinds: ["platformer", "marble", "arcade", "adventure"] },
  { group: "play", label: "Moving platforms", say: "moving platforms", kinds: ["platformer", "marble"] },
  { group: "play", label: "Low gravity", say: "low gravity", kinds: WORLDS },
  { group: "play", label: "Several levels", say: "several levels", kinds: ["platformer", "marble", "adventure", "puzzle", "arcade"] },
  { group: "play", label: "Several endings", say: "several endings", kinds: ["story", "adventure"] },
  { group: "extra", label: "Big open map", say: "a big open map", kinds: ["racing", "adventure", "explore"] },
  { group: "extra", label: "Water", say: "water", kinds: [...WORLDS, "blocks", "showcase"] },
  { group: "extra", label: "Fog", say: "fog" },
  { group: "extra", label: "Drifting clouds", say: "drifting clouds", kinds: [...WORLDS, "blocks"] },
  { group: "extra", label: "Camera tour", say: "a camera tour", kinds: ["explore", "showcase"] },
  { group: "extra", label: "Sound effects", say: "sound effects" },
  { group: "extra", label: "Music", say: "music" },
  { group: "extra", label: "Main menu", say: "a main menu" },
];

// What ties the words of modifiers to a sentence and to each other.
const WITH = " with ";
const AND = " and ";
const COMMA = ", ";

// What is picked for a new application: a kind, or none, and the labels of the
// modifiers picked with it, in the order they were.
export interface Picked {
  starter: Starter | null;
  modifiers: string[];
}

// The starter labeled `label`, or null.
export function starterOf(label: string | undefined): Starter | null {
  return STARTERS.find((one) => one.label === label) ?? null;
}

// The modifiers of `group` offered for `starter`.
export function offered(starter: Starter, group: Group): Modifier[] {
  return MODIFIERS.filter((one) => one.group === group.id && (one.kinds?.includes(starter.id) ?? true));
}

// The modifiers picked, by group and then in the order they were picked.
function modifiersOf(picked: Picked): Modifier[] {
  const all = picked.modifiers.flatMap((label) => MODIFIERS.filter((one) => one.label === label));
  return GROUPS.flatMap((group) => all.filter((one) => one.group === group.id));
}

// `picked` with `modifier` picked if it was not, in place of any other of a
// group that takes one, and let go if it was.
export function toggled(picked: Picked, modifier: Modifier): Picked {
  const { label, group } = modifier;
  if (picked.modifiers.includes(label)) {
    return { ...picked, modifiers: picked.modifiers.filter((one) => one !== label) };
  }
  const one = GROUPS.some((g) => g.id === group && g.one);
  const rivals = one ? MODIFIERS.filter((m) => m.group === group).map((m) => m.label) : [];
  return { ...picked, modifiers: [...picked.modifiers.filter((had) => !rivals.includes(had)), label] };
}

// The sentence `picked` makes, and where the words of each pick are in it: "A
// racing app in a desert at sunset with a timer, obstacles and music".
function laid(picked: Picked): { text: string; spans: Span[] } {
  let text = "";
  const spans: Span[] = [];
  const put = (label: string, words: string) => {
    spans.push({ label, at: text.length, words });
    text += words;
  };
  if (!picked.starter) return { text, spans };
  put(picked.starter.label, picked.starter.sentence);
  const said = modifiersOf(picked);
  for (const one of said.filter((one) => one.joins)) put(one.label, ` ${one.say}`);
  const list = said.filter((one) => !one.joins);
  list.forEach((one, i) => {
    text += i === 0 ? WITH : i === list.length - 1 ? AND : COMMA;
    put(one.label, one.say);
  });
  return { text, spans };
}

export function sentenceOf(picked: Picked): string {
  return laid(picked).text;
}

const endOf = (span: Span) => span.at + span.words.length;

// `draft` with its text from `start` to `end` made `words`. A pick whose words
// that changes is let go, even one a letter now runs on from, as "app" in
// "apple"; the rest move with the text.
function spliced(draft: Draft, start: number, end: number, words: string): Draft {
  const text = draft.text.slice(0, start) + words + draft.text.slice(end);
  const by = words.length - (end - start);
  const runsOn = (at: number) => /^[\p{L}\p{N}]{2}$/u.test(text.slice(at - 1, at + 1));
  const spans = (draft.spans ?? [])
    .filter((one) => endOf(one) <= start || one.at >= end)
    .map((one) => (endOf(one) <= start ? one : { ...one, at: one.at + by }))
    .filter((one) => !runsOn(one.at) && !runsOn(endOf(one)));
  return { ...draft, text, spans };
}

// `draft` once the person makes its text `text`: a pick whose words they
// changed is let go, as those are theirs now, and all of them with the text.
export function typed(draft: Draft | undefined, text: string): Draft {
  if (!draft || text.trim() === "") return { text };
  const had = draft.text;
  const most = Math.min(had.length, text.length);
  let start = 0;
  while (start < most && had[start] === text[start]) start++;
  let same = 0;
  while (same < most - start && had[had.length - 1 - same] === text[text.length - 1 - same]) same++;
  return spliced(draft, start, had.length - same, text.slice(start, text.length - same));
}

// What is picked in `draft`: its kind, and the modifiers whose words are in its
// text as they were put there.
export function pickedOf(draft: Draft | undefined): Picked {
  const labels = (draft?.spans ?? []).map((one) => one.label);
  return {
    starter: starterOf(draft?.starter),
    modifiers: labels.filter((label) => MODIFIERS.some((one) => one.label === label)),
  };
}

// `draft` without the words of the pick `span`. One said after "with" takes
// what tied it to the text along: the comma or the "and" of its list, or the
// "with" when no other is left in it.
function without(draft: Draft, span: Span): Draft {
  const { text, spans = [] } = draft;
  const listed = (label: string) => MODIFIERS.some((one) => one.label === label && !one.joins);
  if (!listed(span.label)) return spliced(draft, span.at, endOf(span), "");
  const list = spans.filter((one) => listed(one.label));
  const between = (from: Span | undefined, to: Span | undefined) => from && to && text.slice(endOf(from), to.at);
  const i = list.indexOf(span);
  const [first, before, after] = [list[i - 2], list[i - 1], list[i + 1]];
  const lead = [`,${WITH}`, WITH, COMMA, AND].find((one) => text.slice(0, span.at).endsWith(one)) ?? "";
  const next = between(span, after);
  const ends = next !== COMMA && next !== AND;
  if (!ends && lead !== COMMA && lead !== AND) return spliced(draft, span.at, after.at, "");
  const cut = spliced(draft, span.at - lead.length, endOf(span), "");
  // The one before is now the last of the list.
  const last = ends && between(before, span) === AND && between(first, before) === COMMA;
  return last ? spliced(cut, endOf(first), before.at, AND) : cut;
}

// `draft` once what is picked in it becomes `to`. Nothing the person typed is
// lost. An empty prompt takes the sentence of `to`, and one that still has the
// sentence of its picks has that made the sentence of `to`, with what was typed
// round it kept. In any other, the person's own by now, the words of a pick let
// go are taken out, and a modifier newly picked is added at the end. A kind is
// let go before another is picked.
export function repicked(draft: Draft | undefined, to: Picked): Draft {
  const from = pickedOf(draft);
  const starter = to.starter?.label;
  const fresh = { ...laid(to), starter };
  if (!draft || draft.text.trim() === "") return fresh;

  const spans = draft.spans ?? [];
  const kind = spans.find((one) => one.label === from.starter?.label);
  const was = laid(from);
  const whole =
    kind &&
    draft.text.startsWith(was.text, kind.at) &&
    was.spans.every((one) => spans.some((had) => had.label === one.label && had.at === kind.at + one.at));
  if (whole) {
    const before = draft.text.slice(0, kind.at);
    const after = draft.text.slice(kind.at + was.text.length);
    const text = before + fresh.text + after;
    return {
      text: to.starter ? text : text.trimStart(),
      starter,
      spans: fresh.spans.map((one) => ({ ...one, at: one.at + kind.at })),
    };
  }

  let now: Draft = { ...draft, starter };
  for (const label of from.modifiers.filter((one) => !to.modifiers.includes(one))) {
    const span = now.spans?.find((one) => one.label === label);
    if (span) now = without(now, span);
  }
  const old = now.spans?.find((one) => one.label === from.starter?.label);
  if (old && !to.starter) {
    now = spliced(now, old.at, endOf(old), "");
    now = spliced(now, 0, now.text.length - now.text.trimStart().length, "");
  }
  const more = modifiersOf(to).filter((one) => !from.modifiers.includes(one.label));
  if (now.text.trim() === "") return more.length > 0 ? fresh : { text: "", starter, spans: [] };
  for (const one of more) {
    const text = now.text.trimEnd() + (one.joins ? "" : `,${WITH}`);
    const words = one.joins ? `, ${one.say}` : one.say;
    now = { ...now, text: text + words, spans: [...(now.spans ?? []), { label: one.label, at: text.length, words }] };
  }
  return now;
}
