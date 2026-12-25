// What a new application can start from: the kinds, in the order shown, and the
// modifiers offered once one is picked, in groups. These lists are all there is
// to change. Picking a kind puts its sentence in the prompt and a modifier
// joins the sentence, which the person goes on from or replaces. The agent is
// told the kind's label; the modifiers reach it in the prompt's own text. A
// modifier is here only when the engine has the assets to do it well.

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

// `picked` with the kind `starter`: the modifiers the new kind offers too stay
// picked.
export function withStarter(picked: Picked, starter: Starter): Picked {
  const kept = GROUPS.flatMap((group) => offered(starter, group)).map((one) => one.label);
  return { starter, modifiers: picked.modifiers.filter((label) => kept.includes(label)) };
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

// The sentence `picked` makes: "A racing app in a desert at sunset with a
// timer, obstacles and music".
export function sentenceOf(picked: Picked): string {
  if (!picked.starter) return "";
  const said = modifiersOf(picked);
  const start = [picked.starter.sentence, ...said.filter((one) => one.joins).map((one) => one.say)].join(" ");
  const list = said.filter((one) => !one.joins).map((one) => one.say);
  const last = list.pop();
  if (!last) return start;
  return `${start} with ${list.length > 0 ? `${list.join(", ")} and ` : ""}${last}`;
}

// A modifier as it is added to a prompt the person has made their own.
function added({ say, joins }: Pick<Modifier, "say" | "joins">): string {
  return joins ? `, ${say}` : `, with ${say}`;
}

// Whether `text` ends with the words of `modifier`, in any case, and not with a
// longer word that ends as it does: "underwater" does not say "water".
function endsSaying(text: string, { say }: Modifier): boolean {
  const end = text.trimEnd().toLowerCase();
  const said = say.toLowerCase();
  return end.endsWith(said) && !/[\p{L}\p{N}]$/u.test(end.slice(0, end.length - said.length));
}

// A prompt's text, with the labels of the modifiers that were added to its
// end as it is, which alone are taken out of it again.
export interface Told {
  text: string;
  added: string[];
}

// The prompt once what is picked moves from `from` to `to`. Nothing the
// person typed is lost. An empty prompt takes the sentence of `to`. One that
// still begins with the sentence of `from` has that part made the sentence of
// `to`, and what was typed after it stays. In any other, the person's own by
// now, a modifier newly picked is added at the end, unless the end says it
// already, and one let go is taken out only if it was added so, where it was
// added last: the same words typed by the person stay.
export function retold(told: Told, from: Picked, to: Picked): Told {
  const { text } = told;
  if (text.trim() === "") return { text: sentenceOf(to), added: [] };
  const before = sentenceOf(from);
  const next = text.charAt(before.length);
  if (before !== "" && text.startsWith(before) && !/[\p{L}\p{N}]/u.test(next)) {
    return { text: sentenceOf(to) + text.slice(before.length), added: [] };
  }
  let now = text;
  let kept = told.added;
  for (const { label, ...modifier } of modifiersOf(from)) {
    if (to.modifiers.includes(label) || !kept.includes(label)) continue;
    kept = kept.filter((one) => one !== label);
    const words = added(modifier);
    const at = now.lastIndexOf(words);
    if (at >= 0) now = now.slice(0, at) + now.slice(at + words.length);
  }
  for (const modifier of modifiersOf(to)) {
    if (from.modifiers.includes(modifier.label) || endsSaying(now, modifier)) continue;
    now = now.trimEnd() + added(modifier);
    kept = [...kept, modifier.label];
  }
  return { text: now, added: kept };
}
