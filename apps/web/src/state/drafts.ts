// What was typed into a prompt bar and not sent, kept by what the bar was
// about, so closing a dialog by a slip or leaving a page loses nothing. A
// prompt for a new application keeps what was picked for it too.

export interface Draft {
  text: string;
  // The label of the starter picked, for a new application.
  starter?: string;
  // The extras picked with it.
  extras?: string[];
  // Those of them added to the end of the text as they are, when the text
  // was the person's own by then.
  added?: string[];
}

export type Drafts = Readonly<Record<string, Draft>>;

// The start of the key of every draft about an application of `folder`.
function appsOf(folder: string | null): string {
  return `${folder ?? ""}\napp `;
}

// The key of the draft about the application in `file` of `folder`, or about
// a new application there with no `file`.
export function draftKey(folder: string | null, file?: string): string {
  return file === undefined ? `${folder ?? ""}\nnew` : `${appsOf(folder)}${file}`;
}

// `drafts` with `draft` at `key`. Null, or a draft with nothing in it, takes
// the one there away.
export function withDraft(drafts: Drafts, key: string, draft: Draft | null): Drafts {
  const { [key]: had, ...rest } = drafts;
  const empty = draft?.text === "" && draft.starter === undefined && draft.extras === undefined;
  if (draft === null || empty) {
    return had === undefined ? drafts : rest;
  }
  return { ...rest, [key]: draft };
}

// `drafts` without those about applications of `folder` that are not among
// `files`, the ones it still has. The same object when none goes.
export function withoutGone(drafts: Drafts, folder: string | null, files: string[]): Drafts {
  const start = appsOf(folder);
  const gone = (key: string) => key.startsWith(start) && !files.includes(key.slice(start.length));
  if (!Object.keys(drafts).some(gone)) return drafts;
  return Object.fromEntries(Object.entries(drafts).filter(([key]) => !gone(key)));
}
