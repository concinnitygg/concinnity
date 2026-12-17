// Files dropped or picked onto the prompt bar, on their way into the project:
// which ones wait, which one is sending, and how each went. The server adds
// each to the project's application as `cn add` would.

// The largest file the server takes, as it says in `MAX_FILE`.
export const MAX_FILE = 512 * 1024 * 1024;

// A `held` file met a busy server and waits for the user to send it again;
// a `clash` one waits for the user to say it may replace the file of its name.
export type UploadState = "waiting" | "sending" | "added" | "clash" | "held" | "skipped" | "failed";

export interface UploadItem {
  name: string;
  state: UploadState;
  // What the add changed, a line each, or why it failed.
  lines: string[];
}

// What `upload/clashes` says of the names asked about.
export interface Clashes {
  clashes: string[];
  refused: Record<string, string>;
  // Names left out, such as the app's own file, and why, in a line.
  skipped?: Record<string, string>;
}

// The extension of the file `name`, lowercase and without the dot.
function extension(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
}

// Whether the server adds a file of the name `name`, going by the extensions
// it takes; with none known yet, every name goes, and the server decides.
export function takes(name: string, extensions: string[] | null): boolean {
  return extensions === null || extensions.includes(extension(name));
}

// The file picker's `accept` for `extensions`: any file while they are unknown.
export function accept(extensions: string[] | null): string | undefined {
  return extensions?.map((ext) => `.${ext}`).join(",");
}

// The files picked at once for one project folder, and how each went.
export interface Batch {
  folder: string;
  items: UploadItem[];
}

// The items of `batch` shown for the project `folder`: none for another
// project's batch, so nothing of it can be replaced there.
export function shownFor(batch: Batch | null, folder: string | null): UploadItem[] {
  return batch && batch.folder === folder ? batch.items : [];
}

// `batch` with its item `name` changed to `state` and `lines`, when it is
// still the batch for `folder`: an update made from the latest batch, so
// updates landing in any order keep each other's results.
export function settleIn(
  batch: Batch | null,
  folder: string,
  name: string,
  state: UploadState,
  lines: string[] = [],
): Batch | null {
  return batch && batch.folder === folder ? { folder, items: settle(batch.items, name, state, lines) } : batch;
}

// What a file sent becomes once the server has answered: added, refused as a
// clash, held for a busy server (a clash stays one, to replace later), or
// failed.
export function answered(sent: { ok: boolean; clash: boolean; busy: boolean }, replacing: boolean): UploadState {
  if (sent.ok) return "added";
  if (sent.clash) return "clash";
  if (sent.busy) return replacing ? "clash" : "held";
  return "failed";
}

// Whether a held or clashing file may be sent again now: not while files are
// on their way, nor while uploads are `blocked`.
export function canResend(busy: boolean, blocked: string | null): boolean {
  return !busy && blocked === null;
}

// Why a prompt or an undo waits: `reason`, else files on their way in.
export function waitFor(reason: string | null, uploading: boolean): string | null {
  return reason ?? (uploading ? "Files are being added; wait until they are in" : null);
}

// The items for `files`, each waiting, skipped as a kind of file the server
// does not add, failed before it is sent, or holding for the user to say it may
// replace the file of its name.
export function plan(
  files: { name: string; size: number }[],
  clashes: Clashes,
  extensions: string[] | null = null,
): UploadItem[] {
  const seen = new Set<string>();
  return files.map(({ name, size }) => {
    const failed = (why: string): UploadItem => ({ name, state: "failed", lines: [why] });
    const skip = clashes.skipped?.[name];
    if (skip !== undefined) return { name, state: "skipped", lines: [skip] };
    if (!takes(name, extensions)) {
      return { name, state: "skipped", lines: ["not a kind of file a project takes"] };
    }
    if (seen.has(name)) return failed("picked twice");
    seen.add(name);
    if (name in clashes.refused) return failed(clashes.refused[name]);
    if (size > MAX_FILE) return failed(`larger than ${MAX_FILE / 1024 / 1024} MiB`);
    if (clashes.clashes.includes(name)) {
      return { name, state: "clash", lines: ["A file of this name is already in the project"] };
    }
    return { name, state: "waiting", lines: [] };
  });
}

// `items` with the one named `name` changed to `state` and `lines`.
export function settle(items: UploadItem[], name: string, state: UploadState, lines: string[] = []): UploadItem[] {
  return items.map((item) => (item.name === name ? { name, state, lines } : item));
}

// The next item to send, if any.
export function next(items: UploadItem[]): UploadItem | undefined {
  return items.find((item) => item.state === "waiting");
}

// Whether any item is still on its way.
export function sending(items: UploadItem[]): boolean {
  return items.some((item) => item.state === "waiting" || item.state === "sending");
}

// What `items` came to, in a few words: why, when the one file was skipped.
export function tally(items: UploadItem[]): string {
  if (items.every((item) => item.state === "skipped")) {
    return items.length === 1 ? items[0].lines[0] : `Skipped ${items.length} files`;
  }
  const added = items.filter((item) => item.state === "added").length;
  const skipped = items.filter((item) => item.state === "skipped").length;
  const failed = items.filter((item) => item.state === "failed").length;
  const parts = [`${added} of ${items.length} added`];
  const held = items.filter((item) => item.state === "held").length;
  if (held > 0) parts.push(`${held} to send again`);
  if (skipped > 0) parts.push(`${skipped} skipped`);
  if (failed > 0) parts.push(`${failed} failed`);
  return parts.join(", ");
}
