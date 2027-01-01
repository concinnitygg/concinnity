// Formatting shared by the views.

const UNITS = ["B", "KB", "MB", "GB", "TB"];

// A size in bytes in the binary unit that reads best: "512 MB", "1.5 GB".
export function fmtBytes(bytes: number): string {
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < UNITS.length - 1) {
    value /= 1024;
    unit += 1;
  }
  const text = value >= 100 ? value.toFixed(0) : value.toFixed(1).replace(/\.0$/, "");
  return `${text} ${UNITS[unit]}`;
}

// How long something has run, in its two largest units: "42s", "12m 05s",
// "3h 07m", "2d 4h".
export function fmtUptime(ms: number): string {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(seconds / 60);
  const hours = Math.floor(minutes / 60);
  const days = Math.floor(hours / 24);
  const two = (n: number) => String(n).padStart(2, "0");
  if (days > 0) return `${days}d ${hours % 24}h`;
  if (hours > 0) return `${hours}h ${two(minutes % 60)}m`;
  if (minutes > 0) return `${minutes}m ${two(seconds % 60)}s`;
  return `${seconds}s`;
}

// The last part of a folder's path, whichever way its separators lean.
export function baseName(path: string): string {
  const parts = path.split(/[\\/]+/).filter(Boolean);
  return parts[parts.length - 1] ?? path;
}

// What went wrong, as a person reads it.
export function why(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

// The gap between a menu and its button.
const MENU_GAP = 6;

// The least room from the page's edge to a menu.
const MENU_MARGIN = 8;

// Where a menu `width` wide opens by its button, in a page `pageWidth` by
// `pageHeight`: under the button, or over it when there is more room there,
// its right edge on the button's, held inside the page. Past `tallest`, or the
// room it has with `margin` left at the page's edge, it scrolls.
export interface MenuPlace {
  left: number;
  side: { top?: number; bottom?: number; maxHeight: number };
}

export function placeMenu(
  button: { top: number; bottom: number; right: number },
  width: number,
  pageWidth: number,
  pageHeight: number,
  { margin = MENU_MARGIN, tallest = Infinity } = {},
): MenuPlace {
  const under = pageHeight - button.bottom - MENU_GAP - margin;
  const over = button.top - MENU_GAP - margin;
  const side =
    over > under
      ? { bottom: pageHeight - button.top + MENU_GAP, maxHeight: Math.min(over, tallest) }
      : { top: button.bottom + MENU_GAP, maxHeight: Math.min(under, tallest) };
  const left = Math.max(MENU_MARGIN, Math.min(button.right - width, pageWidth - width - MENU_MARGIN));
  return { left, side };
}
