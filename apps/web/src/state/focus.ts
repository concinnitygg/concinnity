// Keeping the keyboard in what is open over the page.

// Where Tab goes from stop `at` of `count` when the browser would leave them:
// round to the other end. Null when it moves within them by itself.
export function roundTo(at: number, count: number, back: boolean): number | null {
  if (count === 0) return null;
  if (back) return at <= 0 ? count - 1 : null;
  return at === count - 1 ? 0 : null;
}
