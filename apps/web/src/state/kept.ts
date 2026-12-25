// A choice about the page kept in this browser, off until it is made.

export function isKept(key: string): boolean {
  try {
    return localStorage.getItem(key) !== null;
  } catch {
    return false;
  }
}

export function keep(key: string, on: boolean) {
  try {
    if (on) localStorage.setItem(key, "on");
    else localStorage.removeItem(key);
  } catch {
    // Without storage it is off again the next time.
  }
}
