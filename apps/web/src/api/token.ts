// The page's token. The server hands it over in the fragment, which no request
// carries: as the token itself (`#t=...`) in the address it prints, or as a
// one-time code (`#c=...`) in the page it opens, which the page swaps for the
// token. The page keeps it for the tab and clears the fragment from the
// address bar.

const KEY = "concinnity-token";

export interface Place {
  hash: string;
  pathname: string;
  search: string;
}

export interface Taken {
  token: string | null;
  // Whether the server refused the code the page was opened with.
  refused: boolean;
}

// The token a code is swapped for, or null when the server refuses it.
export type Swap = (code: string) => Promise<string | null>;

// The token `place` carries or swaps for, kept in `storage`, else the one kept
// before. Calls `clear` with the address to show once the fragment was read.
export async function takeToken(
  place: Place,
  storage: Pick<Storage, "getItem" | "setItem">,
  clear: (address: string) => void,
  swap: Swap,
): Promise<Taken> {
  const fragment = new URLSearchParams(place.hash.replace(/^#/, ""));
  const given = fragment.get("t");
  const code = fragment.get("c");
  if (!given && !code) {
    return { token: storage.getItem(KEY), refused: false };
  }
  clear(place.pathname + place.search);
  const token = given ?? (code ? await swap(code) : null);
  if (token) {
    storage.setItem(KEY, token);
  }
  return { token, refused: token === null };
}

// The server's answer to a code.
async function swapCode(code: string): Promise<string | null> {
  try {
    const response = await fetch("/claim", { method: "POST", body: code });
    return response.ok ? (await response.text()).trim() : null;
  } catch {
    return null;
  }
}

let taken: Taken = { token: null, refused: false };

// Read this tab's token, once, before the page renders.
export async function startToken(): Promise<void> {
  taken = await takeToken(
    window.location,
    window.sessionStorage,
    (address) => window.history.replaceState(null, "", address),
    swapCode,
  );
}

// This tab's token.
export function pageToken(): string | null {
  return taken.token;
}

// Whether the server refused the code this tab was opened with.
export function codeRefused(): boolean {
  return taken.refused;
}
