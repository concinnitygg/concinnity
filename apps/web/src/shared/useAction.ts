// What the user asked for, while it goes on.

import { useState } from "react";
import { why } from "../utils";

// What is going on now, or null, and how to do something as `kind`: whether it
// was done, with why not told to `setFailed`, which is cleared first.
export function useAction<K>(
  setFailed: (failed: string | null) => void,
): [K | null, (kind: K, run: () => Promise<unknown>) => Promise<boolean>] {
  const [busy, setBusy] = useState<K | null>(null);
  const act = async (kind: K, run: () => Promise<unknown>) => {
    setBusy(() => kind);
    setFailed(null);
    try {
      await run();
      return true;
    } catch (e) {
      setFailed(why(e));
      return false;
    } finally {
      setBusy(null);
    }
  };
  return [busy, act];
}
