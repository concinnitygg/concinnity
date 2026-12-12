// The result of one page method, read again whenever its method or params
// change.

import { useEffect, useState } from "react";
import { rpc } from "./client";

export interface Loaded<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
}

export function useRpc<T>(method: string, params?: unknown): Loaded<T> {
  const key = JSON.stringify([method, params ?? null]);
  const [state, setState] = useState<Loaded<T> & { key: string }>({
    key,
    data: null,
    error: null,
    loading: true,
  });

  // Back to loading the moment the key changes, so the last result never shows
  // under the new key.
  if (state.key !== key) {
    setState({ key, data: null, error: null, loading: true });
  }

  useEffect(() => {
    let current = true;
    const [m, p] = JSON.parse(key) as [string, unknown];
    rpc<T>(m, p ?? undefined).then(
      (data) => current && setState({ key, data, error: null, loading: false }),
      (e: unknown) =>
        current &&
        setState({ key, data: null, error: e instanceof Error ? e.message : String(e), loading: false }),
    );
    return () => {
      current = false;
    };
  }, [key]);

  return state;
}
