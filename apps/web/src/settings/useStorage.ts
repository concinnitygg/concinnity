// What Concinnity keeps on the disk, measured when the settings show it and
// again after each thing cleared.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { clearKey, type Clear, type Usage } from "../state/storage";
import { why } from "../utils";

export interface Storage {
  // Null until it is measured.
  usage: Usage | null;
  // Why it was not measured.
  failed: string | null;
  // The last thing that was not cleared, the project it was of, and why.
  refused: { project: string; why: string } | null;
  // How many clears have ended, whether or not they cleared.
  ended: number;
  // What is being cleared now, by its key, or null.
  busy: string | null;
  // Clear a part of the project whose row is keyed `project`.
  clear: (clear: Clear, project: string) => Promise<void>;
}

export function useStorage(): Storage {
  const [usage, setUsage] = useState<Usage | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [refused, setRefused] = useState<Storage["refused"]>(null);
  const [busy, setBusy] = useState<string | null>(null);
  useEffect(() => {
    let current = true;
    rpc<Usage>("storage/usage").then(
      (measured) => {
        if (!current) return;
        setUsage(measured);
        setFailed(null);
      },
      (e: unknown) => current && setFailed(why(e)),
    );
    return () => {
      current = false;
    };
  }, []);

  const [ended, setEnded] = useState(0);
  const clear = async (clear: Clear, project: string) => {
    setBusy(clearKey(clear));
    setRefused(null);
    try {
      await rpc("storage/clear", clear);
    } catch (e) {
      setRefused({ project, why: why(e) });
    }
    // Measured again before the buttons come back, so none names a row that
    // is gone.
    try {
      setUsage(await rpc<Usage>("storage/usage"));
      setFailed(null);
    } catch (e) {
      setFailed(why(e));
    }
    setBusy(null);
    setEnded((n) => n + 1);
  };

  return { usage, failed, refused, ended, busy, clear };
}
