// Adding a folder, where the page offers it: the server's folder dialog, or a
// box for its path once the server says it can show none, with why a folder
// was refused.

import { useState } from "react";
import { useFolders } from "../state/folderContext";
import type { Folder } from "../state/folders";
import { why } from "../utils";

export interface Adding {
  // Whether the dialog is open or a path is being checked.
  busy: boolean;
  // Why the last folder was refused, or null.
  refused: string | null;
  // Why no dialog can open, when the path box shows instead.
  typing: string | null;
  // Open the dialog, or the path box where there is no dialog.
  start: () => void;
  submit: (path: string) => void;
  stop: () => void;
}

export function useAddFolder(onAdded?: (folder: Folder) => void): Adding {
  const { pick, add, noDialog } = useFolders();
  const [busy, setBusy] = useState(false);
  const [refused, setRefused] = useState<string | null>(null);
  const [typing, setTyping] = useState(false);

  const run = async (step: () => Promise<Folder | null>) => {
    setBusy(true);
    setRefused(null);
    try {
      const folder = await step();
      if (folder) {
        setTyping(false);
        onAdded?.(folder);
      }
    } catch (e) {
      setRefused(why(e));
    } finally {
      setBusy(false);
    }
  };

  return {
    busy,
    refused,
    typing: typing ? (noDialog ?? "") : null,
    start: () => {
      if (noDialog) {
        setTyping(true);
        setRefused(null);
        return;
      }
      void run(async () => {
        const picked = await pick();
        if (picked.outcome === "unavailable") setTyping(true);
        return picked.outcome === "added" ? picked.folder : null;
      });
    },
    submit: (path) => void run(async () => (await add(path)).folder),
    stop: () => {
      setTyping(false);
      setRefused(null);
    },
  };
}
