// Holds which project folder the page has open, kept across reloads by the id
// the server gives it, and adds and removes folders through the server, folding
// the list each answers with into the feed's. A page's address opens the folder
// it names, and one that names none is given the open one's. The settings load
// over the folder opened from them, else that of the page they were opened over,
// whatever another tab has opened since.

import { useCallback, useEffect, useState, type ReactNode } from "react";
import { rpc } from "../api/client";
import { useRouter } from "../router";
import { useFeed } from "./context";
import { folderAt } from "./entry";
import { FolderContext } from "./folderContext";
import { OPEN_FOLDER_KEY, openFolder, type Added, type Folder, type Picked } from "./folders";
import { SETTINGS, folderOf, folderRoute, homePath, newPath, settled, within } from "./routes";

export function FolderProvider({ children }: { children: ReactNode }) {
  const { state, know } = useFeed();
  const folders = state.projects ?? [];
  const { path, entry, navigate, replace, openUnder } = useRouter();
  const [asked, setAsked] = useState(() => folderAt({ path, entry }) ?? readOpen());
  const [noDialog, setNoDialog] = useState<string | null>(null);

  // The folder the tab's place names, while it is listed.
  const named = folderAt({ path, entry });
  const routed = folders.some((folder) => folder.id === named) ? named : null;
  if (routed && routed !== asked) setAsked(routed);
  useEffect(() => {
    if (routed) keepOpen(routed);
  }, [routed]);

  const open = openFolder(folders, asked);
  const read = state.projects !== null;
  const shown = settled(path, open?.id ?? null);
  useEffect(() => {
    if (read && shown !== path) replace(shown);
  }, [read, shown, path, replace]);

  // Choosing another folder leads to the same page of it, or from an
  // application's to its home page. The settings stay open.
  const choose = useCallback(
    (id: string) => {
      setAsked(id);
      keepOpen(id);
      // The page may have moved on while the folder dialog was open.
      const now = window.location.pathname;
      if (within(now, SETTINGS)) return openUnder(id);
      if (folderOf(now) === id) return;
      navigate(folderRoute(now)?.asksNew ? newPath(id) : homePath(id));
    },
    [navigate, openUnder],
  );

  // Call `method`, fold the list it answers with in, and open what it added.
  const adding = async <T extends Added | Picked>(method: string, params?: unknown): Promise<T> => {
    let answered: T | null = null;
    await know(async () => {
      answered = await rpc<T>(method, params);
      return "folders" in answered ? { projects: answered.folders } : {};
    });
    const result = answered as T | null;
    if (!result) throw new Error(`${method} gave no answer`);
    if ("folder" in result) choose(result.folder.id);
    if ("outcome" in result && result.outcome === "unavailable") setNoDialog(result.why);
    return result;
  };

  const value = {
    folders,
    open,
    choose,
    pick: () => adding<Picked>("projects/pick"),
    add: (path: string) => adding<Added>("projects/add", { folder: path }),
    remove: async (folder: Folder) => {
      await know(async () => ({ projects: await rpc<Folder[]>("projects/remove", { folder: folder.path }) }));
    },
    noDialog,
  };
  return <FolderContext.Provider value={value}>{children}</FolderContext.Provider>;
}

function keepOpen(id: string) {
  try {
    localStorage.setItem(OPEN_FOLDER_KEY, id);
  } catch {
    // A page that may keep nothing still opens it until it reloads.
  }
}

function readOpen(): string | null {
  try {
    return localStorage.getItem(OPEN_FOLDER_KEY);
  } catch {
    return null;
  }
}
