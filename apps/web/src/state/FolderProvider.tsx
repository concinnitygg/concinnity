// Holds which project folder the page has open, kept across reloads by the id
// the server gives it, and adds and removes folders through the server, folding
// the list each answers with into the feed's. An application's address opens
// the folder it names.

import { useCallback, useEffect, useState, type ReactNode } from "react";
import { rpc } from "../api/client";
import { useRouter } from "../router";
import { useFeed } from "./context";
import { FolderContext } from "./folderContext";
import { OPEN_FOLDER_KEY, openFolder, type Added, type Folder, type Picked } from "./folders";
import { HOME, appRoute } from "./routes";

export function FolderProvider({ children }: { children: ReactNode }) {
  const { state, know } = useFeed();
  const folders = state.projects ?? [];
  const [asked, setAsked] = useState(readOpen);
  const [noDialog, setNoDialog] = useState<string | null>(null);
  const { path, navigate } = useRouter();

  // The folder of the application the address names, while it is listed.
  const named = appRoute(path)?.folder ?? null;
  const routed = folders.some((folder) => folder.id === named) ? named : null;
  if (routed && routed !== asked) setAsked(routed);
  useEffect(() => {
    if (routed) keepOpen(routed);
  }, [routed]);

  // Choosing another folder leaves an application's page, which is the open
  // folder's.
  const choose = useCallback(
    (id: string) => {
      setAsked(id);
      keepOpen(id);
      if (named && named !== id) navigate(HOME);
    },
    [named, navigate],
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
    open: openFolder(folders, asked),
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
