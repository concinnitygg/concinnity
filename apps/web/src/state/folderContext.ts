import { createContext, useContext } from "react";
import type { Added, Folder, Picked } from "./folders";

export interface Folders {
  // Every project folder, in the order the server added them.
  folders: Folder[];
  // The one the page has open, or null while none is listed.
  open: Folder | null;
  choose: (id: string) => void;
  // Show the server's folder dialog, and add and open the folder picked.
  pick: () => Promise<Picked>;
  // Add and open the folder at `path`.
  add: (path: string) => Promise<Added>;
  // Take `folder` off the list; nothing in it is deleted.
  remove: (folder: Folder) => Promise<void>;
  // Why the server can show no folder dialog, once it has said so.
  noDialog: string | null;
}

const unready = () => Promise.reject(new Error("The folders are not read yet"));

export const FolderContext = createContext<Folders>({
  folders: [],
  open: null,
  choose: () => {},
  pick: unready,
  add: unready,
  remove: unready,
  noDialog: null,
});

export function useFolders(): Folders {
  return useContext(FolderContext);
}
