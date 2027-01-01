// Uploads from the prompt bar into one project folder: ask which names clash,
// send the rest one at a time, and let the user replace a clashing file or
// send a held one again. A batch keeps the folder it was picked for and is
// sent there alone, so switching projects hides it and never sends its files
// to another. Every change to the batch is made from the latest one, so
// answers landing in any order keep each other's results.

import { useEffect, useRef, useState } from "react";
import { rpc } from "../api/client";
import { upload } from "../api/upload";
import {
  answered,
  canResend,
  plan,
  sending,
  settleIn,
  shownFor,
  type Batch,
  type Clashes,
  type UploadItem,
  type UploadState,
} from "../state/upload";
import { why } from "../utils";

export interface Uploads {
  // The items of the batch picked for the folder shown.
  items: UploadItem[];
  // The extensions of the files the server adds, once it has said.
  extensions: string[] | null;
  // Whether any file is on its way, to whichever folder.
  busy: boolean;
  // Whether a held or clashing file may be sent again now.
  resendable: boolean;
  add: (files: File[]) => Promise<void>;
  // Send a held file again, or let a clashing one replace its namesake.
  resend: (name: string) => Promise<void>;
  clear: () => void;
}

// `blocked` says why no upload may start now, such as a prompt's run. Each file
// the server answers for is told to `onSent`.
export function useUpload(folder: string | null, blocked: string | null, onSent: () => void): Uploads {
  const [batch, setBatch] = useState<Batch | null>(null);
  const [extensions, setExtensions] = useState<string[] | null>(null);
  useEffect(() => {
    // Without the list the picker takes any file and the server refuses what
    // it does not add, so a failure here changes nothing else.
    rpc<string[]>("upload/extensions", {}).then(setExtensions, () => undefined);
  }, []);
  // The files of the batch by name, kept to send again later.
  const files = useRef(new Map<string, File>());
  const busy = sending(batch?.items ?? []);
  const resendable = canResend(busy, blocked);

  // Send `name` to `to`, replacing its namesake when `replacing`.
  const send = async (to: string, name: string, replacing: boolean) => {
    const settle = (state: UploadState, lines: string[]) =>
      setBatch((now) => settleIn(now, to, name, state, lines));
    const file = files.current.get(name);
    if (!file) {
      settle("failed", ["the file is gone; pick it again"]);
      return;
    }
    settle("sending", []);
    try {
      const sent = await upload(to, file, replacing);
      settle(answered(sent, replacing), sent.lines);
      onSent();
    } catch (e) {
      settle("failed", [why(e)]);
    }
  };

  const add = async (picked: File[]) => {
    if (!folder || picked.length === 0 || busy || blocked !== null) return;
    const to = folder;
    files.current = new Map(picked.map((file) => [file.name, file]));
    let clashes: Clashes;
    try {
      clashes = await rpc<Clashes>("upload/clashes", { folder: to, names: picked.map((file) => file.name) });
    } catch (e) {
      setBatch({ folder: to, items: picked.map((file) => ({ name: file.name, state: "failed", lines: [why(e)] })) });
      return;
    }
    const list = plan(picked, clashes, extensions);
    setBatch({ folder: to, items: list });
    // Each waiting file in turn, in the order picked.
    for (const item of list.filter((item) => item.state === "waiting")) {
      await send(to, item.name, false);
    }
  };

  const resend = async (name: string) => {
    if (!batch || batch.folder !== folder || !resendable) return;
    const item = batch.items.find((other) => other.name === name);
    if (!item || (item.state !== "clash" && item.state !== "held")) return;
    await send(batch.folder, name, item.state === "clash");
  };

  const clear = () => {
    files.current.clear();
    setBatch(null);
  };

  return { items: shownFor(batch, folder), extensions, busy, resendable, add, resend, clear };
}
