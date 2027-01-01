// The pinned third-party components as the server lists them, read again
// after each install, and the install of one.

import { useEffect, useState } from "react";
import { callTool } from "../api/client";
import { useAction } from "../shared/useAction";
import { why } from "../utils";
import { fetchedNote, install, type Component } from "./vendor";

export interface Vendor {
  // Null until they are listed.
  components: Component[] | null;
  // Why they were not listed, or the last install failed.
  failed: string | null;
  // What the last install has to add, such as when an SDK applies.
  note: { text: string; error: boolean } | null;
  // The name of the component downloading now, or null.
  busy: string | null;
  download: (component: Component) => Promise<void>;
}

export function useVendor(): Vendor {
  const [components, setComponents] = useState<Component[] | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [note, setNote] = useState<Vendor["note"]>(null);
  const [busy, act] = useAction<string>(setFailed);
  // Bumped to list the components again.
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let current = true;
    callTool("vendor-list").then(
      (reply) => {
        if (!current) return;
        if (reply.ok) setComponents(reply.components as Component[]);
        else setFailed(reply.error ?? "The components could not be listed");
      },
      (e: unknown) => current && setFailed(why(e)),
    );
    return () => {
      current = false;
    };
  }, [revision]);

  const download = async (component: Component) => {
    setNote(null);
    await act(component.name, async () =>
      setNote(fetchedNote(component.name, await install(component.name, component.accept))),
    );
    setRevision((n) => n + 1);
  };

  return { components, failed, note, busy, download };
}
