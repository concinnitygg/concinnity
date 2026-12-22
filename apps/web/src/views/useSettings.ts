// The settings form's data and changes, for all projects or for one. Those for
// all projects follow the feed; a project's are read from the server, again
// whenever the ones under them change.

import { useEffect, useState } from "react";
import { rpc, setSettings } from "../api/client";
import { useFeed } from "../state/context";
import { APPS_MOVED } from "../state/apps";
import { ALL_PROJECTS, type Described } from "../state/settings";
import { why } from "../utils";

export interface SettingsForm {
  // The settings in the scope asked for, or null until they are read.
  described: Described | null;
  failed: string | null;
  change: (name: string, value: unknown) => void;
  // Leave `name` to the value for all projects again.
  reset: (name: string) => void;
}

export function useSettings(scope: string): SettingsForm {
  const { state, know } = useFeed();
  const [read, setRead] = useState<{ scope: string; described: Described } | null>(null);
  const [failed, setFailed] = useState<{ scope: string; why: string } | null>(null);
  const all = scope === ALL_PROJECTS;
  const under = state.settings;

  useEffect(() => {
    let current = true;
    rpc<Described>("settings/get", { scope }).then(
      (described) => {
        if (!current) return;
        setRead({ scope, described });
        setFailed(null);
      },
      (e: unknown) => current && setFailed({ scope, why: why(e) }),
    );
    return () => {
      current = false;
    };
  }, [scope, under]);

  const set = async (params: { values?: Record<string, unknown>; reset?: string[] }) => {
    setFailed(null);
    try {
      if (all) {
        await know(() => setSettings(params.values ?? {}));
      } else {
        const described = await rpc<Described>("settings/set", { scope, ...params });
        // The cards name each application by its path, the folder included.
        if ("assets_dir" in (params.values ?? {}) || params.reset?.includes("assets_dir")) {
          window.dispatchEvent(new Event(APPS_MOVED));
        }
        // The person may have turned to another scope meanwhile.
        setRead((kept) => (kept && kept.scope !== scope ? kept : { scope, described }));
      }
    } catch (e) {
      setFailed({ scope, why: why(e) });
    }
  };

  const described = read?.scope === scope ? read.described : null;
  return {
    described: described && all && under ? { ...described, values: under } : described,
    failed: failed?.scope === scope ? failed.why : null,
    change: (name, value) => void set({ values: { [name]: value } }),
    reset: (name) => void set({ reset: [name] }),
  };
}
