// The tool's config, kept in its file and edited from the form the server
// declares: the server's own settings, the agent the prompt runs, and the
// third-party tools the server installs.

import { useEffect, useState } from "react";
import { rpc } from "../api/client";
import { useRpc } from "../api/useRpc";
import { FieldRow, type Field } from "../components/FieldRow";
import { VendorSection } from "../components/VendorSection";
import type { AgentSettings, AgentStatus, Provider } from "../state/agent";
import { useFeed } from "../state/context";
import { why } from "../utils";

interface Described {
  fields: Field[];
  values: Record<string, unknown>;
}

export function SettingsView() {
  const { state, know } = useFeed();
  const described = useRpc<Described>("config/get");
  const [failed, setFailed] = useState<string | null>(null);
  const values = state.config ?? described.data?.values ?? {};
  const fields = described.data?.fields ?? [];
  const [providers, recheck] = usePrograms(values.agents as Record<string, AgentSettings> | undefined);

  const change = async (name: string, value: unknown) => {
    setFailed(null);
    try {
      await know(async () => {
        const changed = await rpc<Pick<Described, "values">>("config/set", { values: { [name]: value } });
        return { config: changed.values };
      });
    } catch (e) {
      setFailed(why(e));
    }
  };

  const rows = (section: Field["section"]) =>
    fields
      .filter((field) => field.section === section)
      .map((field) => (
        <FieldRow
          key={field.name}
          field={field}
          value={values[field.name]}
          providers={providers}
          onRecheck={recheck}
          onChange={(v) => void change(field.name, v)}
        />
      ));

  return (
    <main className="page">
      <header className="page-head">
        <h1>Settings</h1>
      </header>
      {described.error && <p className="notice notice-error">{described.error}</p>}
      {failed && <p className="notice notice-error">{failed}</p>}
      <section className="card form">{rows("general")}</section>
      <section className="card form" aria-labelledby="agent-heading">
        <h2 id="agent-heading" className="form-heading">
          Agent
        </h2>
        {rows("agent")}
      </section>
      <VendorSection>{rows("vendor")}</VendorSection>
    </main>
  );
}

// The agent programs the server knows, read again when a path changes, as a
// program may then be found where it was not, and when the person asks, as
// after installing one or signing in.
function usePrograms(settings: Record<string, AgentSettings> | undefined): [Provider[], () => void] {
  const [providers, setProviders] = useState<Provider[]>([]);
  const [asked, setAsked] = useState(0);
  const paths = JSON.stringify(Object.entries(settings ?? {}).map(([id, s]) => [id, s.path ?? null]));
  useEffect(() => {
    let current = true;
    rpc<AgentStatus>("agent/status", {}).then(
      (status) => current && setProviders(status.providers),
      () => current && setProviders([]),
    );
    return () => {
      current = false;
    };
  }, [paths, asked]);
  return [providers, () => setAsked((n) => n + 1)];
}
