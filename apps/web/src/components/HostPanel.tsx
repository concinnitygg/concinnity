// The machine the server runs on and how the server is doing: the GPU a
// session renders on, the OS, CPU and memory, then the link, the session and
// the errors logged.

import type { ReactNode } from "react";
import { cpuSummary, gpuSummary } from "../host/info";
import { useHost } from "../host/useHost";
import { useNow } from "../host/useNow";
import { useFeed } from "../state/context";
import { errorCount } from "../state/feed";
import { baseName, fmtBytes, fmtUptime } from "../utils";

const LINK = { live: "Connected", lost: "Reconnecting", connecting: "Connecting", unauthorized: "Locked out" };

export function HostPanel() {
  const { state, link, server } = useFeed();
  const session = state.session;
  const host = useHost(link === "live", session?.graphics_api);
  const now = useNow();
  const gpu = host?.gpu;
  const errors = errorCount(state.logs);

  return (
    <aside className="host" aria-label="System">
      <section className="host-gpu">
        {!host ? (
          <div className="host-name muted">Reading the system...</div>
        ) : gpu ? (
          <>
            <div className="host-name">{gpu.name || "Unnamed GPU"}</div>
            <div className="muted">{gpuSummary(gpu)}</div>
            <div className="chips">
              {host.graphics_api && <span className="chip chip-accent">{host.graphics_api}</span>}
              <span className={gpu.ray_tracing ? "chip" : "chip chip-off"}>
                {gpu.ray_tracing ? "Ray tracing" : "No ray tracing"}
              </span>
            </div>
          </>
        ) : (
          <>
            <div className="host-name">No usable GPU</div>
            <div className="muted">Sessions on this machine run without a window.</div>
          </>
        )}
      </section>

      {host && (
        <dl className="host-rows">
          <Row label="System">
            {host.os} <span className="muted">{host.arch}</span>
          </Row>
          <Row label="Processor">{cpuSummary(host)}</Row>
          {host.memory !== null && <Row label="Memory">{fmtBytes(host.memory)}</Row>}
        </dl>
      )}

      <dl className="host-rows">
        <Row label="Server">
          <span className={`dot dot-${link}`} aria-hidden="true" />
          {LINK[link]}
          {server && <span className="muted"> v{server.version}</span>}
        </Row>
        {server && now !== null && <Row label="Uptime">{fmtUptime(now - server.started)}</Row>}
        <Row label="Session">
          {session?.open ? `Open: ${baseName(session.project ?? session.world ?? "")}` : "None"}
        </Row>
        <Row label="Errors">
          <span className={errors > 0 ? "error" : undefined}>{errors}</span>
        </Row>
      </dl>
    </aside>
  );
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="host-row">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}
