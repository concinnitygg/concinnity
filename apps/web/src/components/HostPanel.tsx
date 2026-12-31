// The machine the server runs on and how the server is doing: the GPU a session
// renders on, the OS, CPU and memory, then the link and the errors logged. The
// header's menu and the settings' This computer tab show it, and it reads the
// machine again each time it is opened.

import { useEffect, type ReactNode } from "react";
import { cpuSummary, gpuSummary } from "../host/info";
import type { HostRead } from "../host/useHost";
import { useNow } from "../host/useNow";
import { useFeed } from "../state/context";
import { errorCount } from "../state/feed";
import { fmtBytes, fmtUptime } from "../utils";

const LINK = { live: "Connected", lost: "Reconnecting", connecting: "Connecting", unauthorized: "Locked out" };

export function HostPanel({ machine }: { machine: HostRead }) {
  const { host, reread } = machine;
  useEffect(reread, [reread]);
  const { state, link, server } = useFeed();
  const now = useNow();
  const gpu = host?.gpu;
  const errors = errorCount(state.logs);

  return (
    <div className="host">
      <section className="host-gpu">
        {!host ? (
          <div className="host-name muted">Reading the system...</div>
        ) : gpu ? (
          <>
            <div className="host-name">{gpu.name || "Unnamed GPU"}</div>
            <div className="muted">{gpuSummary(gpu)}</div>
            <div className="chips">
              {host.graphics_api && <span className="chip chip-accent">{host.graphics_api}</span>}
              {gpu.ray_tracing ? (
                <span className="chip chip-accent">Ray tracing</span>
              ) : (
                <span className="chip">
                  <s aria-hidden="true">Ray tracing</s>
                  <span className="sr-only">Ray tracing not supported</span>
                </span>
              )}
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
        <Row label="Errors">
          <span className={errors > 0 ? "error" : undefined}>{errors}</span>
        </Row>
      </dl>
    </div>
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
