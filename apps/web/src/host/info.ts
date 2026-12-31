// The machine the server runs on, as `host/info` describes it, and how the
// panel words it.

import { fmtBytes } from "../utils";

export interface GpuInfo {
  name: string;
  vendor: string;
  // Dedicated VRAM, or the share of the machine's memory a unified GPU may use.
  memory: number | null;
  unified: boolean;
  ray_tracing: boolean;
}

export interface HostInfo {
  os: string;
  arch: string;
  cpu: string | null;
  cores: number;
  memory: number | null;
  graphics_api: string | null;
  graphics_apis: string[];
  gpu: GpuInfo | null;
}

// A GPU's vendor and memory on one line.
export function gpuSummary(gpu: GpuInfo): string {
  if (gpu.memory === null) return gpu.vendor;
  return `${gpu.vendor} · ${fmtBytes(gpu.memory)} ${gpu.unified ? "shared" : "VRAM"}`;
}

// A CPU's model and core count on one line, without the model when it is the
// GPU's too, as on an Apple chip.
export function cpuSummary(host: HostInfo): string {
  const cores = `${host.cores} ${host.cores === 1 ? "core" : "cores"}`;
  return host.cpu && host.cpu !== host.gpu?.name ? `${host.cpu} · ${cores}` : cores;
}
