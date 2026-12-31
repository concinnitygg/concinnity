import { describe, expect, it } from "vitest";
import { cpuSummary, gpuSummary, type GpuInfo, type HostInfo } from "./info";

const gpu: GpuInfo = {
  name: "Apple M3 Max",
  vendor: "Apple",
  memory: 48 * 1024 ** 3,
  unified: true,
  ray_tracing: true,
};

const host: HostInfo = {
  os: "macOS 26.2",
  arch: "aarch64",
  cpu: "Apple M3 Max",
  cores: 16,
  memory: 64 * 1024 ** 3,
  graphics_api: "Metal",
  graphics_apis: ["Metal"],
  gpu,
};

describe("gpuSummary", () => {
  it("words the memory by whether the GPU shares it", () => {
    expect(gpuSummary(gpu)).toBe("Apple · 48 GB shared");
    expect(gpuSummary({ ...gpu, vendor: "NVIDIA", unified: false, memory: 12 * 1024 ** 3 })).toBe(
      "NVIDIA · 12 GB VRAM",
    );
  });

  it("leaves out memory the driver did not report", () => {
    expect(gpuSummary({ ...gpu, vendor: "Other", memory: null })).toBe("Other");
  });
});

describe("cpuSummary", () => {
  it("names the model when the platform reports one", () => {
    expect(cpuSummary({ ...host, cpu: "AMD Ryzen 9 7950X" })).toBe("AMD Ryzen 9 7950X · 16 cores");
    expect(cpuSummary({ ...host, cpu: null, cores: 1 })).toBe("1 core");
  });

  it("leaves out the model when the GPU has the same name", () => {
    expect(cpuSummary(host)).toBe("16 cores");
  });
});
