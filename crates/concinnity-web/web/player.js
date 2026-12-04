// Runs a Concinnity application in this page: fetches its blob files and
// shipped shaders from `data/`, hands the player a GPU device for the canvas,
// starts the world, and steps it once per animation frame until it stops.
// `concinnity_web.js` is the module wasm-bindgen writes for the player.
import init, { Player, blobsSpanned, prepareGpu, useShippedShaders } from './concinnity_web.js';

async function fetchBlob(base, index, signal) {
  const response = await fetch(`${base}/data/${index}`, { signal });
  if (!response.ok) {
    throw new Error(`data/${index}: ${response.status} ${response.statusText}`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

// The engine programs an export compiled, or null when it shipped none or
// they did not download.
async function fetchShaders(base) {
  try {
    const response = await fetch(`${base}/data/shaders`);
    if (response.ok) {
      return new Uint8Array(await response.arrayBuffer());
    }
    if (response.status !== 404) {
      console.warn(`data/shaders: ${response.status} ${response.statusText}`);
    }
    return null;
  } catch (error) {
    console.warn('data/shaders did not download:', error);
    return null;
  }
}

// Hand the player a GPU device for `canvas`, which sizes its drawing buffer
// to the pixels the canvas covers. Without one, an application that draws
// refuses to start and one that draws nothing runs anyway.
async function prepareCanvas(canvas) {
  if (!canvas) {
    return;
  }
  if (!navigator.gpu) {
    console.warn('WebGPU is unavailable: this browser has none');
    return;
  }
  try {
    await prepareGpu(canvas);
  } catch (error) {
    console.warn('WebGPU is unavailable:', error);
  }
}

// Start the application whose `data/` sits under `base`, drawing into
// `canvas`. Resolves once the world is running, to the player and a promise
// that resolves when it stops and rejects if a step fails.
export async function run(base = '.', canvas = document.querySelector('canvas')) {
  await init();
  const shaders = fetchShaders(base);
  const primary = await fetchBlob(base, 0);
  // One failed download cancels the rest.
  const downloads = new AbortController();
  const overflow = await Promise.all(
    Array.from({ length: blobsSpanned(primary) - 1 }, (_, i) => fetchBlob(base, i + 1, downloads.signal)),
  ).catch((error) => {
    downloads.abort();
    throw error;
  });
  const shipped = await shaders;
  if (shipped) {
    useShippedShaders(shipped);
  }
  await prepareCanvas(canvas);
  const player = new Player();
  player.addBlob(primary);
  for (const blob of overflow) {
    player.addBlob(blob);
  }
  player.start();
  // A step that fails (a panic, which aborts the module) rejects `stopped`
  // instead of leaving it pending.
  const stopped = new Promise((resolve, reject) => {
    const frame = (now) => {
      try {
        if (player.frame(now)) {
          requestAnimationFrame(frame);
        } else {
          resolve();
        }
      } catch (error) {
        reject(error);
      }
    };
    requestAnimationFrame(frame);
  });
  return { player, stopped };
}
