// Runs a Concinnity application in this page: fetches its blob files from
// `data/`, starts the world, and steps it once per animation frame until it
// stops. `concinnity_web.js` is the module wasm-bindgen writes for the player.
import init, { Player, blobsSpanned } from './concinnity_web.js';

async function fetchBlob(base, index, signal) {
  const response = await fetch(`${base}/data/${index}`, { signal });
  if (!response.ok) {
    throw new Error(`data/${index}: ${response.status} ${response.statusText}`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

// Start the application whose `data/` sits under `base`. Resolves once the
// world is running, to the player and a promise that resolves when it stops
// and rejects if a step fails.
export async function run(base = '.') {
  await init();
  const primary = await fetchBlob(base, 0);
  // One failed download cancels the rest.
  const downloads = new AbortController();
  const overflow = await Promise.all(
    Array.from({ length: blobsSpanned(primary) - 1 }, (_, i) => fetchBlob(base, i + 1, downloads.signal)),
  ).catch((error) => {
    downloads.abort();
    throw error;
  });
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
