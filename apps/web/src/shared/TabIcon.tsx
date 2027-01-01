// The page's small line icons, by name. A category of the settings has one
// under its id.

const PATHS: Record<string, string> = {
  // Sliders.
  general: "M2 5h6M12 5h2M2 11h2M8 11h6M10 3v4M6 9v4",
  // A spark.
  agent: "M8 2l1.5 4.5L14 8l-4.5 1.5L8 14l-1.5-4.5L2 8l4.5-1.5z",
  // A window with a play mark.
  apps: "M2 3h12v10H2zM6.8 5.8v4.4L10.4 8z",
  // An arrow out of a tray.
  export: "M8 10V2M5 5l3-3 3 3M2 10v4h12v-4",
  // A box.
  tools: "M8 2l6 3v6l-6 3-6-3V5zM2 5l6 3 6-3M8 8v6",
  // A drive.
  storage: "M2.5 9.5l1.6-6h7.8l1.6 6M2.5 9.5h11v3.5h-11zM10.5 11.3h1",
  // A magnifying glass.
  search: "M7 12A5 5 0 1 0 7 2a5 5 0 0 0 0 10zM10.6 10.6L14 14",
  // A plus.
  new: "M8 3v10M3 8h10",
  // A cog.
  settings:
    "M6.9 3.4L7.1 1.8L8.9 1.8L9.1 3.4L10.5 4L11.7 2.9L13.1 4.3L12 5.5L12.6 6.9L14.2 7.1L14.2 8.9L12.6 9.1L12 10.5L13.1 11.7L11.7 13.1L10.5 12L9.1 12.6L8.9 14.2L7.1 14.2L6.9 12.6L5.5 12L4.3 13.1L2.9 11.7L4 10.5L3.4 9.1L1.8 8.9L1.8 7.1L3.4 6.9L4 5.5L2.9 4.3L4.3 2.9L5.5 4zM8 10a2 2 0 1 0 0-4a2 2 0 0 0 0 4z",
  // A window with a bar at its side.
  sidebar: "M4 3h8a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2zM5 5.8v4.4",
  // A screen on a stand.
  computer: "M2 3h12v8H2zM6 14h4M8 11v3",
  // A flag.
  setup: "M3.5 14V2.5M3.5 3h8l-1.8 2.6L11.5 8.2h-8",
  // A folder.
  folders: "M2 4.5V12a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V6a1 1 0 0 0-1-1H8L6.5 3.5H3a1 1 0 0 0-1 1z",
};

export function TabIcon({ tab }: { tab: string }) {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
      <path
        d={PATHS[tab] ?? ""}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
