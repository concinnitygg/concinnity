// The small icon beside each category of the settings, by the category's id.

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
