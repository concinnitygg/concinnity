// How the Settings view reads the server's declarations: the config's fields,
// and the engine settings the setting tools take.

import type { ToolInfo } from "../api/client";

// How a config setting is edited, as the server declares it.
export type FieldKind =
  | { type: "flag" }
  | { type: "maybe_flag" }
  | { type: "port" }
  | { type: "maybe_choice"; choices: readonly string[] }
  | { type: "folders" };

export interface Field {
  name: string;
  label: string;
  description: string;
  kind: FieldKind;
  live: boolean;
}

// The choice a select shows for a value that may be left to the default.
export const UNSET = "";

export function choiceOf(value: unknown): string {
  if (value === null || value === undefined) return UNSET;
  if (typeof value === "boolean") return value ? "on" : "off";
  return String(value);
}

// The value a select's choice stands for.
export function valueOf(kind: FieldKind, choice: string): unknown {
  if (choice === UNSET) return null;
  return kind.type === "maybe_flag" ? choice === "on" : choice;
}

// The engine settings a session takes, each a choice of the tool that sets it.
export interface EngineControls {
  quality: string[];
  views: string[];
  shows: string[];
}

export function engineControls(tools: ToolInfo[]): EngineControls {
  const choices = (tool: string, param: string): string[] =>
    tools.find((t) => t.name === tool)?.inputSchema.properties?.[param]?.enum ?? [];
  return {
    quality: choices("quality-set", "setting"),
    views: choices("view-set", "mode"),
    shows: choices("show-set", "flag"),
  };
}

// A setting key as a label: `graphics_quality` is "Graphics quality".
export function label(key: string): string {
  const words = key.replace(/[_-]+/g, " ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}
