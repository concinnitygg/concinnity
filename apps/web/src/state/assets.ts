// The assets an application is made of, as the sidebar lists them: grouped by
// what they are, a long group split by the area each is in, and searched by
// name.

// An asset as `apps/assets` reports it.
export interface Asset {
  type: string;
  // The name it declares, or the `<Type>#<n>` label the build gives one
  // without.
  id: string;
  named: boolean;
  // The model or mesh it shows, if it names one.
  shows: string | null;
  // The area of the project its file is in, if any.
  area: string | null;
  file: string;
}

// An asset's line in the sidebar.
export interface Row {
  id: string;
  label: string;
}

// The part of a group in one area, or in none.
export interface Part {
  area: string | null;
  rows: Row[];
}

export interface Group {
  name: string;
  count: number;
  // One part when the group is short enough to list whole.
  parts: Part[];
}

// The most assets a group lists without splitting them by area.
const WHOLE = 12;

const OTHER = "Other";

// The groups, in the order they are listed, and the asset types in each. A type
// in none is listed under `OTHER`.
const GROUPS: [string, string[]][] = [
  ["Scenes", ["Scene", "Screenshot"]],
  ["Cameras", ["Camera3D", "CameraShot", "CameraTrack"]],
  ["Lights", ["DirectionalLight", "LightRig", "PointLight", "RectAreaLight", "SpotLight"]],
  ["Reflections", ["PropReflectionProbe", "ReflectionProbe"]],
  [
    "Sky and weather",
    ["Atmosphere", "Cloud", "EnvironmentMap", "NightSky", "SkyRotation", "VolumetricFog", "Weather", "Wind"],
  ],
  [
    "Land and water",
    [
      "BlockType",
      "Dirt",
      "Grass",
      "Planet",
      "PlanetGround",
      "Room",
      "Sand",
      "Terrain",
      "VoxelChunk",
      "VoxelWorld",
      "WaterSurface",
    ],
  ],
  ["Props", ["InstancedProp", "Prefab", "Prop", "Spawner"]],
  ["Characters", ["CharacterModel", "CharacterSchema", "CharacterShape", "SkinnedMesh"]],
  ["Animations", ["Animation", "AnimationGraph"]],
  ["Models", ["Model", "SceneImport"]],
  ["Meshes", ["Mesh", "ProceduralMesh"]],
  ["Materials", ["Material", "MaterialPalette", "Surface"]],
  ["Textures", ["ColorLut", "CubemapTexture", "Texture"]],
  ["Shaders", ["SdfVolume", "Shader"]],
  ["Effects", ["Decal", "GlassPanel", "ParticleEmitter"]],
  ["Physics", ["PhysicsConfig", "PhysicsJoint", "PropBody", "RigidBody", "RollingDrive", "TriggerVolume"]],
  ["Sounds", ["AudioClip", "AudioCue", "AudioEmitter"]],
  ["Behaviors", ["Behavior"]],
  ["Variables", ["UiStateValues", "Variables"]],
  ["Controls", ["KeyBinding"]],
  ["Stories", ["Story", "StoryImport"]],
  [
    "Screens",
    [
      "Button",
      "Canvas",
      "Checkbox",
      "DebugHud",
      "FpsCounter",
      "Grid",
      "HitRegion",
      "Layout",
      "List",
      "LoadingOverlay",
      "MainMenu",
      "Menu",
      "Modal",
      "OptionSelect",
      "Panel",
      "Screen",
      "ScrollPanel",
      "Slider",
      "Sprite",
      "StatHud",
      "Tabs",
      "TextArea",
      "TextField",
      "TextLabel",
      "Toasts",
      "ValueSlider",
    ],
  ],
  ["Fonts", ["Font"]],
  ["Files", ["File"]],
  ["App settings", ["AppConfig", "BenchmarkConfig", "EngineDefaults", "GraphicsConfig", "StreamingConfig", "Window"]],
];

const GROUP_OF = new Map(GROUPS.flatMap(([name, types]) => types.map((type) => [type, name] as const)));

// The groups of `assets` that have any, with those whose name holds `search`
// alone when it is not blank.
export function groupsOf(assets: Asset[], search = ""): Group[] {
  const wanted = search.trim().toLowerCase();
  const groups = new Map<string, Asset[]>([...GROUPS.map(([name]) => name), OTHER].map((name) => [name, []]));
  for (const asset of assets) groups.get(GROUP_OF.get(asset.type) ?? OTHER)?.push(asset);
  return [...groups].flatMap(([name, all]) => {
    // Labeled before the search, so one reads the same whatever is searched.
    const labels = labelsOf(all);
    const split = all.length > WHOLE && new Set(all.map((asset) => asset.area)).size > 1;
    const parts = new Map<string | null, Row[]>();
    let count = 0;
    all.forEach((asset, i) => {
      const { id } = asset;
      const [short, full] = labels[i];
      if (wanted && ![id, short].some((text) => text.toLowerCase().includes(wanted))) return;
      const area = split ? asset.area : null;
      const rows = parts.get(area) ?? [];
      parts.set(area, rows);
      rows.push({ id, label: split ? short : full });
      count += 1;
    });
    return count > 0 ? [{ name, count, parts: [...parts].map(([area, rows]) => ({ area, rows })) }] : [];
  });
}

// What each of a group's assets is called: by its name in its area, and where
// the group is not split by area, in full when another has the same.
function labelsOf(assets: Asset[]): [string, string][] {
  const kinds = countOf(assets.map((asset) => asset.type));
  const short = assets.map((asset) => shortOf(asset, kinds.get(asset.type) === 1));
  const shared = countOf(short);
  return assets.map((asset, i) => [short[i], asset.named && shared.get(short[i]) !== 1 ? asset.id : short[i]]);
}

// `only` says it is the only one of its type, so the type tells it apart.
function shortOf({ type, id, named, shows, area }: Asset, only: boolean): string {
  const name = named ? id : shows;
  if (name === null) return only ? type : id;
  // What an area holds is named `<area>.<name>`.
  return area && name.startsWith(`${area}.`) ? name.slice(area.length + 1) : name;
}

function countOf(names: string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const name of names) counts.set(name, (counts.get(name) ?? 0) + 1);
  return counts;
}
