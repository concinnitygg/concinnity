<!-- Auto-generated - do not edit. -->

# BehaviorSource

The event that fires a [Behavior](Behavior.md).

## Values

- `"start"`: Fires once when the world starts.
- `"tick"`: Fires every tick.
- `{"timer": {...}}`: Fires when `interval` seconds have elapsed; with `repeat`, every `interval` seconds.
  - `interval`: A float. Seconds before the behavior fires. Defaults to `0.0`.
  - `repeat`: A boolean. `true` fires every `interval` seconds; `false` fires once. Defaults to `false`.
- `{"variable": "<name>"}`: Fires whenever the named world variable changes value.
- `{"enter": "<TriggerVolume name>"}`: Fires when something enters the named [`TriggerVolume`](TriggerVolume.md).
- `{"exit": "<TriggerVolume name>"}`: Fires when something leaves the named [`TriggerVolume`](TriggerVolume.md).
- `{"interact": "<name>"}`: Fires when the interact key is pressed on the named entity (a [Prop](Prop.md) declared `interactable`).
- `"spawned"`: Fires on an entity the tick after it spawns.
