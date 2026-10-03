# HandCraft

Real-time hand and upper-body gesture control for **Minecraft Java Edition**, using
only a webcam. No gloves, no sensors, no controllers.

```
Human movement -> webcam -> normalized landmarks -> features -> gesture recognition
  -> temporal reasoning -> context -> semantic action -> safe input control -> Minecraft
```

## Status

Phases 0 of 19 complete. Nothing can control Minecraft yet — this is the environment,
configuration and verification layer.

| Phase | Scope | State |
|---|---|---|
| 0 | Environment, config, doctor, models | **done** |
| 1 | Reference harvest + license audit | next |
| 2–9 | Capture, tracking, filters, gestures, temporal engine, SafetyManager | |
| 10 | Calibration + HandCraft Academy tutorial | |
| 11–13 | Backend A (OS input), camera look, inventory cursor | |
| 14–16 | Backend B (HandCraft Bridge Fabric mod), context-aware actions, metrics | |
| 17–19 | Signature features, optional ML, hardening + demo | |

## Setup

Requires **Python 3.12** (mediapipe 1.0.1 does not classify 3.13) and a webcam.

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
handcraft models      # 53.7 MB of MediaPipe bundles, git-ignored
handcraft doctor      # pass/fail table for the whole environment
```

`handcraft doctor` verifies Python, every import, the four config files, the model
bundles, the webcam (opens it, checks FPS and brightness), your Minecraft install, the
Fabric profile, JDK 21 and admin rights.

## Commands

```
handcraft doctor      environment check, prints PASS/WARN/FAIL
handcraft models      download the MediaPipe bundles (--list to see URLs, --force to redo)
handcraft run         start the live pipeline                     (Phase 2 onward)
handcraft calibrate   record a calibration profile                (Phase 10)
handcraft tutorial    run HandCraft Academy                      (Phase 10)
handcraft record      record a landmark session to JSONL         (Phase 5)
handcraft replay      replay a session through the pipeline       (Phase 5)
handcraft bench       measure capture/inference/action latency   (Phase 16)
handcraft features    train a personal gesture, 30s trainer       (Phase 17)
```

Commands that have not been written yet say so and exit non-zero. They do not pretend.

## Configuration

Four YAML files in `config/`, all validated by pydantic with `extra="forbid"` — a typo
in a key name is a load error, not a setting that silently does nothing.

| file | holds |
|---|---|
| `thresholds.yaml` | every number, in **normalised** units only (hand distances by palm size, pose by shoulder width) |
| `controls.yaml` | gesture→action mappings, safety policy, camera, capture, bridge, cooldowns |
| `gestures.yaml` | recognition priority order, enabled motion classes, personal gestures |
| `tutorial.yaml` | the seven Academy steps |

Nothing in the pipeline reads a literal threshold. Calibration profiles in
`config/profiles/<name>.yaml` are flat dotted-path overlays of `thresholds.yaml`, because
bodies differ in scale, not in rules:

```yaml
hand.pinch_enter: 0.33
hand.pinch_exit: 0.44
```

Load one with `load(profile="mansi")`.

## Safety posture

- Control always starts **disarmed**. Arming is explicit.
- Input is sent only on state change, never as repeated key-downs.
- One `SafetyManager` owns release-all, triggered by the emergency hotkey (default
  **F10**, never ESC — that is Minecraft's pause key), tracking loss, window focus loss
  (Backend A), unhandled exceptions and process exit.
- The mod backend additionally carries a 250 ms dead-man switch, and listens on loopback
  only.

## Documents

| file | what |
|---|---|
| `MASTERPLAN.md` | the specification this implements |
| `CHANGELOG.md` | per-phase record, with measured numbers |
| `DECISIONS.md` | choices made without asking, and why |
| `REFERENCE_AUDIT.md` | every reference repo, its real license, and the reuse decision |
| `THIRD_PARTY.md` | copied/adapted code and bundled binaries |
| `.opencode/skills/handcraft-api-facts/SKILL.md` | verified mediapipe/Fabric API facts |

## Testing

```powershell
pytest
```

39 tests. `tests/test_mediapipe_api.py` pins the mediapipe 1.0.1 API contract against a
real install, so a dependency bump breaks a test instead of the pipeline.

## Multiplayer caveat

HandCraft is built for singleplayer, LAN and your own server. Automated input may
violate the rules of public multiplayer servers — do not use it on one you do not own.
