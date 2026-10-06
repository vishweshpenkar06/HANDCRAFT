# HandCraft

Real-time hand and upper-body gesture control for **Minecraft Java Edition**, using
only a webcam. No gloves, no sensors, no controllers.

```
Human movement -> webcam -> normalized landmarks -> features -> gesture recognition
  -> temporal reasoning -> context -> semantic action -> safe input control -> Minecraft
```

## Status

Phases 0–19 built. **192 tests pass**, 1 skipped (the webcam test, opt-in).

The pipeline is complete and measurable end-to-end: capture → tracking → normalisation →
filtering → gesture recognition → temporal reasoning → context → semantic action → safe
input → Minecraft, with both backends written. What is **not** done is listed honestly at
the bottom of this file, and it is short.

### Measured on this machine

| Metric | Target | Measured |
|---|---|---|
| Webcam capture | ≥ 30 fps | 18.6–23.8 fps (device limit) |
| Tracking (hands + pose) | ≥ 30 fps | **64.1 inferences/s** |
| Latency, submit → action | < 100 ms | **p50 6.5 ms, p95 9.2 ms** |
| Features + recognition + mapping | — | p50 0.5 ms, p95 3.6 ms |
| Memory | — | 152 MB |
| False activations, 8 fidget scenarios | 0 | **0** |
| Real gestures firing correctly | once each | **7/7** |

Reproduce with `handcraft bench`.

## Setup

Requires **Python 3.12** (mediapipe 1.0.1 does not classify 3.13), a webcam, and —
for the mod — **JDK 21**.

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
handcraft models      # 53.7 MB of MediaPipe bundles, git-ignored
handcraft doctor      # pass/fail table for the whole environment
```

## Commands

```
handcraft doctor      environment check, prints PASS/WARN/FAIL
handcraft models      download the MediaPipe bundles
handcraft run         start the live pipeline (--dry-run to be safe)
handcraft record LBL  record a landmark session to JSONL
handcraft replay PATH push a recording through the whole pipeline, headless
handcraft calibrate N write a calibration profile
handcraft tutorial    HandCraft Academy (never sends game input)
handcraft bench       measure capture/inference/action latency
handcraft features    personal gesture trainer (not implemented yet)
```

`handcraft run --dry-run` is the safe way to see the overlay: it tracks, recognises and
prints what it *would* send, and touches nothing.

## Controls

| Control | Default |
|---|---|
| walk / run | alternating arm swing; slower + smaller = walk, faster + larger = run |
| strafe | lean left / right (hysteresis, threshold in `thresholds.yaml`) |
| jump | upward body burst (cooldown 400 ms) |
| crouch | torso drop below the calibrated neutral, with a hysteresis gap |
| camera look | right-hand offset = turn velocity, dead zone, **fist = clutch** |
| attack / mine | **punch = click**, **stab and hold = hold attack** |
| use / place | raised open hand (must be above the shoulder line) |
| hotbar | swipe left / right, one swipe = one slot |
| inventory | **two raised fists → `E`** |
| inventory cursor | index fingertip = cursor, **pinch = grab, move = drag, release = drop** |
| arm / disarm | hold both open palms for 1 s |
| **emergency stop** | **F10** (never ESC — that is Minecraft's pause menu) |

### Gesture → raw key

Any semantic action can drive any key, with no new code. Bind it in
`config/controls.yaml`:

```yaml
keys:
  INVENTORY_TOGGLE: e      # two raised fists
```

Every backend honours it — dry run prints it, OS injection taps it, and the mod bridge
sends it to Minecraft, where it is resolved against **your own key bindings** (so if you
rebind inventory to `r`, the bridge presses `r`).

Key names the mod understands: `w s a d space leftshift leftcontrol e q t f f2 f3 f5
slash leftmouse rightmouse middlemouse`.

Each keypress is an **edge**: holding the gesture presses once, not once per cooldown
window. The pose must also be specific — two fists *raised* is inventory; two fists at
rest, one fist raised, and two open palms raised are all correctly inert.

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
pytest                                     # 192 passed, 1 skipped
$env:HANDCRAFT_TEST_CAMERA=1; pytest       # also exercise the real webcam
```

The suite runs headless in ~40 s with no webcam and no Minecraft, which is the whole
point of the phase ordering: every stage after Phase 5 is testable against synthetic
sessions. `tests/test_mediapipe_api.py` pins the mediapipe 1.0.1 API contract against a
real install, so a dependency bump breaks a test instead of the pipeline.

## Architecture

```
Webcam -> MediaPipe LIVE_STREAM (hands + pose) -> landmark ring buffer (One Euro)
  -> body-scale normalisation -> static rules + motion rules -> temporal engine
  -> context (game state from the mod) -> semantic actions -> SafetyManager
  -> MinecraftController:  dry-run | OS input | UDP bridge -> Fabric mod
```

Recognition never touches the OS or the network. `control/` is the only package allowed
to send input, and there is exactly one release-all path.

## Not done, and why

- **The Fabric mod is not compiled.** It needs JDK 21 (you have 25, which targets MC
  26.x) and a working Fabric 1.21.8 profile — your current one has no version JSON, so
  the launcher cannot start it. Every API name in the mod was read out of the official
  1.21.8 Mojang mappings rather than recalled, and the Python side of the protocol is
  verified over real loopback sockets, but "compiles" is unverified.
- **No in-game verification.** Phases 11–13 and 15 are verified against synthetic
  sessions and the dry-run backend. That proves the action logic, the edge behaviour and
  every safety property — it does not prove Minecraft responds to them.
- **Air-sculpting selection and the 30-second personal gesture trainer** (both Phase 17)
  are not implemented. Runes, fatigue tracking and calibration spans are.
- **The ML comparison is not a result.** RF/SVM/logistic/MLP all score 100 % on synthetic
  gestures, which is expected for perfectly separable shapes and tells you nothing. The
  session-grouped split and artifact contract are correct; the numbers need real data.

## Multiplayer caveat

HandCraft is built for singleplayer, LAN and your own server. Automated input may
violate the rules of public multiplayer servers — do not use it on one you do not own.
