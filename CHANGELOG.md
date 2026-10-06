# Changelog

All notable changes to HandCraft. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

All 19 masterplan phases built. 210 tests pass, 1 skipped (the webcam test is opt-in).

### Gesture → raw key (`handcraft` addition)

- **`controls.yaml` gains a `keys:` map**: any semantic action → any key name. Adding a
  gesture→key mapping is a YAML edit, not a code change.
- **`ActionFrame.keypress`** carries a one-shot key through every backend: dry run logs
  it, `OsInputBackend` taps it, and the mod sends it over UDP and presses **the player's
  own binding** for that name (layout-independent, rebind-safe).
- **Two raised fists → `E`** (masterplan §9.1's "both palms up and lift", now reachable —
  it previously existed in the enum and the OS backend but nothing could ever fire it).
- Mod: `KeyMapping.click` takes an `InputConstants.Key`, not a `KeyMapping`, in 1.21.8,
  and the bindings expose no key getter, so the tap is a one-tick
  `setDown(true)`/`setDown(false)` latch.

Two bugs found and fixed while building this:

- **`DebouncedFlag.update()` returns a level, not an edge.** Using it for a one-shot
  action meant a held gesture re-fired every cooldown window: holding both fists for 4 s
  pressed `E` repeatedly, and arm/disarm toggled on a timer. Added `update_edge()`; both
  one-shot paths use it, and a test asserts a 4-second hold presses exactly once.
- **The inventory pose was not specific enough.** Two fists *at rest* is the most common
  pose there is. The gesture requires both fists above the shoulder line; one fist
  raised, two fists at rest and two open palms raised are all verified inert.

The mod recognises `w s a d space leftshift leftcontrol e q t f f2 f3 f5 slash
leftmouse rightmouse middlemouse`.

### Measured on this machine — real numbers, no estimates

| Metric | Target (masterplan §15) | Measured |
|---|---|---|
| Webcam capture | ≥ 30 fps | **18.6–23.8 fps** (device limit, reported 30) |
| Tracking throughput (hands + pose) | ≥ 30 fps | **64.1 inferences/s** |
| Latency, submit → action processed | < 100 ms | **p50 6.5 ms, p95 9.2 ms, max 11.0 ms** |
| Features + recognition + mapping (offline) | — | **p50 0.5 ms, p95 3.6 ms** |
| Resident memory | — | **152 MB** |
| Model bundles | — | 53.66 MB, 4 files |
| False activations on 8 fidget scenarios | 0 dangerous | **0** |
| Real gestures firing correctly | once each | **7/7** |

Latency was measured by draining results non-blockingly. The naive measurement (timing a
blocking `read()`) reports the 0.5 s timeout, not inference — the 512 ms that first
appeared was that artefact.

### Phases

- **0 — Environment.** Python 3.12.5, `mediapipe==1.0.1`, `opencv-contrib-python` 5.0,
  pydantic v2 config with `extra="forbid"`, `handcraft doctor` (16 checks),
  `handcraft models` (4 bundles, Content-Length verified).
- **1 — Reference harvest.** 18 repos cloned into `git-ignored` `vendor_refs/`.
  **7 have no LICENSE** and **1 is GPL-3.0** → reimplement, never copy.
  `auracontrol` is deleted; `Eyetracker` is 85 files, not empty (the masterplan was right
  about it and the earlier metadata check was wrong).
- **2 — Capture.** Newest-frame-wins queue, depth 1, so latency is bounded by
  construction. 1436 frames submitted → 962 results: stale frames are dropped on purpose.
- **3 — Tracking.** LIVE_STREAM hands + pose, One Euro per landmark, mirroring resolved in
  exactly one function.
- **4 — Filters.** 1 € filter written from the CHI '12 paper. Measured jitter reduction
  asserted in tests.
- **5 — Record/replay/fake tracker.** Synthetic generator lets every later phase be tested
  headless in under a second.
- **6 — Static gestures.** Priority-ordered rules with confidence as a margin.
  6/6 synthetic gestures correct.
- **7 — Dynamic motion.** Swipes, punch, stab, lean, burst, arm swing. Body motions are
  evaluated *before* hand swipes, because a hop moves the hand and would otherwise read
  as a swipe.
- **8 — Temporal engine.** Majority vote, hysteresis, cooldowns, debounce, stabiliser,
  pinch FSM, gesture state machine.
- **9 — Actions + SafetyManager + dry run.** Control starts disarmed; one release-all path.
- **10 — Calibration + Academy.** Seven steps, per-gesture scorecard, profile overlay.
- **11 — Backend A.** `pydirectinput`, relative mouse, foreground-window gate.
- **12 — Camera look.** Rate control, rescaled dead zone, clutch, auto-resettle when the
  hand is still, per-frame cap.
- **13 — Inventory cursor.** Relative motion, pinch FSM, one `left_down`/`left_up` per grab.
- **14 — Backend B.** Fabric mod for MC 1.21.8 + UDP bridge. **Source complete, not compiled**
  (needs JDK 21; see below). Protocol verified end-to-end over real loopback sockets.
- **15 — Context-aware actions.** Pickaxe → mine, food → eat, bow → use, GUI → cursor.
- **16 — Metrics.** p50/p95 per stage, CPU/RAM.
- **17 — Signature features.** Runes (6/6, scale and position invariant), fatigue tracker,
  calibration spans. Air-sculpting and the personal trainer are not implemented.
- **18 — ML.** RF / SVM / logistic / MLP on 20 normalised features, **session-grouped
  splits**, artifact contract checked at load.
- **19 — Hardening.** 8-scenario false-trigger suite, robustness notes, README.

### Bugs the tests found (each was a real defect, not a test problem)

1. **Bundles saved without the `.task` extension** — MediaPipe would have loaded nothing.
2. **`armed` defaulted to `True` when absent from a packet** — an unarmed process could
   drive the player. Now `False`, matching the mod.
3. **`armed` was only sent when false** — an armed engine looked armed to nobody.
4. **The state back-channel thread died silently** (`ModPacket` had no `t` field),
   disabling all context-aware behaviour with no visible error.
5. **A fist read as a pinch** (thumb rests on the index) → the grab cursor fired on every
   camera clutch. Fixed with an index-extension gate.
6. **Any hand past ~50 % curl read as a full FIST** → the camera clutched mid-turn. Fixed
   with per-finger confidence margins.
7. **1-D signals were zero-padded**, so `net_dy` read the padding: lean and body-burst
   could *never* fire.
8. **`_since_ms or now_ms`** — a session starting at t=0 made the elapsed time always 0,
   so the pinch never became active and **no click was ever emitted**.
9. **`left_down` fired every frame of a pinch** → 20 clicks per grab, scattering stacks.
10. **One swipe fired hotbar 3×**; then **arm-swing oscillation fired it too**.
11. **`OPEN_PALM → USE_PRESS` fired at rest** → blocks placed continuously while idle.
12. **The player kept walking after their hands left the camera** — SafetyManager released,
    then the next frame re-pressed W.
13. **`Camera.fps` property collided with its constructor argument** → `Camera()` raised.
14. **A test fixture registered the SafetyManager as its own controller** → infinite
    recursion in `release_all`.
15. **`reach for a drink` changed hotbar slot** — `swipe_peak_speed` was ~6× too low.

### Not done

- **The mod is not compiled.** Needs JDK 21 and a working Fabric 1.21.8 profile; both are
  owner actions. Every API name in it was read out of the official 1.21.8 mappings.
- **Air-sculpting selection** (Phase 17) and the **30-second personal gesture trainer**
  are not implemented.
- **No in-game gameplay verification.** Phases 11, 12, 13 and 15 were verified against
  synthetic sessions and the dry-run backend, which proves the action logic and the safety
  properties but not that Minecraft responds.
- **ML scores are 100 % on synthetic data**, which says nothing about real data. The
  framework is correct; the numbers are not a result yet.
