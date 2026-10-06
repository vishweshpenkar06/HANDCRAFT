# Decisions

Choices made without asking, per masterplan §16.13. Each one records what was
decided, why, and what would reverse it.

## D1 — Python 3.12, not 3.11

mediapipe 1.0.1 ships `py3-none-win_amd64` wheels (no CPython tag) so pip will
install it on 3.13, but the **classifiers stop at 3.12**. 3.12 is the highest
officially supported version, so that is the floor. Reversible: 3.11 also works.

## D2 — `opencv-contrib-python`, never `opencv-python`

mediapipe 1.0.1 declares `Requires-Dist: opencv-contrib-python`. Installing
`opencv-python` as well leaves two distributions owning the `cv2` package, which
produces an import error with no useful message. contrib includes `imshow`, which
the overlay and tutorial need, so there is nothing to lose.

## D3 — `mediapipe==1.0.1` pinned exactly

1.0.x is a ctypes rewrite of 0.10.x with **no git tag and no CHANGELOG** for 1.0.1
and three separate breaking changes already found (D4). An exact pin plus
`tests/test_mediapipe_api.py` is the only way a future bump fails loudly.

## D4 — Four verified mediapipe 1.0.1 API breaks

Found by probing a live install, not from documentation. All four are asserted in
`tests/test_mediapipe_api.py`.

1. **`import mediapipe` must come first.** `from mediapipe.tasks.python import vision`
   raises `ImportError: cannot import name 'python'` on a cold interpreter unless the
   top-level package was imported first.
2. **LIVE_STREAM requires `detect_async`.** `detect_for_video` and `detect` both raise
   `ValueError: ... Current running mode: live stream mode`. LIVE_STREAM is
   `detect_async(image, timestamp_ms)` plus a result callback, nothing else.
3. **The result callback takes three arguments:** `(result, image, timestamp_ms)`. The
   one-argument form from 0.10.x raises `TypeError` *inside a dispatcher thread*, so it
   appears only in the log and the pipeline silently sees no landmarks.
4. **No `Delegate` enum** in `base_options`, and result attributes are
   `hand_landmarks` / `handedness` / `hand_world_landmarks` /
   `pose_landmarks` / `pose_world_landmarks` — there is no `.landmarks` and no
   `.world_landmarks`.

`PoseLandmarksConnections` exposes `POSE_LANDMARKS`, not `POSE_CONNECTIONS`.

## D5 — `output_segmentation_masks=False` always

mediapipe has an open bug where `numpy_view()` on a non-contiguous float32
segmentation mask (input width not a multiple of 4) hard-aborts the process via an
ABSL `CHECK` that cannot be caught. We never need masks.

## D6 — Model sizes are read from the server, not remembered

The first recorded sizes were 10x too large (78 MB vs the actual 7.8 MB). The
download path verifies `Content-Length` after transfer and refuses to install a
mismatched bundle, so a wrong number in the manifest fails loudly instead of writing
a corrupt `.task` that MediaPipe loads without complaint. Actual total: 53.66 MB.

Only one hand-landmarker variant exists. `hand_landmarker/lite/...` and
`hand_landmarker_heaviest.task` are confirmed 404s.

## D7 — One CLI instead of `tools/*.py`

masterplan §7 lists `tools/doctor.py`, `tools/download_models.py`, `tools/replay.py`
and five more. They are subcommands of one entry point instead:
`handcraft doctor | models | run | calibrate | tutorial | record | replay | bench`.
Same capabilities, one import path, one place to add a flag.

## D8 — All numbers in `thresholds.yaml`, all names in `controls.yaml`

masterplan §13 shows `walk_threshold` under `controls.yaml` while §8 says thresholds
belong in one place. Split resolved as: `thresholds.yaml` holds every number in
normalised units; `controls.yaml` holds gesture→action mappings, safety policy, and
capture/bridge settings. Bodies differ in scale, not in rules, so a calibration
profile only ever overlays `thresholds.yaml`.

## D9 — Gesture-rule parameters are added per phase, not up front

`thresholds.yaml` currently ships only the values that Phase 4 consumes (pinch,
curl, shoulder span, temporal windows). Motion, look and walk/run thresholds get
added in Phases 7, 9 and 12 **as they are measured against recorded video**.
Writing forty plausible-looking numbers now would just be fiction to un-invent later.

## D10 — The reference mod is MidnightControls + Despotes, not Eyetracker

masterplan §3.1 nominates `Elias2012-dev/Eyetracker` as the UDP-to-Fabric reference.
That repository is **empty** (MIT, no files) and `zorochan32/auracontrol` has been
**deleted** (the account has zero public repositories). The bridge design is therefore
taken from `TeamMidnightDust/MidnightControls` (MIT, 214 stars) for the input-action
abstraction and `NDBlockConnect/Despotes` (Apache-2.0) for the out-of-process control
channel. Both are recorded in `REFERENCE_AUDIT.md`.

## D11 — The 1€ filter is written from the paper

`casiez/OneEuroFilter` is the author's canonical C++ implementation but has **no
LICENSE file**, so it is not permissively licensed. The algorithm is ~30 lines and
specified in Casiez, Roussel & Vogel, CHI '12. It gets written from the paper. No new
dependency either way.

## D12 — Backend order unchanged: OS input first, then the mod

masterplan §14 order kept. Backend A needs no mod at all and is the fallback, which
matters because it also proves out the SafetyManager and the semantic-action layer
independently of Java.

## D14 — Gesture → key is data, not code

masterplan §9.1 binds "both palms up and lift" to inventory, and the OS backend had a
hardcoded `press("e")` for it — with **no binding anywhere that could ever fire it**, so
the feature existed and was unreachable.

Fixed by making the key a config value: `controls.yaml` gains

```yaml
keys:
  INVENTORY_TOGGLE: e
```

and `ActionFrame` gains a one-shot `keypress` field. Every backend honours it, so adding
a new gesture→key mapping is a YAML edit, not a code change. The mod resolves the name
against the player's own `Options` bindings rather than injecting a scan code, which
makes it layout-independent and survives a rebind.

`KeyMapping.click` in 1.21.8 takes an `InputConstants.Key`, not a `KeyMapping`, and the
bindings have no key getter in these mappings, so the mod implements the tap as a
one-tick `setDown(true)` / `setDown(false)` latch.

## D15 — One-shot gestures use edges, never levels

`DebouncedFlag.update()` returns its **level**, which is correct for "is the user holding
both palms" and wrong for "arm once". Using it for the one-shot actions meant a held
gesture re-fired every cooldown window: holding both fists for 4 seconds pressed `E`
repeatedly, and arm/disarm toggled on a timer.

Added `DebouncedFlag.update_edge()` for one-shot actions. Both the inventory and
arm/disarm paths now use it, and `tests/test_keybindings.py` asserts that a 4-second
hold produces exactly one keypress.

## D13 — Mojang official mappings for the 1.21.8 mod

yarn for 1.21.8 exists only as `build.1` and is flagged `stable: false`. The official
1.21.8 example-mod branch uses `loom.officialMojangMappings()`. Cosmetic cost
(`class_310` instead of `MinecraftClient`) against a stable toolchain.
