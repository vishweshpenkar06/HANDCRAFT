---
name: handcraft-api-facts
description: Verified, hard-won API facts for HandCraft - mediapipe 1.0.1 Tasks API quirks, Minecraft 1.21.8 Fabric input-injection names under Mojang mappings, model bundle URLs, and reference-repo license decisions. Use before writing or debugging anything in src/handcraft/tracking/, src/handcraft/control/, or mod/handcraft-bridge/. Triggers on mediapipe, HandLandmarker, PoseLandmarker, detect_async, landmark, Fabric, MinecraftController, ModBridgeBackend, handcraft-bridge, .task model, Modrinth, yarn, loom.
---

# HandCraft verified API facts

Everything here was checked against a **live install** on 2026-10-03, not recalled.
Each item cost a debugging cycle. Do not re-derive them; do not trust docs or blog
posts that contradict them.

## mediapipe 1.0.1 — pinned exactly, it is a ctypes rewrite of 0.10.x

**1. `import mediapipe` must come first.**
```python
import mediapipe                                    # REQUIRED before any tasks import
from mediapipe.tasks.python import vision            # vision.HandLandmarker etc.
from mediapipe.tasks.python.core.base_options import BaseOptions
```
Skip the first line on a cold interpreter and you get
`ImportError: cannot import name 'python' from 'mediapipe.tasks.python'`.
Also: `import mediapipe.tasks.python as t` fails (attribute lookup on the parent
package). Use `from mediapipe.tasks import python as t`.

**2. LIVE_STREAM means `detect_async` only.**
`detect_for_video()` and `detect()` both raise
`ValueError: Task is not initialized with the video mode. Current running mode: live stream mode`.
- LIVE_STREAM → `detect_async(image, timestamp_ms)` (returns `None`, result arrives via callback)
- VIDEO → `detect_for_video(image, timestamp_ms, image_processing_options=None)`
- IMAGE → `detect(image)`

**3. The result callback takes THREE arguments:**
```python
def on_result(result, image, timestamp_ms): ...
```
The 0.10.x one-argument form raises `TypeError` *on a dispatcher thread*, so it shows up
only in the log and the pipeline silently sees zero landmarks. The callback runs on a
dedicated GIL-holding thread (`_dispatcher_loop`) — never touch cv2 or any GUI from it.
Worker threads may safely call `detect_async` (1.0.x wraps the C library in a
`SerialDispatcher`), which is why the architecture's inference thread works.

**4. Result attribute names** (no `.landmarks`, no `.world_landmarks`):
`HandLandmarkerResult` → `hand_landmarks`, `handedness`, `hand_world_landmarks`
`PoseLandmarkerResult` → `pose_landmarks`, `pose_world_landmarks`, `segmentation_masks`

**5. Timestamps must strictly increase.** Duplicate/older → `ValueError: Input timestamp
must be monotonically increasing.` Enforce this in the tracker, never at the call site.

**6. Enums live in concrete submodules**, not on `vision` (lazy namespace population):
```python
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark, HandLandmarksConnections
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmark, PoseLandmarksConnections
```
`PoseLandmarksConnections.POSE_LANDMARKS` (35 pairs) — **not** `POSE_CONNECTIONS`.
`HandLandmarksConnections.HAND_CONNECTIONS` (21 pairs).

**7. No `Delegate` enum.** `base_options.Delegate` is gone in 1.0.x. Do not pass
`delegate=`; the GPU path is documented Ubuntu-only anyway.

**8. Keep `output_segmentation_masks=False`.** Non-contiguous float32 masks hard-abort the
process via an uncatchable ABSL `CHECK` (mediapipe bug, open through 1.0.x).

## Model bundles — only four exist, 53.7 MB total

Prefix `https://storage.googleapis.com/mediapipe-models`:

| key | path | bytes |
|---|---|---|
| `hand_landmarker` | `hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task` | 7,819,105 |
| `pose_landmarker_lite` | `pose_landmarker/pose_landmarker_lite/float16/1/...` | 5,777,746 |
| `pose_landmarker_full` | `pose_landmarker/pose_landmarker_full/float16/1/...` | 9,398,198 |
| `pose_landmarker_heavy` | `pose_landmarker/pose_landmarker_heavy/float16/1/...` | 30,664,242 |

**Confirmed 404:** `hand_landmarker/hand_landmarker/lite/...`,
`hand_landmarker_heaviest.task`. There is exactly one hand-landmarker variant.
Always download via `handcraft models` — it verifies Content-Length and refuses a
truncated bundle. A short `.task` file loads without error and returns nothing.

## Dependency trap

`mediapipe` hard-requires **`opencv-contrib-python`**. Installing `opencv-python` too
leaves two distributions owning `cv2` and breaks the import with no useful message.
Never add `opencv-python` to this project.

## Minecraft 1.21.8 / Fabric — Mojang official mappings

Versions: loader `0.19.5`, Fabric API `0.136.1+1.21.8`, Loom `1.18-SNAPSHOT` via plugin id
`net.fabricmc.fabric-loom-remap`, Gradle wrapper `9.7.1`, **JDK 21**, mixin
`compatibilityLevel: JAVA_21`. yarn 1.21.8 exists only as `build.1` and is `stable: false`
— hence `loom.officialMojangMappings()`.

Client input API names that differ from older tutorials (all verified against the 1.21.8
mappings jar, not the stale javadoc at `maven.fabricmc.net/docs/yarn-...`):

| want | 1.21.8 reality |
|---|---|
| `MinecraftClient.isInGame()` | **does not exist** — test `player != null && world != null` |
| `TickEvents.END_CLIENT_TICK` | `ClientTickEvents.END_CLIENT_TICK` (`fabric.api.client.event.lifecycle.v1`) |
| `BindingHelper.createKeyBinding` | `KeyBindingHelper.registerKeyBinding` (`fabric.api.client.keybinding.v1`) |
| `attackBlock(pos, hitResult)` | `attackBlock(BlockPos, Direction)` |
| `continueBreakingBlock(pos)` | `updateBlockBreakingProgress(BlockPos, Direction)` |
| `useItemOn(...)` | `interactBlock(ClientPlayerEntity, Hand, BlockHitResult)`; item use is `interactItem(PlayerEntity, Hand)` |
| `attackEntity(entity, hand)` | `attackEntity(PlayerEntity, Entity)` |
| `InGameHud` in `gui.screen.ingame` | `net.minecraft.client.gui.hud.InGameHud` |
| `MatrixStack` on `Screen.render` | gone — `render(DrawContext, int, int, float)` |
| HUD hook | `HudRenderCallback.onHudRender(DrawContext, RenderTickCounter)` (`fabric.api.client.rendering.v1`) |

Look: `Entity.setYaw(float)` / `setPitch(float)` / `changeLookDirection(double, double)` —
all non-teleporting, no position packet. Movement still flows through
`KeyBinding.isPressed()` (`net.minecraft.client.input.Input` → `PlayerInput`), so
`KeyBinding.setPressed()` remains the injection point; set it before
`ClientTickEvents.END_CLIENT_TICK`.

Socket threads are allowed (Fabric Loader has no sandbox). Hand data to the client thread
with `MinecraftClient.execute(Runnable)` — inherited from `ThreadExecutor`, not declared
on `MinecraftClient`.

## Repo licensing — do not copy from these

Verified via the GitHub API (license comes from the LICENSE file, never a README badge):

**No LICENSE file → all rights reserved → reimplement, never copy:**
`minjunminji/minecraftCVcontroller`, `prisha7217/Minecraft-CV`, `Minfey/hand_gestures`,
`BOSS294/InScroll`, `casiez/OneEuroFilter`.

**GPL-3.0 → reimplement:** `everythingishacked/Gamebody`.

**Deleted / empty:** `zorochan32/auracontrol` (account has 0 repos),
`Elias2012-dev/Eyetracker` (0 files — cannot be the UDP-bridge reference the masterplan
assumed; use MidnightControls + Despotes instead).

**Safe to adapt with attribution:** MidnightControls (MIT), Despotes (Apache-2.0),
mindcraft (MIT), minecraft-mcp-server (Apache-2.0), Sal-Faris (MIT),
Aruniaaa (MIT), Pose2Input-MK9 (MIT), HandCam-Control (MIT),
jaantollander/OneEuroFilter (MIT).

The 1€ filter gets written from Casiez, Roussel & Vogel, CHI '12 — the paper, not either
repo. `casiez/OneEuroFilter` is the canonical implementation but unlicensed.

Full table with dates and star counts: `REFERENCE_AUDIT.md`. Rationale: `DECISIONS.md`.

## Tests that guard all of this

`tests/test_mediapipe_api.py` asserts items 1–8 against a real install (skipped when
models are absent). Run `pytest` before blaming MediaPipe.
