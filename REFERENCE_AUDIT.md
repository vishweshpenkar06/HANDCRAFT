# Reference audit

Every repository named in masterplan §3.1, checked against the GitHub API on
**2026-10-03**. Licenses come from the repository's `license.spdx_id` field, which is
derived from the LICENSE file — not from a badge in the README, and not from
star count.

**Rule applied:** permissive (MIT / BSD / Apache-2.0 / ISC) may be adapted with the
copyright notice retained and recorded in `THIRD_PARTY.md`. Copyleft (GPL / AGPL /
LGPL) and **no license file at all** mean all rights reserved: learn the idea, write
our own code.

## Audit table

| repo | license | last push | ★ | language | does well | reusable | decision |
|---|---|---|---|---|---|---|---|
| [minjunminji/minecraftCVcontroller](https://github.com/minjunminji/minecraftCVcontroller) | **none** | 2025-10-24 | 2 | Python | Closest existing project: per-gesture detector files, gameplay/menu mode coordinator, calibration, debug HUD | nothing (no license) | **REIMPLEMENT** |
| [prisha7217/Minecraft-CV](https://github.com/prisha7217/Minecraft-CV) | **none** | 2026-03-08 | 0 | Python | Priority classifier with a 3-frame stability buffer; right-hand look via finger delta + EMA | nothing (no license) | **REIMPLEMENT** |
| [Sal-Faris/Minecraft_Gesture_Control](https://github.com/Sal-Faris/Minecraft_Gesture_Control) | MIT | 2024-08-03 | 2 | Python | Head pose + hand gestures combined | head-pose solvePnP approach | **ADAPT** |
| [Aruniaaa/Hand-Gesture-Minecraft-Controller](https://github.com/Aruniaaa/Hand-Gesture-Minecraft-Controller) | MIT | 2025-06-14 | 0 | Python | MediaPipe gesture-recognizer baseline, fist/thumbs classifier | finger-extension bit classification | **ADAPT** |
| [zorochan32/auracontrol](https://github.com/zorochan32/auracontrol) | **gone** | — | — | — | — | — | **REMOVED** — account has 0 public repos; no successor found |
| [Elias2012-dev/Eyetracker](https://github.com/Elias2012-dev/Eyetracker) | MIT | 2026-10-03 | 0 | Python | *(repository is empty — 0 files)* | nothing | **REFERENCE-ONLY**, superseded by MidnightControls + Despotes |
| [NDBlockConnect/Despotes](https://github.com/NDBlockConnect/Despotes) | Apache-2.0 | 2026-10-01 | 1 | — | Out-of-process control channel into a mod; overlay and op log | op-log format, control-channel lifecycle | **ADAPT** |
| [TeamMidnightDust/MidnightControls](https://github.com/TeamMidnightDust/MidnightControls) | MIT | 2026-08-02 | 214 | Java | Input→action abstraction, per-device binding config | action abstraction design | **ADAPT** — primary mod reference |
| [Minfey/hand_gestures](https://github.com/Minfey/hand_gestures) | **none** | 2026-04-24 | 0 | Python | Many gestures, hold-frame + cooldown logic | nothing (no license) | **REIMPLEMENT** |
| [everythingishacked/Gamebody](https://github.com/everythingishacked/Gamebody) | **GPL-3.0** | 2023-09-13 | 155 | Python | CSV-driven full-body pose→key mapping | pose vocabulary ideas only | **REIMPLEMENT** (copyleft) |
| [ra101/Pose2Input-MK9](https://github.com/ra101/Pose2Input-MK9) | MIT | 2023-06-18 | 12 | Python | Geometric pose rules → key presses; frame-difference idle skipping | idle detection via frame differencing | **ADAPT** |
| [BOSS294/InScroll](https://github.com/BOSS294/InScroll) | **none** | 2026-06-21 | 1 | Python | Calibration UX, per-gesture bindings, cooldown UI | nothing (no license) | **REIMPLEMENT** (calibration *design* only) |
| [fikriaf/HandCam-Control](https://github.com/fikriaf/HandCam-Control) | MIT | 2025-11-28 | 0 | JavaScript | event-bus / detector / filter layering | module boundaries | **ADAPT** (structure only) |
| [casiez/OneEuroFilter](https://github.com/casiez/OneEuroFilter) | **none** | 2026-08-05 | 258 | C++ | Author's canonical 1€ filter implementation | **nothing** — no LICENSE file, so all rights reserved | **REIMPLEMENT from CHI '12 paper** |
| [jaantollander/OneEuroFilter](https://github.com/jaantollander/OneEuroFilter) | MIT | 2023-03-28 | 306 | Python | Readable Python + Julia 1€ filter, described as pseudocode for other languages | alpha/beta coefficient formulation | **ADAPT** (or write from the paper) |
| [mindcraft-bots/mindcraft](https://github.com/mindcraft-bots/mindcraft) | MIT | 2026-10-03 | 5832 | JavaScript | LLM + Mineflayer Minecraft agent, prompt loop | bot lifecycle design (Phase 19 stretch) | **ADAPT** |
| [yuniko-software/minecraft-mcp-server](https://github.com/yuniko-software/minecraft-mcp-server) | Apache-2.0 | 2026-04-04 | 768 | TypeScript | MCP server driving a Mineflayer bot | structured-command bot driving (Phase 19 stretch) | **ADAPT** |

## Counts

- **ADAPT** (permissive, attribution required): 8
- **REIMPLEMENT** (copyleft or unlicensed): 7
- **REFERENCE-ONLY**: 1 (`Eyetracker`, empty)
- **REMOVED**: 1 (`auracontrol`, deleted)

## The 1€ filter specifically

The authoritative source is the paper — Casiez, Roussel & Vogel, *"1€ Filter: A Simple
Speed-based Low-pass Filter for Noisy Input in Interactive Systems"*, CHI '12 —
not either repository. `casiez/OneEuroFilter` is the author's own C++ reference
implementation but has **no LICENSE file**, so copying it is legally "all rights
reserved". `jaantollander/OneEuroFilter` is MIT and readable, and calls itself
pseudocode for other languages. HandCraft implements the filter from the paper: about
30 lines, unit-tested, no dependency. See `DECISIONS.md` D11.

## Correction to masterplan §3.1

Two nominated references turned out to be unusable as references:
`Elias2012-dev/Eyetracker` is an empty repository, and `zorochan32/auracontrol` no
longer exists. The bridge architecture is taken from MidnightControls (MIT) and
Despotes (Apache-2.0) instead. See `DECISIONS.md` D10.

## Status

Clones go in `vendor_refs/` (git-ignored). Phase 1 fills in the per-file borrow list.
Nothing has been copied yet; `THIRD_PARTY.md` is empty by design until it is.
