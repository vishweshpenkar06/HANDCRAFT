# Third-party code

Nothing has been copied from any external project yet.

Per masterplan §3.3, permissively licensed code (MIT / BSD / Apache-2.0 / ISC) may be
adapted into HandCraft provided that:

1. the original copyright and license notice is kept in the file header,
2. the source is recorded in this file, and
3. the code is re-expressed in HandCraft's module boundaries, YAML-driven, tested,
   and free of global state and hard-coded keys.

Copyleft (GPL / AGPL / LGPL) and unlicensed code is never copied. See
`REFERENCE_AUDIT.md` for the per-repository decision and `DECISIONS.md` for the rules.

## Current entries

| Source | License | File | What was taken |
|---|---|---|---|
| — | — | — | nothing yet |

## Bundled binaries

| Component | License | How it arrives |
|---|---|---|
| MediaPipe `hand_landmarker.task` | Apache-2.0 (Google) | downloaded by `handcraft models`, git-ignored |
| MediaPipe `pose_landmarker_{lite,full,heavy}.task` | Apache-2.0 (Google) | downloaded by `handcraft models`, git-ignored |
