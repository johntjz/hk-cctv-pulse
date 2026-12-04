# Repository Rules for Agents & Contributors (`johntjz/hk-cctv-pulse`)

## Repository Role & Scope
- **Public Data-Only Micro-Repo**: Powers real-time Layer 4 CCTV vision telemetry for the companion frontend repository `johntjz/hk-transit` (`https://pages.dev`).
- **Minimal Footprint (Strict Rule)**: Keep the repository root strictly limited to `.github/workflows/`, `cctv_pulse.py`, `cctv_pulse.json`, and `AGENTS.md` (plus `README.md` if explicitly requested). Never commit `.onnx` weights, temporary CCTV image frames, `.aistudio/` dumps, or prompt screenshots.

## GitHub Actions & Scheduled Commit Rules
- **Cron & Manual Dispatch Only**: `.github/workflows/` runs a 10-minute scheduled cron (`*/10 * * * *`) and `workflow_dispatch` executing YOLO11s ONNX computer-vision inference over Hong Kong Transport Department (TD) highway CCTV snapshots and writing `cctv_pulse.json`.
- **Zero Infinite Push Loops (Strict Rule)**: NEVER configure any workflow to run `git commit` or `git push` on `on: push` events without strict path ignores or bot guards. Bot updates (`chore: update cctv_pulse.json`) belong strictly to scheduled cron / manual dispatch runs.
- **Ephemeral Model & Frame Fetch**: Download YOLO11s ONNX model weights and live TD CCTV images strictly in memory or ephemeral runner temp space during CI execution. Never persist binary artifacts into git history.

## Cross-Repo Data Contract (`cctv_pulse.json`)
- **Downstream Consumer**: `johntjz/hk-transit` (`public/cctv-vision-pulse.js`) fetches `https://githubusercontent.com` first and falls back automatically to its bundled snapshot (`public/data/cctv_pulse.json`).
- **Backwards-Compatible Schema**: Never rename, nest, or drop top-level timestamp fields, camera ID keys, vehicle/congestion telemetry fields, or status flags consumed by:
  - `johntjz/hk-transit` -> `public/cctv-vision-pulse.js` (Layer 4 CCTV vision pulse badges & 150m Amber-capped `VISION_SPILLOVER` corridor overlays)
  - `johntjz/hk-transit` -> `public/traffic-cam-modal.js` (TD live road CCTV + Vision decision modal & Video-Lost detector)
  - `johntjz/hk-transit` -> `src/cctv-vision-pulse.test.ts`
- **Payload Efficiency & Valid JSON**: Write compact, deterministic UTF-8 JSON. Use atomic write/replace before committing so `raw.githubusercontent.com` never serves truncated or malformed JSON. If upstream TD feeds time out or return "Video Lost" / placeholder frames, degrade per-camera state gracefully rather than crashing the batch run or wiping valid schema keys.
- **No Hard-Coded Magic Thresholds Scattered in Logic**: Keep camera definitions, timeouts, and inference constants cleanly structured at the top of `cctv_pulse.py` and aligned with `hk-transit`'s camera registry.

## Multi-Repo Workspace Coordination
- When operating in a dual-repo Antigravity workspace (`johntjz/hk-cctv-pulse` + `johntjz/hk-transit`), verify any schema or camera-list change in `cctv_pulse.py` against `public/cctv-vision-pulse.js`, `public/data/cctv_pulse.json`, and `src/cctv-vision-pulse.test.ts` in `hk-transit` before proposing edits.
- Respect `johntjz/hk-transit/AGENTS.md` at all times—especially **Zero Post-Push Auto-Commits** on `hk-transit` (`main` deploys directly to Cloudflare Pages and syncs with Google AI Studio).
