# Repository Rules for Agents & Contributors

## Role & Architecture* 
**External Cron Dispatch Only:** `.github/workflows/cctv_pulse.yml` intentionally uses `workflow_dispatch` only (no GitHub `schedule:` cron). It is triggered externally on a strict 10-minute cadence via an authenticated edge cron scheduler to avoid GitHub Actions cron jitter. Never add a `schedule:` block back into `cctv_pulse.yml`.

* **Public Data-Only Micro-Repo:** Runs a scheduled 10-minute GitHub Actions YOLO11s ONNX computer-vision pipeline (`cctv_pulse.py`) over public Hong Kong TD highway CCTV snapshots and publishes `cctv_pulse.json`.
* **Downstream Contract:** `cctv_pulse.json` is fetched directly via `://githubusercontent.com` by downstream frontend clients with local snapshot fallbacks.

## Strict Operational Guardrails
* **Backwards-Compatible Schema:** Never rename, nest, or drop top-level timestamp fields, camera ID keys, vehicle/congestion telemetry fields, or status flags in `cctv_pulse.json` without verifying all downstream consumers and test suites present in the active workspace.
* **Payload Efficiency & Valid JSON:** Write compact, deterministic UTF-8 JSON using atomic write/replace before committing so `://githubusercontent.com` never serves truncated or malformed JSON. If upstream TD feeds time out or return "Video Lost" / placeholder frames, degrade per-camera state gracefully rather than crashing the batch run or wiping valid schema keys.
* **Scheduled Bot Commits Only:** `github-actions[bot]` updates `cctv_pulse.json` strictly on schedule in this micro-repo. Never apply auto-commit workflows to companion frontend repositories in the workspace.
* **Repo Hygiene & Constants:** Never commit raw CCTV image dumps, `.aistudio/` folders, or temporary screenshots. Keep camera definitions, timeouts, and inference thresholds structured cleanly at the top of `cctv_pulse.py`.

## Multi-Repo Workspace Coordination
* When mounted alongside a companion frontend repository in a multi-repo workspace, always read and obey the companion repository's root `AGENTS.md` for exact consumer file paths, test suites, and deployment rules before proposing schema or camera-list edits.
