"""WCOS Training Results Downloader (Option C — client side).

Run this AFTER `train_rl_example.py` finishes to collect the training
artefacts from the Render cloud and bundle them into a downloadable zip:

    python download_results.py --session-id <session_id> --out ./results

It pulls:
  * telemetry from the WCOS server via the existing `export_dataset` endpoint
  * the learned policy from the local policy file (CARLA or MuJoCo)
  * a combined training summary

Nothing on the server is modified — this only reads.
"""

import argparse
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from wcos_sdk import WCOSClient

API_URL = os.getenv("WCOS_API_URL", "https://onrender.com")
API_KEY = os.getenv("WCOS_API_KEY", "your-alpha-api-key")
POLICY_FILES = ["wcos_learned_policy.json", "mujoco_learned_policy.json"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def collect_results(
    session_id: str | None = None,
    api_url: str = API_URL,
    api_key: str = API_KEY,
    out_dir: str = "wcos_training_results",
    fmt: str = "json",
    policy_file: str | None = None,
) -> str:
    """Download telemetry from the server and package it with the local policy."""
    client = WCOSClient(base_url=api_url, api_key=api_key)
    effective_session = session_id or getattr(client, "session_id", None)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # ------------------------------------------------------------------
    # 1. Export live telemetry from the WCOS Render server
    # ------------------------------------------------------------------
    telemetry = None
    try:
        telemetry = client.export_dataset(fmt=fmt)
        print(f"[OK] Telemetry exported from server ({fmt})")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Could not export telemetry from server: {exc}")

    # ------------------------------------------------------------------
    # 2. Read the locally-saved learned policy (if present)
    # ------------------------------------------------------------------
    policy_path = None
    if policy_file:
        policy_path = Path(policy_file)
    else:
        for candidate in POLICY_FILES:
            p = Path(candidate)
            if p.exists():
                policy_path = p
                break
    policy = None
    if policy_path is not None and policy_path.exists():
        try:
            with open(policy_path, "r", encoding="utf-8") as f:
                policy = json.load(f)
            print(f"[OK] Loaded local training policy: {policy_path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Could not read {policy_path}: {exc}")
    else:
        print(f"[WARN] No local policy file found (training may not have saved yet)")

    # ------------------------------------------------------------------
    # 3. Build a combined training summary
    # ------------------------------------------------------------------
    summary = {
        "collected_at_utc": _utc_now(),
        "session_id": effective_session,
        "api_url": api_url,
        "has_policy": policy is not None,
        "has_telemetry": telemetry is not None,
        "telemetry_format": fmt,
    }
    if policy:
        summary["episodes_completed"] = policy.get("episodes_completed")
        summary["total_steps"] = policy.get("total_steps")
        summary["elapsed_hours"] = policy.get("elapsed_hours")
        summary["baseline_reward"] = policy.get("baseline_reward")
        summary["best_reward"] = policy.get("best_reward")

    # ------------------------------------------------------------------
    # 4. Write individual artefacts into the output folder
    # ------------------------------------------------------------------
    if policy:
        (out_path / f"training_policy_{timestamp}.json").write_text(
            json.dumps(policy, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if telemetry is not None:
        tel_name = f"telemetry_export_{timestamp}.{fmt}"
        if fmt == "json":
            (out_path / tel_name).write_text(
                json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        else:
            (out_path / tel_name).write_text(str(telemetry), encoding="utf-8")
    (out_path / f"training_summary_{timestamp}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 5. Bundle everything into a single downloadable zip
    # ------------------------------------------------------------------
    zip_name = f"wcos_training_results_{timestamp}.zip"
    zip_path = out_path / zip_name
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_path.iterdir()):
            if f.is_file() and f.name != zip_name:
                zf.write(f, f.name)

    print(f"[OK] Results package ready: {zip_path}")
    return str(zip_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect/download WCOS training results after a training run"
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="WCOS session ID (defaults to the SDK-generated session)",
    )
    parser.add_argument(
        "--api-url", default=API_URL, help="WCOS API base URL (default: Render cloud)"
    )
    parser.add_argument("--api-key", default=API_KEY, help="WCOS API key")
    parser.add_argument(
        "--out-dir",
        default="wcos_training_results",
        help="Directory where the results zip is written",
    )
    parser.add_argument(
        "--format",
        default="json",
        choices=["json", "csv"],
        help="Telemetry export format from the server",
    )
    parser.add_argument(
        "--policy-file",
        default=None,
        help="Path to a learned policy JSON (auto-detects wcos/mujoco policy files)",
    )
    args = parser.parse_args()

    collect_results(
        session_id=args.session_id,
        api_url=args.api_url,
        api_key=args.api_key,
        out_dir=args.out_dir,
        fmt=args.format,
        policy_file=args.policy_file,
    )


if __name__ == "__main__":
    main()
