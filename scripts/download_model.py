from __future__ import annotations

import argparse
import os
from pathlib import Path

import certifi
import truststore
from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Qwen2.5-VL-7B-Instruct locally.")
    parser.add_argument(
        "--repo-id",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="Hugging Face model repo to download.",
    )
    parser.add_argument(
        "--local-dir",
        default=str(Path("models") / "Qwen2.5-VL-7B-Instruct"),
        help="Target directory for the local model snapshot.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    local_appdata = local_dir.parent.parent / ".localappdata"
    local_appdata.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LOCALAPPDATA", str(local_appdata))
    os.environ.setdefault("APPDATA", str(local_appdata))
    truststore.inject_into_ssl()
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(local_dir),
    )

    print(f"Model is available at: {local_dir}")


if __name__ == "__main__":
    main()
