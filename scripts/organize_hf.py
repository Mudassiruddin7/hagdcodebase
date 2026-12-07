"""Rename the results folder on the Hub (runs/<old> -> runs/rtx6000) and upload the dataset card.

Large (LFS) files are copied on the server; small text files are re-uploaded with the old run name
replaced.  Needs a write token:

    HF_TOKEN=... python scripts/organize_hf.py --old <old run name>            # dry run
    HF_TOKEN=... python scripts/organize_hf.py --old <old run name> --apply
    HF_TOKEN=... python scripts/organize_hf.py --old <old run name> --apply --squash-history  # drop old commits
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi, hf_hub_download

REPO = "mudassiruddin/hagd"
NEW = "rtx6000"
CARD = Path(__file__).resolve().parents[1] / "docs" / "hf_dataset_card.md"


def retry(fn, what: str, tries: int = 4):
    """Run ``fn`` again after a dropped connection or server error (waits 10 s, 20 s, 40 s)."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            wait = 10 * 2 ** attempt
            print(f"{what}: {type(e).__name__}; retrying in {wait} s")
            time.sleep(wait)


def chunks(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="current run folder name under runs/")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--squash-history", action="store_true")
    args = ap.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    old = args.old
    src, dst = f"runs/{old}/", f"runs/{NEW}/"
    files = [f for f in api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=src.rstrip("/"), recursive=True)
             if getattr(f, "blob_id", None) is not None]
    lfs = [f.path for f in files if getattr(f, "lfs", None) is not None]
    text = [f.path for f in files if getattr(f, "lfs", None) is None]
    done = set(api.list_repo_files(REPO, repo_type="dataset"))  # resume: skip what an earlier run already moved
    lfs = [p for p in lfs if dst + p[len(src):] not in done]
    text = [p for p in text if dst + p[len(src):] not in done]
    print(f"{len(files)} files under {src}; still to move: {len(lfs)} large (server-side copy), {len(text)} text (re-upload)")
    if not args.apply:
        print("dry run - add --apply to rename and upload the dataset card")
        return
    for part in chunks(lfs, 400):
        retry(lambda: api.create_commit(REPO, repo_type="dataset", commit_message=f"Move results to {dst}",
                                        operations=[CommitOperationCopy(p, dst + p[len(src):]) for p in part]), "copy")
        print(f"copied {len(part)} large files")
    tmp = Path(".hf_rename")
    for i, part in enumerate(chunks(text, 200)):
        ops = []
        for p in part:
            local = Path(retry(lambda: hf_hub_download(REPO, p, repo_type="dataset", local_dir=tmp, token=api.token),
                               "download"))
            data = local.read_bytes().replace(old.encode(), NEW.encode())
            ops.append(CommitOperationAdd(path_in_repo=dst + p[len(src):], path_or_fileobj=data))
        retry(lambda: api.create_commit(REPO, repo_type="dataset", commit_message=f"Move results to {dst}",
                                        operations=ops), "upload")
        print(f"uploaded text files {i * 200 + len(part)} / {len(text)}")
    # delete the old folder only when every file has arrived in the new one
    have = set(api.list_repo_files(REPO, repo_type="dataset"))
    missing = [f.path for f in files if dst + f.path[len(src):] not in have]
    if missing:
        print(f"{len(missing)} files not yet in {dst} (e.g. {missing[0]}); {src} kept - run the script again")
        return
    retry(lambda: api.create_commit(REPO, repo_type="dataset", commit_message=f"Remove {src}",
                                    operations=[CommitOperationDelete(path_in_repo=src, is_folder=True)]), "delete")
    retry(lambda: api.upload_file(path_or_fileobj=str(CARD), path_in_repo="README.md", repo_id=REPO, repo_type="dataset",
                                  commit_message="Dataset card"), "card")
    if args.squash_history:
        api.super_squash_history(REPO, repo_type="dataset", commit_message="HAGD results")
    print("done")


if __name__ == "__main__":
    main()
