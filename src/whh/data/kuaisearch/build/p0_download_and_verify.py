"""Phase 0: download each raw source file from S3 to pod-local scratch via
`aws s3 cp` (pod role, no keys), then re-verify its sha256 before anything
else touches it. Only ever touches the exact file key under
.../personalization/public-research/kuaisearch/raw/<sha256>/<file> — no
`aws s3 ls` is run, and nothing above public-research/ is read.
"""
import os
import subprocess
import sys
import time

from whh.data.kuaisearch.common import RECALL_PATH, ITEMS_PATH, USERS_PATH, SHA256, sha256_file, artifact_raw_dir
from whh import config as whh_config


def main():
    t0 = time.time()
    all_checks = {
        "recall_train.jsonl": RECALL_PATH,
        "items_train.jsonl": ITEMS_PATH,
        "users_train.jsonl": USERS_PATH,
    }
    # Optional argv filter so a single file can be fetched as soon as it's
    # confirmed uploaded, without waiting on the others (recall/items/users
    # land on S3 at different times).
    wanted = sys.argv[1:] or list(all_checks.keys())
    checks = [(name, all_checks[name]) for name in wanted]
    for name, local_path in checks:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        uri = artifact_raw_dir(name)
        print(f"downloading {uri} -> {local_path} ({time.time()-t0:.0f}s)", flush=True)
        whh_config.publish_artifact(uri, local_path, check=True)
        got = sha256_file(local_path)
        expected = SHA256[name]
        assert got == expected, f"sha256 MISMATCH for {name}: got {got}, expected {expected}"
        print(f"OK {name}: {got} ({time.time()-t0:.0f}s)", flush=True)
    print(f"all files downloaded and verified ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
