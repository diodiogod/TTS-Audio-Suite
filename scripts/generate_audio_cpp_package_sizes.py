"""Refresh the pinned Audio.cpp size snapshot using Hub file metadata only."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import sys

from huggingface_hub import HfApi, RepoFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.audio_cpp.catalog import load_catalog
from utils.audio_cpp.releases import STABLE_RELEASE


def file_sizes(key, paths):
    repo, revision = key
    api = HfApi(token=False)
    result = {}
    paths = sorted(paths)
    for start in range(0, len(paths), 100):
        for item in api.get_paths_info(repo, paths[start:start + 100], revision=revision):
            if isinstance(item, RepoFile):
                result[item.path] = item.size
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checked-at", default=date.today().isoformat())
    args = parser.parse_args()
    checked_at = date.fromisoformat(args.checked_at).isoformat()
    catalog = load_catalog()
    if catalog.release_tag != STABLE_RELEASE.tag:
        parser.error(f"Install and verify the pinned Audio.cpp runtime ({STABLE_RELEASE.tag}) first.")

    groups = defaultdict(set)
    for package in catalog.iter_packages():
        if package.can_download:
            groups[package.repo, package.revision].update(package.files)

    def lookup(key):
        try:
            return key, file_sizes(key, groups[key])
        except Exception as exc:
            print(f"Size metadata unavailable for {key[0]}@{key[1]}: {exc}", file=sys.stderr)
            return key, {}

    with ThreadPoolExecutor(max_workers=6) as pool:
        by_repo = dict(pool.map(lookup, groups))

    sizes = {}
    for package in catalog.iter_packages():
        files = by_repo.get((package.repo, package.revision), {})
        if package.can_download and all(name in files for name in package.files):
            sizes[package.id] = sum(files[name] for name in package.files)
        elif package.can_download:
            print(f"Incomplete size metadata: {package.id}", file=sys.stderr)
    if not sizes:
        parser.error("No packages returned complete size metadata; keep the existing snapshot.")

    print(json.dumps({"release": catalog.release_tag, "checked_at": checked_at, "package_sizes": sizes},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
