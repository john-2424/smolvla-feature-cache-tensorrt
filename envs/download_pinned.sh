#!/usr/bin/env bash
# v3 · Download the Hub artefacts at PINNED revisions (read 2026-11-26 16:20 EST from the Hub API).
# Usage: bash download_pinned.sh <python-of-an-env-with-huggingface_hub> [what...]
#   what: smolvla_libero smolvla_base libero_object_image libero   (default: all)
#         libero_spatial_image   (added 2026-12-01 for the LIBERO-Spatial final comparison; named explicitly, not in the default;
#                                 pin d86c0b9 = the Hub's main on 2026-12-01, same as on 2026-11-26)
set -euo pipefail
PY=${1:?python path}; shift || true
WHAT=${*:-"smolvla_libero smolvla_base libero_object_image libero"}
declare -A REPO=( [smolvla_libero]="lerobot/smolvla_libero model" [smolvla_base]="lerobot/smolvla_base model"
                  [libero_object_image]="lerobot/libero_object_image dataset" [libero]="lerobot/libero dataset"
                  [libero_spatial_image]="lerobot/libero_spatial_image dataset" )
declare -A REV=( [smolvla_libero]=a24f1f380461b665158d52acd140152c79e8b36d [smolvla_base]=5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6
                 [libero_object_image]=e1e080d7df1d0a359dff5c86c222e047549f447f [libero]=a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4
                 [libero_spatial_image]=d86c0b94922572b3b657e1d1a3d01f0952ddeb46 )
for w in $WHAT; do
  read -r repo type <<< "${REPO[$w]}"
  echo "== $(date -Is) $repo ($type) @ ${REV[$w]}"
  "$PY" -I - "$repo" "$type" "${REV[$w]}" <<'EOF'
import sys, time
from huggingface_hub import snapshot_download
repo, typ, rev = sys.argv[1:4]
t = time.time()
p = snapshot_download(repo_id=repo, repo_type=typ, revision=rev, max_workers=8)
print("ok", repo, rev, p, f"{time.time()-t:.0f}s")
EOF
done
