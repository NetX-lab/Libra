#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

REF="HEAD"
OUT_ARCHIVE="$REPO_ROOT/ae/outputs/monza-nsdi27-ae.tar.gz"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ref|--tag)
      REF="$2"
      shift 2
      ;;
    --output)
      OUT_ARCHIVE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$(dirname "$OUT_ARCHIVE")"

echo "[package] Inspecting tracked archive contents for ref=${REF}..."
FILE_LIST="$(git ls-tree -r --name-only "$REF")"
FORBIDDEN_HITS="$(echo "$FILE_LIST" | grep -iE '^(reports|logs|\.venv|__pycache__)/|\.pdf$' || true)"

if [[ -n "$FORBIDDEN_HITS" ]]; then
  echo "[ERROR] Refusing to package: sensitive/transient paths tracked in ${REF}:" >&2
  echo "$FORBIDDEN_HITS" >&2
  exit 1
fi

TOTAL_FILES="$(echo "$FILE_LIST" | wc -l | tr -d ' ')"
echo "[package] Clean check passed (${TOTAL_FILES} tracked files, 0 forbidden paths)."

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[package] --dry-run set; skipping archive creation."
  exit 0
fi

git archive --format=tar.gz --prefix=Monza-NSDI27-AE/ -o "$OUT_ARCHIVE" "$REF"
echo "[package] Created clean Zenodo archive: $OUT_ARCHIVE ($(du -h "$OUT_ARCHIVE" | cut -f1))"
