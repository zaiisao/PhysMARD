#!/usr/bin/env bash
set -euo pipefail

# Guarded template. Populate IMPORT_ROOTS_NUL with reviewed, relative Fatcat
# source paths (one path per NUL). This script intentionally performs only a
# dry run unless EXECUTE_BULK_MIGRATION=YES is explicitly set.
FATCAT_HOST="fatcat"
FATCAT_BASE="/"
DEST="/disk2/jaehoon/physmard_fatcat_import_20261203"
MANIFEST="${1:-migration_sources.nul}"
LOG="migration_$(date +%Y%m%d_%H%M%S).log"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Missing reviewed NUL-delimited manifest: $MANIFEST" >&2
  exit 2
fi
command -v rsync >/dev/null || { echo "rsync is required on S3" >&2; exit 2; }
ssh "$FATCAT_HOST" 'command -v rsync >/dev/null && test -d /data/ssd0/jaehoon' || {
  echo "Fatcat connectivity/source check failed" >&2; exit 2;
}
mkdir -p "$DEST"
avail_kb=$(df -Pk "$DEST" | awk 'NR==2 {print $4}')
required_kb=0
while IFS= read -r -d '' rel; do
  [[ "$rel" != /* && "$rel" != *..* ]] || { echo "Unsafe path: $rel" >&2; exit 2; }
  ssh "$FATCAT_HOST" "test -e '${FATCAT_BASE%/}/$rel'" || { echo "Missing source: $rel" >&2; exit 2; }
  size=$(ssh "$FATCAT_HOST" "du -sk -- '${FATCAT_BASE%/}/$rel' | cut -f1")
  required_kb=$((required_kb + size))
  dest_path="$DEST/$rel"
  if [[ -e "$dest_path" ]]; then
    echo "Destination conflict exists; refusing overwrite: $dest_path" >&2
    exit 3
  fi
done < "$MANIFEST"
if (( required_kb > avail_kb )); then
  echo "Insufficient space: need ${required_kb} KiB, available ${avail_kb} KiB" >&2
  exit 4
fi

echo "Planned logical size: ${required_kb} KiB; destination available: ${avail_kb} KiB" | tee "$LOG"
while IFS= read -r -d '' rel; do
  mkdir -p "$DEST/$(dirname "$rel")"
  rsync -aH --no-links --partial --append-verify --dry-run --itemize-changes \
    "$FATCAT_HOST:${FATCAT_BASE%/}/$rel" "$DEST/$(dirname "$rel")/" | tee -a "$LOG"
done < "$MANIFEST"

if [[ "${EXECUTE_BULK_MIGRATION:-NO}" != "YES" ]]; then
  echo "Dry run complete. Set EXECUTE_BULK_MIGRATION=YES only after reviewing the manifest and report." | tee -a "$LOG"
  exit 0
fi

before_count=$(find "$DEST" -type f -printf '.' | wc -c)
before_bytes=$(du -sb "$DEST" | awk '{print $1}')
while IFS= read -r -d '' rel; do
  mkdir -p "$DEST/$(dirname "$rel")"
  rsync -aH --no-links --partial --append-verify --itemize-changes \
    "$FATCAT_HOST:${FATCAT_BASE%/}/$rel" "$DEST/$(dirname "$rel")/" | tee -a "$LOG"
done < "$MANIFEST"
after_count=$(find "$DEST" -type f -printf '.' | wc -c)
after_bytes=$(du -sb "$DEST" | awk '{print $1}')
echo "Files before=$before_count after=$after_count; bytes before=$before_bytes after=$after_bytes" | tee -a "$LOG"
while IFS= read -r -d '' rel; do
  ssh "$FATCAT_HOST" "cd '${FATCAT_BASE%/}/$(dirname "$rel")' && sha256sum -- '$(basename "$rel")'" > /tmp/fatcat_hash.txt
  (cd "$DEST/$(dirname "$rel")" && sha256sum -- "$(basename "$rel")") > /tmp/s3_hash.txt
  diff -u /tmp/fatcat_hash.txt /tmp/s3_hash.txt | tee -a "$LOG"
done < "$MANIFEST"
echo "Transfer and selected hashes verified. Original S3 artifacts and Fatcat sources were not modified." | tee -a "$LOG"
