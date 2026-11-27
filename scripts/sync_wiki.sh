#!/usr/bin/env bash
# Sync .gemini/wiki/ content into a target folder (e.g. a subfolder of your main Obsidian vault).
# Excludes .git/, .obsidian/, .trash/, and OS artifacts so it won't clobber the target vault's config.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/../.gemini/wiki/"
DRY_RUN=false
DELETE=false
DEST_DIR=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS] <destination_path>

Options:
  -n, --dry-run   Preview files that would be copied without modifying destination
  --delete        Remove files in destination that no longer exist in source
  -s, --source    Override source wiki directory (default: .gemini/wiki/)
  -h, --help      Show this help message

Example:
  $(basename "$0") --dry-run ~/Documents/Sync/Vault/Projets/cross-encoders
  $(basename "$0") ~/Documents/Sync/Vault/Projets/cross-encoders
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--dry-run) DRY_RUN=true; shift ;;
    --delete)     DELETE=true; shift ;;
    -s|--source)
      [[ $# -lt 2 ]] && { echo "[ERROR] Missing value for $1" >&2; exit 1; }
      SRC_DIR="${2%/}/"
      shift 2
      ;;
    -h|--help)    usage; exit 0 ;;
    -*)           echo "[ERROR] Unknown option: $1" >&2; usage; exit 1 ;;
    *)
      [[ -n "$DEST_DIR" ]] && { echo "[ERROR] Unexpected argument: $1" >&2; usage; exit 1; }
      DEST_DIR="${1%/}/"
      shift
      ;;
  esac
done

if [[ -z "$DEST_DIR" ]]; then
  echo "[ERROR] Destination path is required." >&2
  usage
  exit 1
fi

if [[ ! -d "$SRC_DIR" ]]; then
  echo "[ERROR] Source wiki directory not found: $SRC_DIR" >&2
  exit 1
fi

RSYNC_OPTS=(
  -avh
  --exclude='.git/'
  --exclude='.obsidian/'
  --exclude='.trash/'
  --exclude='.gitignore'
  --exclude='.DS_Store'
)

[[ "$DRY_RUN" == true ]] && RSYNC_OPTS+=(--dry-run --itemize-changes)
[[ "$DELETE" == true ]] && RSYNC_OPTS+=(--delete)

if [[ "$DRY_RUN" == false ]]; then
  mkdir -p "$DEST_DIR"
fi

echo "[INFO] Syncing ${SRC_DIR} -> ${DEST_DIR}"
rsync "${RSYNC_OPTS[@]}" "$SRC_DIR" "$DEST_DIR"
