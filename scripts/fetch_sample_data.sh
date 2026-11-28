#!/usr/bin/env bash
# Download my recordings (and optionally every derived artefact) from the GitHub release, verify checksums,
# and unpack them where the pipeline expects them. Use this to replicate the reported results exactly;
# to build your own avatar, record your own videos instead (see README "Data").
#
#   scripts/fetch_sample_data.sh            raw recordings only -> data/raw/   (then: make data cache train ...)
#   scripts/fetch_sample_data.sh --all      + processed data, training cache, all experiment outputs
set -euo pipefail

BASE="https://github.com/vinayvivek/realtime-talking-head/releases/download/data-v1"
cd "$(dirname "$0")/.."
dl=.download
mkdir -p "$dl" data/raw

curl -fsSL "$BASE/SHA256SUMS" -o "$dl/SHA256SUMS"

get() {  # download one release asset into $dl (skips if already present and verified)
  local f=$1
  if [ -f "$dl/$f" ] && (cd "$dl" && grep " $f\$" SHA256SUMS | sha256sum -c --quiet - 2>/dev/null); then
    echo "ok (cached)  $f"; return
  fi
  echo "downloading  $f"
  curl -fL --retry 3 --progress-bar "$BASE/$f" -o "$dl/$f"
  (cd "$dl" && grep " $f\$" SHA256SUMS | sha256sum -c --quiet -) || { echo "checksum FAILED: $f" >&2; exit 1; }
}

for f in identity.mp4 speech30.mp4 free_talk.mp4; do get "$f"; done
if [ "${1:-}" = "--all" ]; then
  get processed.tar
  # cache.tar and outputs.tar are published in 200 MB parts (robust uploads/downloads); join + verify the whole
  for t in cache outputs; do
    parts=$(awk '{print $2}' "$dl/SHA256SUMS" | grep "^$t.tar.part-" | sort)
    for part in $parts; do get "$part"; done
    (cd "$dl" && cat $parts > "$t.tar" && grep " $t.tar\$" SHA256SUMS | sha256sum -c --quiet -) \
      || { echo "checksum FAILED: $t.tar (joined)" >&2; exit 1; }
    echo "joined       $t.tar (verified)"
  done
fi

for f in identity.mp4 speech30.mp4 free_talk.mp4; do cp "$dl/$f" data/raw/; done
(cd data/raw && sha256sum -c --quiet SHA256SUMS) && echo "data/raw: 3 recordings verified against data/raw/SHA256SUMS"

if [ "${1:-}" = "--all" ]; then
  for t in processed cache outputs; do tar -xf "$dl/$t.tar"; echo "unpacked     $t"; done
  echo "Everything in place: you can run 'make run' / 'make serve' directly (after 'make weights')."
else
  echo "Next: make data && make cache && make train RUN_ID=E4a   (or re-run with --all to skip these)"
fi
