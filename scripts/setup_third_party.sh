#!/usr/bin/env bash
# Clone the three upstream repos that the RADIOv4 pipeline vendors under
# third_party/ at the exact commits we tested against. Run once after cloning
# this repo; third_party/ itself is gitignored.

set -euo pipefail
cd "$(dirname "$0")/.."

declare -A REPOS=(
  [RADIO]="https://github.com/NVlabs/RADIO.git fbd19ec1e68483482d7d96a59cb639880a8b33ed"
  [sam3-radio]="https://github.com/mranzinger/sam3-radio.git 9fcfaac3986eb8b763bb0134ab3698fa1f06df47"
  [FeatSharp]="https://github.com/NVlabs/FeatSharp.git 6ce9b18e501dd136a63bf852ec02a15cbe82491d"
)

mkdir -p third_party
for name in "${!REPOS[@]}"; do
  read -r url commit <<<"${REPOS[$name]}"
  dest="third_party/$name"
  if [[ -d "$dest/.git" ]]; then
    echo "[setup] $name already present, checking out $commit"
    git -C "$dest" fetch --depth 1 origin "$commit" 2>/dev/null || git -C "$dest" fetch origin
    git -C "$dest" checkout -q "$commit"
  else
    echo "[setup] cloning $name @ $commit"
    git clone "$url" "$dest"
    git -C "$dest" checkout -q "$commit"
  fi
done

echo "[setup] done. Upstream licenses apply inside third_party/* — review LICENSE files before redistribution."
