#!/usr/bin/env bash
# Fetch the pinned DeepSeek V4.1 Flash 1017 VQ GGUF into /models: 40 base parts, the vision sidecar and the two
# 1017 Engram shards (about 318 GB), each checked against the pinned SHA256SUMS. The parts are then joined into
# the base GGUF in place, deleting each part once it is appended, so joining needs one part of extra disk.
# Resumable at every step, and a no-op once the base and Engram stamps match.
set -euo pipefail

dest=/models
model_id=${MODEL_ID:-Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF}
revision=${MODEL_REVISION:-f81ee2e9801fcc58fd51ae75dd827467ffc0b9e5}
vision=${VISION:-on}
jobs=${DOWNLOAD_JOBS:-4}
base=DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf
sidecar=DeepSeek-V4.1-Flash.vision.gguf
engram=(deepseek-engram/model-00047-of-00048.safetensors deepseek-engram/model-00048-of-00048.safetensors)
# sha256 of SHA256SUMS at the pinned revision. Every other checksum comes from that file.
sums_sha=6b98a0a8923558f69ad53a9d60c29332b984a59f8109a6115c7c88e684763b19
# Part sizes from the model card: 24 x 2,838,915,986 B, then 16 x 2,838,915,985 B.
part_big=2838915986

fetch_raw() {
  local name=$1 path=$2
  local -a auth=()
  [[ -n ${HF_TOKEN:-} ]] && auth=(-H "Authorization: Bearer ${HF_TOKEN}")
  curl -fsSL --retry 8 --retry-delay 2 --retry-all-errors -C - "${auth[@]}" --output "$path" \
    "https://huggingface.co/${model_id}/resolve/${revision}/${name}"
}

expect_sha() { awk -v f="$1" '$2 == f { print $1 }' "$dest/SHA256SUMS"; }

# Download one file and check it. A stamp records the revision and checksum, so a restart skips it.
fetch() {
  local name=$1 path=$dest/$1 stamp
  stamp=$dest/.stamps/${name//\//_}
  local expect
  expect=$(expect_sha "$name")
  [[ -n $expect ]] || { echo "no checksum for $name in SHA256SUMS" >&2; return 1; }
  if [[ -f $stamp && $(<"$stamp") == "$revision $expect" ]]; then
    return 0
  fi
  mkdir -p "$(dirname "$path")"
  echo "downloading $name"
  fetch_raw "$name" "$path"
  if [[ $(sha256sum "$path" | awk '{ print $1 }') != "$expect" ]]; then
    echo "checksum mismatch for $name, downloading again" >&2
    rm -f "$path"
    fetch_raw "$name" "$path"
    [[ $(sha256sum "$path" | awk '{ print $1 }') == "$expect" ]] || { echo "checksum mismatch for $name" >&2; return 1; }
  fi
  printf '%s %s\n' "$revision" "$expect" >"$stamp"
  echo "verified $name"
}

mkdir -p "$dest/.stamps"
fetch_raw SHA256SUMS "$dest/SHA256SUMS.tmp"
[[ $(sha256sum "$dest/SHA256SUMS.tmp" | awk '{ print $1 }') == "$sums_sha" ]] || {
  echo "SHA256SUMS does not match the pinned checksum" >&2; exit 1; }
mv "$dest/SHA256SUMS.tmp" "$dest/SHA256SUMS"

base_expect=$(expect_sha "$base")
base_stamp=$dest/.stamps/$base
if [[ -f $base_stamp && $(<"$base_stamp") == "$revision $base_expect" ]]; then
  echo "present $base"
else
  # Parts already appended to the base are gone from disk; their count is in .stamps/joined.
  joined=0
  [[ -f $dest/.stamps/joined ]] && joined=$(<"$dest/.stamps/joined")
  # A stop between appending a part and deleting it leaves that part behind.
  if (( joined > 0 )); then rm -f "$dest/$base.part$(printf '%02d' "$joined")-of-40"; fi
  todo=()
  for i in $(seq -w "$((joined + 1))" 40); do todo+=("$base.part$i-of-40"); done
  export -f fetch fetch_raw expect_sha
  export dest model_id revision HF_TOKEN
  if (( ${#todo[@]} > 0 )); then
    # shellcheck disable=SC2016 # $1 expands in the child bash.
    printf '%s\n' "${todo[@]}" | xargs -P "$jobs" -I{} bash -c 'fetch "$1"' _ {}
  fi

  echo "joining the parts into $base"
  for i in $(seq "$((joined + 1))" 40); do
    n=$(printf '%02d' "$i")
    # Cut back to the bytes of the parts already joined, in case a previous run stopped mid-append.
    size=$(( (i - 1) <= 24 ? (i - 1) * part_big : 24 * part_big + (i - 25) * (part_big - 1) ))
    touch "$dest/$base"
    truncate -s "$size" "$dest/$base"
    cat "$dest/$base.part$n-of-40" >>"$dest/$base"
    echo "$i" >"$dest/.stamps/joined"
    rm -f "$dest/$base.part$n-of-40"
  done
  echo "checking sha256 of $base"
  [[ $(sha256sum "$dest/$base" | awk '{ print $1 }') == "$base_expect" ]] || {
    echo "the joined $base does not match SHA256SUMS; remove $dest/.stamps and retry" >&2; exit 1; }
  printf '%s %s\n' "$revision" "$base_expect" >"$base_stamp"
  echo "verified $base"
fi

for name in "${engram[@]}"; do fetch "$name"; done
if [[ $vision != off ]]; then fetch "$sidecar"; fi
exit 0
