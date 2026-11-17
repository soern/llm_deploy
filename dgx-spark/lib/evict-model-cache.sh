#!/usr/bin/env bash
# evict-model-cache.sh - drop model weight files from the Linux page cache.
#
# Why: DGX Spark (GB10) has 128 GB of unified memory shared by GPU and CPU.
# After a model server loads its weights, the kernel keeps the weight files
# in the page cache (buff/cache). cudaMemGetInfo counts that cache as USED,
# so GPU tenants (vLLM, SGLang, admission control in our servers) see far
# less free memory than really exists. Measured on the Spark: evicting one
# deploy's weight files dropped buff/cache 17053 -> 5114 MB and raised free
# memory 14807 -> 26682 MB, immediately.
#
# What: for each weight file (*.safetensors, *.gguf, *.bin, *.pt, *.pth,
# *.nemo, *.ckpt, *.onnx, *.engine, *.plan, and anything under a */blobs/*
# path; HF blobs have no extension) larger than 50 MiB under the given dirs,
# flush dirty pages (sync) and then drop the whole file from the cache
# (dd iflag=nocache). Symlinks are followed (HF stores blobs as
# models--X/blobs/<hash> -> ../../blobs/<xx>/<sha256>); files are deduped by
# realpath so a blob reached through several symlinks is evicted once.
# Files currently open by any visible process are skipped (a model being
# loaded or downloaded right now).
#
# Usage (source it from a start.sh that runs with `set -euo pipefail`):
#   source "${WORK_DIR}/../lib/evict-model-cache.sh"
#   evict_model_cache                 # before `docker run`: every deploy's weights
#   evict_model_cache "${HF_HOME}"    # after readiness: this deploy's weights
# Or run it directly:  ./evict-model-cache.sh [DIR...]
#
# Environment:
#   EVICT_MODEL_CACHE=0|false|no       disable (no-op, logs "disabled")
#   EVICT_MODEL_CACHE_ROOT=DIR         folder whose */ subfolders are deploys
#                                      (default: parent of this script's real dir)
#   EVICT_MODEL_CACHE_EXTRA_DIRS=a:b   colon-separated extra dirs (default search only)
#   EVICT_MODEL_CACHE_VOLUMES="g1 g2"  space-separated globs of docker volume names
#                                      (default: "*_hf-cache *_model-cache *huggingface*")
#   EVICT_MODEL_CACHE_MIN_AGE_MIN=N    only files whose mtime is older than N minutes
#                                      (default 0 = no age limit)
#   EVICT_MODEL_CACHE_QUIET=1          one summary line per run (also implied by systemd)
#
# Default dirs (no args): for every deploy folder in EVICT_MODEL_CACHE_ROOT:
# <deploy>/.cache/huggingface, <deploy>/.models, <deploy>/models; plus
# EVICT_MODEL_CACHE_EXTRA_DIRS; plus readable /var/lib/docker/volumes/<name>/_data
# whose <name> matches EVICT_MODEL_CACHE_VOLUMES.
#
# Root: not needed for bind-mounted model dirs (files are world-readable).
# Docker named-volume dirs are only readable as root; the systemd timer runs as root.
#
# Caveats: pages mmapped by a running process (e.g. llama.cpp maps its GGUF)
# are not dropped by the kernel while mapped; that is expected. A restarted
# container re-reads its weights from disk.
#
# Contract: always returns 0 and never changes the caller's shell options,
# IFS, traps or working directory (no set/shopt/cd here; every fallible command
# is guarded; all function variables are local; globals are _EVICT_-prefixed).

# Resolved ONCE, when the file is sourced or executed. Later cd by the caller
# or a symlinked script does not change it. Subshells only: no cd in the caller.
_EVICT_SELF="$(readlink -f -- "${BASH_SOURCE[0]:-$0}" 2>/dev/null)" || _EVICT_SELF=""
_EVICT_LIB_DIR=""
if [[ -n "${_EVICT_SELF}" ]]; then
  _EVICT_LIB_DIR="$(CDPATH= cd -- "$(dirname -- "${_EVICT_SELF}")" 2>/dev/null && pwd -P)" || _EVICT_LIB_DIR=""
fi

_evict_log() {
  printf '[evict-model-cache] %s\n' "$*" >&2 || true
}

# Prints "used/free/buff-cache/available" from the free -m Mem line (MiB).
_evict_mem() {
  local line=""
  line="$(free -m 2>/dev/null | awk '/^Mem:/ {print "used=" $3 " free=" $4 " buff/cache=" $6 " available=" $7 " (MiB)"}')" || line=""
  printf '%s' "${line:-n/a}"
}

# Prints the buff/cache value in MiB (number only, "?" if unknown).
_evict_bufcache_mib() {
  local v=""
  v="$(free -m 2>/dev/null | awk '/^Mem:/ {print $6}')" || v=""
  printf '%s' "${v:-?}"
}

# Prints the deploy root: EVICT_MODEL_CACHE_ROOT if set, else the parent of
# the script's real directory. Prints nothing if neither resolves.
_evict_root_dir() {
  local root="" real=""
  if [[ -n "${EVICT_MODEL_CACHE_ROOT:-}" ]]; then
    root="${EVICT_MODEL_CACHE_ROOT}"
  elif [[ -n "${_EVICT_LIB_DIR:-}" ]]; then
    root="${_EVICT_LIB_DIR}/.."
  fi
  [[ -n "${root}" ]] || return 0
  real="$(realpath -e -- "${root}" 2>/dev/null)" || real=""
  printf '%s' "${real}"
}

evict_model_cache() {
  local mode="${EVICT_MODEL_CACHE:-1}"
  case "${mode,,}" in
    0|false|no)
      _evict_log "disabled (EVICT_MODEL_CACHE=${mode})"
      return 0
      ;;
  esac

  local quiet=0
  if [[ -n "${INVOCATION_ID:-}" || "${EVICT_MODEL_CACHE_QUIET:-0}" == "1" ]]; then
    quiet=1
  fi

  local min_age="${EVICT_MODEL_CACHE_MIN_AGE_MIN:-0}"
  if [[ ! "${min_age}" =~ ^[0-9]+$ ]]; then
    _evict_log "ignoring invalid EVICT_MODEL_CACHE_MIN_AGE_MIN=${min_age}"
    min_age=0
  fi

  local root_dir=""
  root_dir="$(_evict_root_dir)" || root_dir=""

  # Collect candidate dirs.
  local -a cands=()
  local -a extras=()
  local -a vol_pats=()
  local d="" extra="" v="" name="" pat=""
  if (( $# > 0 )); then
    cands=("$@")
  else
    if [[ -n "${root_dir}" ]]; then
      for d in "${root_dir}"/*/; do
        [[ -d "${d}" ]] || continue
        d="${d%/}"
        cands+=("${d}/.cache/huggingface" "${d}/.models" "${d}/models")
      done
    fi
    IFS=':' read -r -a extras <<< "${EVICT_MODEL_CACHE_EXTRA_DIRS:-}" || true
    for extra in "${extras[@]+"${extras[@]}"}"; do
      if [[ -n "${extra}" ]]; then cands+=("${extra}"); fi
    done
    # Read the patterns with read -a: no pathname expansion of the globs here.
    IFS=' ' read -r -a vol_pats <<< "${EVICT_MODEL_CACHE_VOLUMES:-*_hf-cache *_model-cache *huggingface*}" || true
    if (( ${#vol_pats[@]} > 0 )); then
      for v in /var/lib/docker/volumes/*/_data; do
        [[ -d "${v}" && -r "${v}" ]] || continue
        name="${v%/_data}"
        name="${name##*/}"
        for pat in "${vol_pats[@]}"; do
          if [[ "${name}" == ${pat} ]]; then
            cands+=("${v}")
            break
          fi
        done
      done
    fi
  fi

  # Keep only existing dirs, normalized to absolute real paths.
  local -a dirs=()
  local real=""
  for d in "${cands[@]+"${cands[@]}"}"; do
    [[ -n "${d}" && -d "${d}" ]] || continue
    real="$(realpath -e -- "${d}" 2>/dev/null)" || real=""
    if [[ -n "${real}" ]]; then dirs+=("${real}"); fi
  done
  if (( ${#dirs[@]} == 0 )); then
    _evict_log "no model dirs found; nothing to do"
    return 0
  fi

  # Files open by any visible process (a model being loaded or
  # downloaded right now). Processes vanishing mid-scan just produce errors,
  # which are discarded. Non-path targets (sockets, pipes, anon inodes) are dropped.
  # Keyed by device:inode, not path: /proc/<pid>/fd links of a containerized
  # loader show the path inside its mount namespace (/root/.cache/...), which
  # never equals the host path; the inode is the same on both sides.
  local -A open_set=()
  local tgt=""
  while IFS= read -r -d '' tgt; do
    open_set["${tgt}"]=1
  done < <(find -L /proc/[0-9]*/fd -maxdepth 1 -type f -printf '%D:%i\0' 2>/dev/null || true)

  local -a find_args=()
  if (( min_age > 0 )); then find_args+=(-mmin "+${min_age}"); fi

  # Find weight files, dedupe by realpath, skip files open by a process.
  local -a files=()
  local -A seen=()
  local f="" id="" skipped_open=0
  while IFS= read -r -d '' f; do
    real="$(realpath -e -- "${f}" 2>/dev/null)" || real=""
    [[ -n "${real}" ]] || continue
    if [[ -z "${seen[${real}]:-}" ]]; then
      seen[${real}]=1
      id="$(stat -L -c '%d:%i' -- "${real}" 2>/dev/null)" || id=""
      if [[ -n "${id}" && -n "${open_set[${id}]:-}" ]]; then
        skipped_open=$(( skipped_open + 1 ))
      else
        files+=("${real}")
      fi
    fi
  done < <(find -L "${dirs[@]}" -type f -size +50M "${find_args[@]+"${find_args[@]}"}" \
             \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.bin' \
                -o -name '*.pt' -o -name '*.pth' -o -name '*.nemo' \
                -o -name '*.ckpt' -o -name '*.onnx' -o -name '*.engine' \
                -o -name '*.plan' -o -path '*/blobs/*' \) \
             -print0 2>/dev/null || true)

  local start="" end="" sz="" gib="" secs=""
  local before="" after=""
  local total=0 n=0 failed=0
  local bc_before="" bc_after=""
  start="$(date +%s.%N 2>/dev/null)" || start=""
  bc_before="$(_evict_bufcache_mib)"
  if [[ "${quiet}" == "0" ]]; then
    before="$(_evict_mem)"
    _evict_log "dirs: ${#dirs[@]}, weight files: ${#files[@]}, skipped open: ${skipped_open}, min age: ${min_age} min"
    _evict_log "before: ${before}"
  fi

  for f in "${files[@]+"${files[@]}"}"; do
    sz="$(stat -L -c %s -- "${f}" 2>/dev/null)" || sz=0
    # sync first: DONTNEED / nocache skip dirty pages (e.g. fresh downloads).
    sync -- "${f}" >/dev/null 2>&1 || true
    # GNU dd: iflag=nocache with count=0 drops the whole file from the cache.
    if dd if="${f}" iflag=nocache count=0 status=none >/dev/null 2>&1; then
      n=$(( n + 1 ))
      total=$(( total + ${sz:-0} ))
    else
      failed=$(( failed + 1 ))
    fi
  done

  bc_after="$(_evict_bufcache_mib)"
  end="$(date +%s.%N 2>/dev/null)" || end=""
  gib="$(awk -v b="${total}" 'BEGIN {printf "%.2f", b / 1073741824}' 2>/dev/null)" || gib="?"
  secs="$(awk -v s="${start:-0}" -v e="${end:-0}" 'BEGIN {printf "%.1f", e - s}' 2>/dev/null)" || secs="?"

  if [[ "${quiet}" == "1" ]]; then
    _evict_log "evicted ${n} files (${failed} failed, ${skipped_open} skipped open), ${gib:-?} GiB, in ${secs:-?} s; buff/cache ${bc_before} -> ${bc_after} MiB"
  else
    _evict_log "evicted ${n} files (${failed} failed, ${skipped_open} skipped open), ${gib:-?} GiB, in ${secs:-?} s"
    after="$(_evict_mem)"
    _evict_log "after:  ${after}"
  fi
  return 0
}

# Executed directly (not sourced): run with the given dirs.
if [[ "${BASH_SOURCE[0]:-}" == "${0}" ]]; then
  evict_model_cache "$@"
  exit 0
fi
