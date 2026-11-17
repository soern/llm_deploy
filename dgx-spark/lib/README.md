# dgx-spark/lib: shared helpers

## Page-cache eviction (`evict-model-cache.sh`)

**Problem.** The DGX Spark (GB10) has 128 GB of unified memory shared by GPU
and CPU. After a model server loads its weights, Linux keeps the weight files
in the page cache (`buff/cache`). `cudaMemGetInfo` counts that cache as used,
so GPU tenants (vLLM, SGLang, our admission control) see far less free memory
than exists. Measured: evicting one deploy's weight files dropped `buff/cache`
17053 -> 5114 MB and raised free memory 14807 -> 26682 MB, immediately.

**What it does.** For every weight file under the model dirs it runs `sync`
(flush dirty pages) and then `dd iflag=nocache` (drop the file from the cache).
Symlinks are followed (HF stores blobs in a hub-level `blobs/` store, and
snapshots link into it); each file is evicted once, deduped by realpath.

**Which files** (no args, or any dir given):

- Size: only files larger than **50 MiB** (`-size +50M`).
- Name: `*.safetensors`, `*.gguf`, `*.bin`, `*.pt`, `*.pth`, `*.nemo`,
  `*.ckpt`, `*.onnx`, `*.engine`, `*.plan`, or any path containing a
  `*/blobs/*` component. HF blobs have no extension, so the `blobs/` rule is
  what catches them: `models--Org--Name/blobs/<hash>` is a symlink to
  `../../blobs/<xx>/<sha256>`, and both are reached through `find -L`.
- Skipped: files currently open by any visible process (see below).
- Skipped: files younger than `EVICT_MODEL_CACHE_MIN_AGE_MIN` minutes (when set).

**Open-file skip.** Before evicting, the script collects the device:inode of
every file open in `/proc/[0-9]*/fd`. A weight file that is open (a model being
loaded or a download in progress) is left alone and counted as
`skipped open`. Matching is by inode, not path: a container's fd links show the
path inside its mount namespace (`/root/.cache/...`), never the host path. As
a non-root user only your own processes are visible (so `start.sh` calls never
skip Docker's root-owned loaders); as root (the timer) the scan covers
everything. Processes that exit during the scan are ignored.

**Use from a start.sh** (scripts run with `set -euo pipefail`; the helper is
safe under those options, never changes the caller's shell options, IFS, traps
or working directory, and always returns 0):

```sh
source "${WORK_DIR}/../lib/evict-model-cache.sh"
evict_model_cache                 # before `docker run`: every deploy's weights
evict_model_cache "${HF_HOME}"    # after the readiness poll: this deploy's weights
```

With no args the default dirs are searched. The helper locates the deploy root
from its own real path (the parent of its directory, so the checkout's
`dgx-spark/`), or from `EVICT_MODEL_CACHE_ROOT` if that is set. Start scripts
keep sourcing the repo copy as the normal user; no root is involved.

**Run by hand:** `dgx-spark/lib/evict-model-cache.sh [DIR...]`. No root needed
for bind-mounted model dirs (files are world-readable).

**Default dirs (no args).** For each deploy folder in the root:
`.cache/huggingface`, `.models`, `models`; plus `EVICT_MODEL_CACHE_EXTRA_DIRS`;
plus `/var/lib/docker/volumes/<name>/_data` for volumes whose name matches
`EVICT_MODEL_CACHE_VOLUMES`. Docker named volumes are only readable as root,
so without root those are skipped silently. Compose prefixes volume names with
the project name, so the default patterns (`*_hf-cache *_model-cache
*huggingface*`) match the deploys' `hf-cache` and `model-cache` volumes.

**Environment variables**

| Variable | Effect |
|---|---|
| `EVICT_MODEL_CACHE=0` (or `false`, `no`) | Disable; logs "disabled" and does nothing. |
| `EVICT_MODEL_CACHE_ROOT=DIR` | Folder whose `*/` subfolders are deploys. Default: parent of the script's real directory. The systemd unit sets it to the checkout's `dgx-spark`. |
| `EVICT_MODEL_CACHE_EXTRA_DIRS=/a:/b` | Extra colon-separated dirs for the default search. |
| `EVICT_MODEL_CACHE_VOLUMES="*_hf-cache *_model-cache"` | Space-separated globs matched against docker volume names. Unset or empty: the default above. |
| `EVICT_MODEL_CACHE_MIN_AGE_MIN=N` | Only evict files whose mtime is older than N minutes (`find -mmin +N`). Default `0` = no limit. The timer uses 10, so in-progress downloads are left alone; `start.sh` calls use 0, so a fresh download is evicted right after the first load. |
| `EVICT_MODEL_CACHE_QUIET=1` | One summary line per run instead of the multi-line output. Implied when running under systemd. |

**Output.** Normal runs log `dirs`, `before`, the summary, and `after` (free
`buff/cache` and `available` in MiB). Quiet runs (systemd, or
`EVICT_MODEL_CACHE_QUIET=1`) log exactly one line per run, for example:

```
[evict-model-cache] evicted 12 files (2 failed, 1 skipped open), 23.41 GiB, in 1.8 s; buff/cache 17053 -> 5114 MiB
```

`failed` counts files `dd` could not read; they are not evicted and not
included in the GiB total. The GiB total covers only successful evictions.

## Timer (install once per Spark)

`evict-model-cache.timer` runs `evict-model-cache.service` every 2 minutes as
root, starting 2 minutes after boot. It exists because containers restarted by
Docker's restart policy reload weights without `start.sh`, and the compose-only
deploys (`canary-1b-v2`, `canary-1b-v2-nvfp8`, `faster-whisper`) have no
`start.sh`.

**Why an installed copy.** The timer does not run the file in the checkout.
The checkout is user-writable, and a file that root executes must not be
user-writable. So the install step copies the script to a root-owned path,
`/usr/local/lib/evict-model-cache/evict-model-cache.sh`, and the unit runs that
copy. The unit also runs with `NoNewPrivileges=yes`, `Nice=10`,
`IOSchedulingClass=idle`, and `TimeoutStartSec=300`. It sets
`EVICT_MODEL_CACHE_ROOT` to the checkout's `dgx-spark` folder (read-only use,
to find deploy dirs) and `EVICT_MODEL_CACHE_MIN_AGE_MIN=10`. Its
`RequiresMountsFor=` waits for the checkout's mount.

**Consequence:** after you change `evict-model-cache.sh` in the repo, re-run the
install step, or the timer keeps running the old copy.

**Install** (from `dgx-spark/lib`):

```sh
cd dgx-spark/lib
sudo install -D -o root -g root -m 755 evict-model-cache.sh /usr/local/lib/evict-model-cache/evict-model-cache.sh
sed -e "s|@DGX_SPARK_DIR@|$(cd .. && pwd)|" evict-model-cache.service | sudo tee /etc/systemd/system/evict-model-cache.service >/dev/null
sudo tee /etc/systemd/system/evict-model-cache.timer < evict-model-cache.timer >/dev/null
sudo systemctl daemon-reload && sudo systemctl enable --now evict-model-cache.timer
systemctl list-timers evict-model-cache.timer
journalctl -u evict-model-cache -f
```

Optional settings for the unit go in `/etc/default/evict-model-cache` as
`VAR=value` lines. The file is optional, and its values override the
`Environment=` lines in the unit.

**Uninstall:**

```sh
sudo systemctl disable --now evict-model-cache.timer
sudo rm -f /etc/systemd/system/evict-model-cache.service /etc/systemd/system/evict-model-cache.timer
sudo rm -rf /usr/local/lib/evict-model-cache
sudo rm -f /etc/default/evict-model-cache   # only if you created it
sudo systemctl daemon-reload
```

## Verify

- Watch `free -m` (the `buff/cache` and `available` columns) before and after a run.
- `fincore <weight file>` shows resident pages: `0B` after eviction.

## Caveats

- Pages mmapped by a running process stay cached while mapped. llama.cpp maps
  its GGUF, so its cache is not dropped while the server runs.
- Restarting a container re-reads its weights from disk, which refills the
  cache until the next eviction.
- Open files are skipped by design, so a file held open for a long time
  (for example a mapped GGUF) is never evicted by the helper.

`qwen-image-2.1/server.py` also evicts in-process when its admission control
finds memory short.
