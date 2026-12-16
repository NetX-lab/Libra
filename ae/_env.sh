#!/usr/bin/env bash
# Ensure RL_Framework package alias resolves even when checkout dir is named Monza/
if [ -n "${BASH_VERSION:-}" ]; then
  _AE_SRC="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
  eval '_AE_SRC="${(%):-%N}"'
else
  _AE_SRC="$0"
fi
_AE_REPO_ROOT="$(cd "$(dirname "$_AE_SRC")/.." && pwd)"
mkdir -p "$_AE_REPO_ROOT/build/pypkg"
if [ ! -L "$_AE_REPO_ROOT/build/pypkg/RL_Framework" ] || [ "$(readlink "$_AE_REPO_ROOT/build/pypkg/RL_Framework")" != "$_AE_REPO_ROOT" ]; then
  ln -sfn "$_AE_REPO_ROOT" "$_AE_REPO_ROOT/build/pypkg/RL_Framework"
fi
export PYTHONPATH="$_AE_REPO_ROOT/build/pypkg:$_AE_REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

# Stage network/FUSE-mounted virtualenv into local /dev/shm RAM disk once when
# sufficient /dev/shm headroom exists, avoiding remote metadata latency in
# multi-process pytest / vLLM / torchrun runs.
_stage_net_venv_to_shm() {
  [ "${MONZA_DISABLE_SHM_STAGE:-0}" != "1" ] || return 0
  [ -n "${VIRTUAL_ENV:-}" ] && [ -d "${VIRTUAL_ENV:-}" ] || return 0
  local shm_root="${MONZA_SHM_ROOT:-/dev/shm/monza_shm_env}"
  case "$VIRTUAL_ENV" in
    "${shm_root}"*) return 0 ;;
  esac

  if [ "${MONZA_FORCE_SHM_STAGE:-0}" != "1" ]; then
    [ -d /dev/shm ] && [ -w /dev/shm ] || return 0
    local fs_type
    fs_type="$(df -PT "$VIRTUAL_ENV" 2>/dev/null | awk 'NR==2 {print $2}' || true)"
    case "$fs_type" in
      fuse*|nfs*|cifs*|9p*|lustre*) ;;
      *) return 0 ;;
    esac
    local shm_avail_kb
    shm_avail_kb="$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
    [ "${shm_avail_kb:-0}" -ge 26214400 ] || return 0
  fi

  local orig_venv="$VIRTUAL_ENV"
  local orig_py_bin="${orig_venv}/bin/python3"
  [ -x "$orig_py_bin" ] || orig_py_bin="${orig_venv}/bin/python"
  [ -x "$orig_py_bin" ] || return 0

  local ready_file="${shm_root}/.ready"
  local ready_src=""
  if [ -f "$ready_file" ]; then
    ready_src="$(cat "$ready_file" 2>/dev/null || true)"
  fi

  if [ "$ready_src" != "$orig_venv" ] || [ ! -x "${shm_root}/venv/bin/python3" ]; then
    echo "[ae/_env] Staging network virtualenv (${orig_venv}) into ${shm_root}..." >&2
    rm -rf "${shm_root}.tmp" "$shm_root" 2>/dev/null || true
    if "$orig_py_bin" - "$orig_venv" "${shm_root}.tmp" <<'PY'
import concurrent.futures
import os
import pathlib
import shutil
import sys

orig_venv = os.path.realpath(sys.argv[1])
dst_root = pathlib.Path(sys.argv[2])
dst_venv = dst_root / "venv"
dst_py_root = dst_root / "python"

# Detect standalone relocatable Python installation outside system /usr (e.g. uv python)
py_exe = pathlib.Path(orig_venv) / "bin" / "python"
resolved_py = os.path.realpath(py_exe)
orig_py_root = None
if not resolved_py.startswith(("/usr/", "/lib/", "/bin/", orig_venv + "/")):
    # Walk up from .../bin/pythonX.Y to find the installation root (parent of bin/)
    cand = pathlib.Path(resolved_py).parent.parent
    # If parent dir is sibling python/<flavor> under a shared python dir, stage cand
    if cand.is_dir():
        orig_py_root = str(cand)

def mirror_tree(src_root: str, dst_dir: pathlib.Path, replacements: list[tuple[str, str]]) -> None:
    src_path = pathlib.Path(src_root)
    files_to_copy: list[tuple[pathlib.Path, pathlib.Path]] = []
    symlinks: list[tuple[pathlib.Path, str]] = []

    for root, dirs, files in os.walk(src_root, followlinks=False):
        rel = pathlib.Path(root).relative_to(src_path)
        target_dir = dst_dir / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for d in list(dirs):
            dp = pathlib.Path(root) / d
            if dp.is_symlink():
                dirs.remove(d)
                symlinks.append((target_dir / d, os.readlink(dp)))
        for f in files:
            sp = pathlib.Path(root) / f
            tp = target_dir / f
            if sp.is_symlink():
                symlinks.append((tp, os.readlink(sp)))
            else:
                files_to_copy.append((sp, tp))

    def _copy(pair: tuple[pathlib.Path, pathlib.Path]) -> None:
        shutil.copy2(pair[0], pair[1])

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        for _ in pool.map(_copy, files_to_copy):
            pass

    for tp, raw_link in symlinks:
        new_link = raw_link
        for old, new in replacements:
            if new_link == old or new_link.startswith(old + "/"):
                new_link = new + new_link[len(old):]
        if tp.exists() or tp.is_symlink():
            tp.unlink()
        os.symlink(new_link, tp)

repls = [(orig_venv, str(dst_venv))]
if orig_py_root:
    repls.insert(0, (orig_py_root, str(dst_py_root)))
    mirror_tree(orig_py_root, dst_py_root, repls)

mirror_tree(orig_venv, dst_venv, repls)

cfg = dst_venv / "pyvenv.cfg"
if cfg.is_file():
    text = cfg.read_text(encoding="utf-8")
    for old, new in repls:
        text = text.replace(old, new)
    cfg.write_text(text, encoding="utf-8")

bin_dir = dst_venv / "bin"
if bin_dir.is_dir():
    for entry in bin_dir.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            raw = entry.read_bytes()
        except OSError:
            continue
        if raw.startswith(b"#!") and orig_venv.encode("utf-8") in raw.splitlines()[0]:
            first, sep, rest = raw.partition(b"\n")
            updated = first.replace(orig_venv.encode("utf-8"), str(dst_venv).encode("utf-8")) + sep + rest
            st_mode = entry.stat().st_mode
            entry.write_bytes(updated)
            os.chmod(entry, st_mode)
PY
    then
      if [ -x "${shm_root}.tmp/venv/bin/python3" ] && \
         "${shm_root}.tmp/venv/bin/python3" -c "import sys; assert sys.prefix.startswith('${shm_root}')" >/dev/null 2>&1; then
        mv "${shm_root}.tmp" "$shm_root"
        printf '%s\n' "$orig_venv" > "$ready_file"
      else
        rm -rf "${shm_root}.tmp" 2>/dev/null || true
        return 0
      fi
    else
      rm -rf "${shm_root}.tmp" 2>/dev/null || true
      return 0
    fi
  fi

  if [ -f "$ready_file" ] && [ -x "${shm_root}/venv/bin/python3" ]; then
    export VIRTUAL_ENV="${shm_root}/venv"
    export PATH="${shm_root}/venv/bin:${PATH}"
    if [ "${PYTHON_BIN:-}" = "${orig_venv}/bin/python" ] || [ "${PYTHON_BIN:-}" = "${orig_venv}/bin/python3" ]; then
      export PYTHON_BIN="${shm_root}/venv/bin/python3"
    fi
  fi
}

_stage_net_venv_to_shm
