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
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/monza_triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/monza_inductor_cache}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/monza_pycache}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$PYTHONPYCACHEPREFIX" 2>/dev/null || true

# Stage network/FUSE-mounted virtualenv into local exec-capable disk (/tmp by default)
# once when sufficient free space headroom exists, avoiding remote metadata latency in
# multi-process pytest / vLLM / torchrun runs.
_stage_net_venv_to_local() {
  [ "${MONZA_DISABLE_LOCAL_STAGE:-0}" != "1" ] || return 0
  [ -n "${VIRTUAL_ENV:-}" ] && [ -d "${VIRTUAL_ENV:-}" ] || return 0
  local local_root="${MONZA_LOCAL_ENV_ROOT:-/tmp/monza_local_env}"
  local local_parent
  local_parent="$(dirname "$local_root")"
  case "$VIRTUAL_ENV" in
    "${local_root}"*) return 0 ;;
  esac

  if [ "${MONZA_FORCE_LOCAL_STAGE:-0}" != "1" ]; then
    [ -d "$local_parent" ] && [ -w "$local_parent" ] || return 0
    local src_fs dst_fs
    src_fs="$(df -PT "$VIRTUAL_ENV" 2>/dev/null | awk 'NR==2 {print $2}' || true)"
    case "$src_fs" in
      fuse*|nfs*|cifs*|9p*|lustre*) ;;
      *) return 0 ;;
    esac
    dst_fs="$(df -PT "$local_parent" 2>/dev/null | awk 'NR==2 {print $2}' || true)"
    case "$dst_fs" in
      fuse*|nfs*|cifs*|9p*|lustre*) return 0 ;;
    esac
    local local_avail_kb
    local_avail_kb="$(df -Pk "$local_parent" 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
    [ "${local_avail_kb:-0}" -ge 20971520 ] || return 0
  fi

  local orig_venv="$VIRTUAL_ENV"
  local orig_py_bin="${orig_venv}/bin/python3"
  [ -x "$orig_py_bin" ] || orig_py_bin="${orig_venv}/bin/python"
  [ -x "$orig_py_bin" ] || return 0

  local ready_file="${local_root}/.ready"
  local ready_src=""
  if [ -f "$ready_file" ]; then
    ready_src="$(cat "$ready_file" 2>/dev/null || true)"
  fi

  if [ "$ready_src" != "$orig_venv" ] || [ ! -x "${local_root}/venv/bin/python3" ]; then
    echo "[ae/_env] Staging network virtualenv (${orig_venv}) into ${local_root}..." >&2
    rm -rf "${local_root}.tmp" "$local_root" 2>/dev/null || true
    mkdir -p "$local_parent"

    local staged_ok=0
    local cache_tar
    cache_tar="$(dirname "$orig_venv")/.monza_local_env.tar"
    if [ "${MONZA_IGNORE_ENV_TAR:-0}" != "1" ] && [ "$local_root" = "/tmp/monza_local_env" ] && [ -f "$cache_tar" ]; then
      mkdir -p "${local_root}.tmp"
      if tar -xf "$cache_tar" -C "${local_root}.tmp" 2>/dev/null; then
        "$orig_py_bin" - "$orig_venv" "${local_root}.tmp/venv" <<'PY' || true
import glob
import os
import shutil
import sys

src_venv, dst_venv = sys.argv[1], sys.argv[2]
for dst_sp in glob.glob(os.path.join(dst_venv, "lib", "python*", "site-packages")):
    rel_sp = os.path.relpath(dst_sp, dst_venv)
    src_sp = os.path.join(src_venv, rel_sp)
    if not os.path.isdir(src_sp):
        continue
    for pat in ("*.pth", "*editable*"):
        for src_item in glob.glob(os.path.join(src_sp, pat)):
            dst_item = os.path.join(dst_sp, os.path.basename(src_item))
            if os.path.isdir(src_item) and not os.path.islink(src_item):
                shutil.copytree(src_item, dst_item, dirs_exist_ok=True)
            elif not os.path.islink(src_item):
                shutil.copy2(src_item, dst_item)
PY
        staged_ok=1
      else
        rm -rf "${local_root}.tmp" 2>/dev/null || true
      fi
    fi

    if [ "$staged_ok" -ne 1 ]; then
      if "$orig_py_bin" - "$orig_venv" "${local_root}.tmp" "$local_root" <<'PY'
import concurrent.futures
import os
import pathlib
import shutil
import sys

raw_venv = sys.argv[1]
abs_venv = os.path.abspath(raw_venv)
real_venv = os.path.realpath(raw_venv)
dst_root = pathlib.Path(sys.argv[2])
dst_venv = dst_root / "venv"
dst_py_root = dst_root / "python"
final_root = pathlib.Path(sys.argv[3])
final_venv = final_root / "venv"
final_py_root = final_root / "python"

def _follow_logical(path_str: str) -> str:
    cur = os.path.abspath(path_str)
    seen: set[str] = set()
    while os.path.islink(cur) and cur not in seen:
        seen.add(cur)
        target = os.readlink(cur)
        cur = target if os.path.isabs(target) else os.path.abspath(os.path.join(os.path.dirname(cur), target))
    return cur

py_candidates: list[str] = []
for cand_name in ("python3", "python"):
    py_exe = os.path.join(abs_venv, "bin", cand_name)
    if os.path.exists(py_exe) or os.path.islink(py_exe):
        py_candidates.append(_follow_logical(py_exe))
        py_candidates.append(os.path.realpath(py_exe))

orig_py_roots: list[str] = []
for resolved_py in py_candidates:
    if resolved_py.startswith(("/usr/", "/lib/", "/bin/", abs_venv + "/", real_venv + "/")):
        continue
    cand = pathlib.Path(resolved_py).parent.parent
    if cand.is_dir():
        for variant in (str(cand), os.path.realpath(cand)):
            if variant not in orig_py_roots:
                orig_py_roots.append(variant)

def _build_repls() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen_old: set[str] = set()
    for py_root in orig_py_roots:
        for old in (os.path.abspath(py_root), os.path.realpath(py_root)):
            if old not in seen_old:
                seen_old.add(old)
                pairs.append((old, str(final_py_root)))
    for old in (abs_venv, real_venv):
        if old not in seen_old:
            seen_old.add(old)
            pairs.append((old, str(final_venv)))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs

repls = _build_repls()

def mirror_tree(src_root: str, dst_dir: pathlib.Path, replacements: list[tuple[str, str]]) -> None:
    files_to_copy: list[tuple[str, str, bool]] = []
    symlinks: list[tuple[pathlib.Path, str]] = []

    def _scan(cur_src: str, cur_dst: pathlib.Path) -> None:
        cur_dst.mkdir(parents=True, exist_ok=True)
        in_bin = cur_dst.name == "bin"
        with os.scandir(cur_src) as it:
            for entry in it:
                name = entry.name
                tp = cur_dst / name
                if entry.is_symlink():
                    symlinks.append((tp, os.readlink(entry.path)))
                elif entry.is_dir(follow_symlinks=False):
                    if name == "__pycache__":
                        continue
                    _scan(entry.path, tp)
                else:
                    files_to_copy.append((entry.path, str(tp), in_bin))

    _scan(src_root, dst_dir)

    def _copy(item: tuple[str, str, bool]) -> None:
        sp, tp, is_bin = item
        shutil.copyfile(sp, tp)
        if is_bin:
            os.chmod(tp, 0o755)

    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
        for _ in pool.map(_copy, files_to_copy):
            pass

    for tp, raw_link in symlinks:
        new_link = raw_link
        for old, new in replacements:
            if new_link == old or new_link.startswith(old + "/"):
                new_link = new + new_link[len(old):]
                break
        if tp.exists() or tp.is_symlink():
            tp.unlink()
        os.symlink(new_link, tp)

if orig_py_roots:
    mirror_tree(orig_py_roots[0], dst_py_root, repls)

mirror_tree(real_venv, dst_venv, repls)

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
        if not raw.startswith(b"#!"):
            continue
        first, sep, rest = raw.partition(b"\n")
        updated = first
        for old, new in repls:
            old_b = old.encode("utf-8")
            if old_b in updated:
                updated = updated.replace(old_b, new.encode("utf-8"))
        if updated != first:
            st_mode = entry.stat().st_mode
            entry.write_bytes(updated + sep + rest)
            os.chmod(entry, st_mode)
PY
      then
        staged_ok=1
      else
        rm -rf "${local_root}.tmp" 2>/dev/null || true
      fi
    fi

    if [ "$staged_ok" -eq 1 ] && [ -d "${local_root}.tmp/venv" ]; then
      mv "${local_root}.tmp" "$local_root"
      local local_py="${local_root}/venv/bin/python3"
      [ -x "$local_py" ] || local_py="${local_root}/venv/bin/python"
      if [ -x "$local_py" ] && \
         "$local_py" -c "import os, sys, torch; assert os.path.realpath(sys.prefix).startswith(os.path.realpath('${local_root}'))" >/dev/null 2>&1; then
        printf '%s\n' "$orig_venv" > "$ready_file"
      else
        echo "[ae/_env] Local venv staging failed or target not exec-capable; falling back to ${orig_venv}" >&2
        rm -rf "$local_root" 2>/dev/null || true
        return 0
      fi
    else
      echo "[ae/_env] Local venv staging failed; falling back to ${orig_venv}" >&2
      rm -rf "${local_root}.tmp" 2>/dev/null || true
      return 0
    fi
  fi

  if [ -f "$ready_file" ] && [ -x "${local_root}/venv/bin/python3" ]; then
    export VIRTUAL_ENV="${local_root}/venv"
    export PATH="${local_root}/venv/bin:${PATH}"
    if [ "${PYTHON_BIN:-}" = "${orig_venv}/bin/python" ] || [ "${PYTHON_BIN:-}" = "${orig_venv}/bin/python3" ]; then
      export PYTHON_BIN="${local_root}/venv/bin/python3"
    fi
  fi
}

_resolve_default_model() {
  local name="$1"
  local hf_id="$2"
  local cand
  for cand in "$_AE_REPO_ROOT/models/$name" "/workspace/models/$name" "/models/$name"; do
    if [ -d "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  echo "$hf_id"
}
export MONZA_DEFAULT_MODEL_14B="${MONZA_DEFAULT_MODEL_14B:-$(_resolve_default_model Qwen3-14B Qwen/Qwen3-14B)}"
export MONZA_DEFAULT_MODEL_4B="${MONZA_DEFAULT_MODEL_4B:-$(_resolve_default_model Qwen3-4B Qwen/Qwen3-4B)}"

if [ -z "${VIRTUAL_ENV:-}" ]; then
  for _ae_venv in "$_AE_REPO_ROOT/.venv" "/workspace/venv"; do
    if [ -f "${_ae_venv}/bin/activate" ]; then
      # shellcheck disable=SC1090
      source "${_ae_venv}/bin/activate"
      break
    fi
  done
fi

_stage_net_venv_to_local
