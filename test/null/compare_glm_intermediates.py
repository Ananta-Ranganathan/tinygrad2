#!/usr/bin/env python3
from __future__ import annotations
import argparse, ast, os, re, sys
from dataclasses import dataclass
import numpy as np

GGML_DTYPE_MAP = {
  "F16": np.float16, "F32": np.float32, "F64": np.float64,
  "I8": np.int8, "I16": np.int16, "I32": np.int32, "I64": np.int64,
  "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "U64": np.uint64,
}

@dataclass
class LlamaEntry:
  dump_id:int
  n_tokens:int
  name:str
  dtype:str
  ne:tuple[int,int,int,int]
  file:str

@dataclass
class TinyEntry:
  dump_id:int
  name:str
  dtype:str
  shape:tuple[int,...]
  file:str

def _select_prefill_dump_id(rows:list[tuple[int,int]]) -> int:
  if not rows: raise RuntimeError("no dump ids found")
  # choose dump with largest n_tokens; break ties by latest dump id
  best = max(rows, key=lambda x: (x[1], x[0]))
  return best[0]

def canonical_llama_name(raw:str) -> str|None:
  s = raw.strip()
  if not s: return None
  if "(" in s: return None  # skip view/permuted/cont/copy intermediates
  if s == "embd": return "emb"
  if s in ("result_norm", "result_output"): return s
  m = re.match(r"([A-Za-z0-9_]+)-(\d+)$", s)
  if not m: return None
  base, layer = m.group(1), int(m.group(2))
  map_base = {
    "attn_norm": "attn_norm",
    "q": "q",
    "q_nope": "q_nope",
    "q_nope_absorbed": "q_nope_absorbed",
    "q_pe": "q_pe_rope",
    "kv_cmpr_pe": "kv_cmpr_pe",
    # llama.cpp emits "kv_cmpr" twice; final one is post-RMSNorm.
    "kv_cmpr": "kv_cmpr_norm",
    "Qcur": "Qcur",
    "Kcur": "Kcur",
    "ffn_out": "ffn_out",
    "l_out": "l_out",
  }.get(base)
  if map_base is None: return None
  return f"blk.{layer}.{map_base}"

def load_llama_manifest(path:str, dump_id:int|None) -> dict[str, LlamaEntry]:
  out: dict[str, LlamaEntry] = {}
  rows: list[tuple[int,int]] = []
  all_rows: list[tuple[int,int,str,str,tuple[int,int,int,int],str]] = []
  with open(path, encoding="utf-8") as f:
    for ln in f:
      ln = ln.rstrip("\n")
      if not ln: continue
      parts = ln.split("\t")
      if len(parts) < 12: continue
      did = int(parts[0])
      ntok = int(parts[2])
      rows.append((did, ntok))
      all_rows.append((did, ntok, parts[4], parts[5], (int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])), parts[11]))
  if dump_id is None:
    dump_id = _select_prefill_dump_id(rows)
  for did, ntok, raw_name, dtype, ne, file in all_rows:
    if did != dump_id: continue
    name = canonical_llama_name(raw_name)
    if name is None: continue
    # keep latest occurrence for a canonical name (typically post-op callback value)
    out[name] = LlamaEntry(did, ntok, name, dtype, ne, file)
  return out

def load_tiny_manifest(path:str, dump_id:int|None) -> dict[str, TinyEntry]:
  out: dict[str, TinyEntry] = {}
  ids: list[int] = []
  with open(path, encoding="utf-8") as f:
    for ln in f:
      ln = ln.rstrip("\n")
      if not ln: continue
      parts = ln.split("\t")
      if len(parts) < 9: continue
      did = int(parts[0])
      ids.append(did)
      name = parts[4]
      if dump_id is None or did == dump_id:
        out[name] = TinyEntry(did, name, parts[5], tuple(ast.literal_eval(parts[6])), parts[8])
  if dump_id is None:
    if not ids: raise RuntimeError("no tinygrad dump ids found")
    did = max(ids)
    out = {k:v for k,v in out.items() if v.dump_id == did}
  return out

def read_llama_tensor(root:str, e:LlamaEntry) -> np.ndarray:
  key = e.dtype.upper()
  if key == "BF16": key = "F16"  # best-effort for compare path
  dt = GGML_DTYPE_MAP.get(key)
  if dt is None: raise RuntimeError(f"unsupported ggml dtype in manifest: {e.dtype} for {e.name}")
  arr = np.fromfile(os.path.join(root, e.file), dtype=dt)
  shape = tuple(d for d in (e.ne[3], e.ne[2], e.ne[1], e.ne[0]) if d > 1)
  if shape and int(np.prod(shape)) <= arr.size: arr = arr[:int(np.prod(shape))].reshape(shape)
  return arr

def read_tiny_tensor(root:str, e:TinyEntry) -> np.ndarray:
  return np.load(os.path.join(root, e.file), allow_pickle=False)

def maybe_align(name:str, ll:np.ndarray, tg:np.ndarray) -> tuple[np.ndarray,np.ndarray]:
  # Common ggml/tinygrad layout mismatch for sequence activations:
  # llama: [D, T], tinygrad: [1, T, D]
  if ll.ndim == 2 and tg.ndim == 3 and tg.shape[0] == 1 and ll.shape[1] == tg.shape[1] and ll.shape[0] == tg.shape[2]:
    ll = ll.T[None, :, :]
  # logits path: llama often [V, T], tinygrad [1, T, V]
  if name == "result_output" and ll.ndim == 2 and tg.ndim == 3 and tg.shape[0] == 1 and ll.shape[1] == tg.shape[1] and ll.shape[0] == tg.shape[2]:
    ll = ll.T[None, :, :]
  # llama decoder output rows are often only for final token; tinygrad may dump full sequence
  if name in ("result_norm", "result_output") and ll.ndim == 1 and tg.ndim == 3 and tg.shape[0] == 1 and ll.shape[0] == tg.shape[2]:
    tg = tg[:, -1, :]
  # General case: llama dumps often represent a single-token decode path.
  # Reduce tinygrad to a compatible single-token view by squeezing batch-1 dims
  # and selecting the last token on the penultimate axis when needed.
  if tg.shape != ll.shape:
    x = tg
    # squeeze singleton dims first
    while x.ndim > ll.ndim and 1 in x.shape:
      x = np.squeeze(x, axis=next(i for i,s in enumerate(x.shape) if s == 1))
    # MLA attention tensors can differ as [T,H,D] (llama) vs [H,T,D] (tinygrad).
    if x.ndim == 3 and ll.ndim == 3 and x.shape[0] == ll.shape[1] and x.shape[1] == ll.shape[0] and x.shape[2] == ll.shape[2]:
      x = np.transpose(x, (1, 0, 2))
    # then drop extra dims by taking last along token-like axis
    while x.ndim > ll.ndim:
      axis = max(0, x.ndim - 2)
      x = np.take(x, indices=x.shape[axis]-1, axis=axis)
    tg = x
  return ll, tg

def metrics(a:np.ndarray, b:np.ndarray) -> dict[str,float]:
  af = a.astype(np.float32, copy=False).reshape(-1)
  bf = b.astype(np.float32, copy=False).reshape(-1)
  if af.size != bf.size: return {"size_mismatch": float(abs(af.size - bf.size))}
  diff = np.abs(af - bf)
  denom = (np.linalg.norm(af) * np.linalg.norm(bf))
  cos = float(np.dot(af, bf) / denom) if denom > 0 else 1.0
  return {
    "max_abs": float(diff.max(initial=0.0)),
    "mean_abs": float(diff.mean() if diff.size else 0.0),
    "rmse": float(np.sqrt(np.mean((af-bf)**2)) if diff.size else 0.0),
    "cosine": cos,
    "n": float(af.size),
  }

def sort_name(name:str):
  if name == "emb": return (-1, 0, name)
  if name == "result_norm": return (10**6, 0, name)
  if name == "result_output": return (10**6, 1, name)
  m = re.match(r"blk\.(\d+)\.(.+)", name)
  if not m: return (10**5, 0, name)
  return (int(m.group(1)), 0, m.group(2))

def main():
  ap = argparse.ArgumentParser(description="Compare tinygrad and llama.cpp intermediate tensor dumps")
  ap.add_argument("--llama-dir", default="/tmp/llama_tensors")
  ap.add_argument("--tinygrad-dir", default="/tmp/tinygrad_tensors")
  ap.add_argument("--llama-dump-id", type=int, default=None)
  ap.add_argument("--tinygrad-dump-id", type=int, default=None)
  ap.add_argument("--name-regex", default="")
  ap.add_argument("--atol", type=float, default=2e-2)
  ap.add_argument("--rtol", type=float, default=2e-2)
  ap.add_argument("--max-report", type=int, default=30)
  args = ap.parse_args()

  ll_manifest = os.path.join(args.llama_dir, "manifest.tsv")
  tg_manifest = os.path.join(args.tinygrad_dir, "manifest.tsv")
  if not os.path.exists(ll_manifest):
    raise SystemExit(f"missing llama manifest: {ll_manifest}")
  if not os.path.exists(tg_manifest):
    raise SystemExit(f"missing tinygrad manifest: {tg_manifest}")
  ll = load_llama_manifest(ll_manifest, args.llama_dump_id)
  tg = load_tiny_manifest(tg_manifest, args.tinygrad_dump_id)

  names = sorted(set(ll.keys()) & set(tg.keys()), key=sort_name)
  if args.name_regex:
    rx = re.compile(args.name_regex)
    names = [n for n in names if rx.search(n)]
  if not names:
    print("no common tensor names found between manifests")
    print(f"llama names={len(ll)} tinygrad names={len(tg)}")
    sys.exit(2)

  print(f"common_tensors={len(names)}")
  bad = []
  shown = 0
  for n in names:
    try:
      la = read_llama_tensor(args.llama_dir, ll[n])
    except RuntimeError as e:
      print(f"{n}: skipped ({e})")
      continue
    ta = read_tiny_tensor(args.tinygrad_dir, tg[n])
    la, ta = maybe_align(n, la, ta)
    mm = metrics(la, ta)
    if "size_mismatch" in mm:
      bad.append((n, mm))
      if shown < args.max_report:
        print(f"{n}: size mismatch llama={la.shape} tinygrad={ta.shape}")
        shown += 1
      continue
    tol = args.atol + args.rtol * float(np.max(np.abs(la.astype(np.float32, copy=False))))
    ok = mm["max_abs"] <= tol
    if not ok: bad.append((n, mm))
    if shown < args.max_report:
      print(
        f"{n}: shape={la.shape} max_abs={mm['max_abs']:.6g} mean_abs={mm['mean_abs']:.6g} "
        f"rmse={mm['rmse']:.6g} cos={mm['cosine']:.6g} {'OK' if ok else 'BAD'}"
      )
      shown += 1

  if bad:
    n, mm = bad[0]
    print(f"\nfirst_divergence={n} metrics={mm}")
    sys.exit(1)
  print("\nall common tensors within tolerance")

if __name__ == "__main__":
  main()
