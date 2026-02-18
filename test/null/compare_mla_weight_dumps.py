#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, struct
from dataclasses import dataclass
import numpy as np
from itertools import permutations
from tinygrad import Tensor, fetch
from tinygrad.nn.state import ggml_data_to_tensor


@dataclass
class DumpEntry:
  name: str
  ggml_type: int
  ne: tuple[int, int, int, int]
  n_el: int
  file: str

@dataclass
class GGUFInfo:
  dims: tuple[int, ...]
  typ: int
  off: int


def _prod(xs: tuple[int, ...]) -> int:
  out = 1
  for x in xs: out *= int(x)
  return out


def _round_up(v:int, a:int) -> int:
  return (v + a - 1) // a * a


def _read_u64(f) -> int: return struct.unpack("<Q", f.read(8))[0]
def _read_u32(f) -> int: return struct.unpack("<I", f.read(4))[0]
def _read_i32(f) -> int: return struct.unpack("<i", f.read(4))[0]
def _read_str(f) -> str: return f.read(_read_u64(f)).decode("utf-8")


def _skip_value(f, typ:int) -> None:
  # GGUF value types
  fixed = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
  if typ in fixed:
    f.seek(fixed[typ], os.SEEK_CUR)
    return
  if typ == 8:  # string
    f.seek(_read_u64(f), os.SEEK_CUR)
    return
  if typ == 9:  # array
    sub = _read_i32(f)
    n = _read_u64(f)
    for _ in range(n): _skip_value(f, sub)
    return
  raise RuntimeError(f"unsupported GGUF kv type: {typ}")


def read_gguf_tensor_infos(path:str, wanted:set[str]) -> tuple[dict[str, GGUFInfo], int]:
  infos: dict[str, GGUFInfo] = {}
  with open(path, "rb") as f:
    magic = f.read(4)
    if magic != b"GGUF": raise RuntimeError("invalid GGUF magic")
    version = _read_i32(f)
    if version not in (2, 3): raise RuntimeError(f"unsupported GGUF version {version}")
    n_tensors, n_kv = struct.unpack("<qq", f.read(16))
    alignment = 32
    for _ in range(n_kv):
      k = _read_str(f)
      typ = _read_i32(f)
      if k == "general.alignment" and typ in (4, 5, 10, 11):
        # uint32/int32/uint64/int64
        if typ == 4: alignment = _read_u32(f)
        elif typ == 5: alignment = _read_i32(f)
        elif typ == 10: alignment = _read_u64(f)
        else: alignment = struct.unpack("<q", f.read(8))[0]
      else:
        _skip_value(f, typ)

    for _ in range(n_tensors):
      name = _read_str(f)
      nd = _read_u32(f)
      dims = tuple(_read_u64(f) for _ in range(nd))
      typ = _read_i32(f)
      off = _read_u64(f)
      if name in wanted:
        infos[name] = GGUFInfo(dims=dims, typ=typ, off=off)

    data_start = _round_up(f.tell(), alignment)
  return infos, data_start


def read_tiny_tensor_from_gguf(path:str, infos:dict[str, GGUFInfo], data_start:int, name:str) -> np.ndarray:
  info = infos[name]
  n = _prod(info.dims)
  block_sizes = {2:(32,18), 3:(32,20), 8:(32,34), 12:(256,144), 13:(256,176), 14:(256,210), 39:(32,17)}
  scalar_sizes = {0:4, 1:2, 16:1, 17:2, 18:4}
  if info.typ in block_sizes:
    epb, bpb = block_sizes[info.typ]
    nbytes = (n // epb) * bpb
  else:
    nbytes = scalar_sizes[info.typ] * n

  with open(path, "rb") as f:
    f.seek(data_start + info.off)
    raw = np.frombuffer(f.read(nbytes), dtype=np.uint8).copy()
  return ggml_data_to_tensor(Tensor(raw), n, info.typ).numpy().reshape(*reversed(info.dims))


def load_manifest(path:str) -> dict[str, DumpEntry]:
  out: dict[str, DumpEntry] = {}
  with open(path, encoding="utf-8") as f:
    for ln in f:
      ln = ln.rstrip("\n")
      if not ln: continue
      p = ln.split("\t")
      if len(p) != 8: continue
      name = p[0]
      out[name] = DumpEntry(name=name, ggml_type=int(p[1]), ne=(int(p[2]), int(p[3]), int(p[4]), int(p[5])), n_el=int(p[6]), file=p[7])
  return out


def read_llama_f32(root:str, e:DumpEntry) -> np.ndarray:
  arr = np.fromfile(os.path.join(root, e.file), dtype=np.float32)
  shape = tuple(d for d in (e.ne[3], e.ne[2], e.ne[1], e.ne[0]) if d > 1)
  if shape and int(np.prod(shape)) == arr.size:
    return arr.reshape(shape)
  return arr


def cos(a:np.ndarray, b:np.ndarray) -> float:
  af, bf = a.reshape(-1).astype(np.float32), b.reshape(-1).astype(np.float32)
  d = float(np.linalg.norm(af) * np.linalg.norm(bf))
  return 1.0 if d == 0.0 else float(np.dot(af, bf) / d)


def cmp(a:np.ndarray, b:np.ndarray) -> tuple[float, float, float]:
  d = np.abs(a.astype(np.float32) - b.astype(np.float32))
  return float(d.max()), float(d.mean()), cos(a, b)


def best_perm(a:np.ndarray, b:np.ndarray):
  if a.ndim != b.ndim: return None
  best = None
  for p in permutations(range(b.ndim)):
    bp = np.transpose(b, p)
    if bp.shape != a.shape: continue
    mx, mean, c = cmp(a, bp)
    s = (c, -mx, -mean)
    if best is None or s > best[0]:
      best = (s, p, mx, mean, c)
  return best


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--gguf", required=True)
  p.add_argument("--dump-dir", default="/tmp/llama_tensors")
  args = p.parse_args()

  mpath = os.path.join(args.dump_dir, "weights_manifest.tsv")
  if not os.path.exists(mpath):
    raise SystemExit(f"missing {mpath}")
  entries = load_manifest(mpath)

  targets = [
    "blk.0.attn_k_b.weight",
    "blk.0.attn_v_b.weight",
    "blk.1.attn_k_b.weight",
    "blk.1.attn_v_b.weight",
  ]
  missing = [t for t in targets if t not in entries]
  if missing:
    raise SystemExit(f"missing dumped tensors: {missing}")

  gguf_path = str(fetch(args.gguf)) if args.gguf.startswith(("http://", "https://")) else args.gguf
  infos, data_start = read_gguf_tensor_infos(gguf_path, set(targets))
  missing_gguf = [t for t in targets if t not in infos]
  if missing_gguf:
    raise SystemExit(f"missing gguf tensor infos: {missing_gguf}")

  any_bad = False
  for t in targets:
    ll = read_llama_f32(args.dump_dir, entries[t])
    tg = read_tiny_tensor_from_gguf(gguf_path, infos, data_start, t)
    if ll.shape == tg.shape:
      mx, mean, c = cmp(ll, tg)
      print(f"{t}: exact shape={ll.shape} max_abs={mx:.6g} mean_abs={mean:.6g} cos={c:.9g}")
      if mx > 1e-4 and c < 0.99999: any_bad = True
    else:
      bp = best_perm(ll, tg)
      if bp is None:
        print(f"{t}: shape mismatch llama={ll.shape} tinygrad={tg.shape} (no permutation match)")
        any_bad = True
      else:
        _, perm, mx, mean, c = bp
        print(f"{t}: permuted tinygrad{perm} -> shape={ll.shape} max_abs={mx:.6g} mean_abs={mean:.6g} cos={c:.9g}")
        if mx > 1e-4 and c < 0.99999: any_bad = True

  if any_bad:
    raise SystemExit(1)
  print("all compared tensors match within tolerance")


if __name__ == "__main__":
  main()
