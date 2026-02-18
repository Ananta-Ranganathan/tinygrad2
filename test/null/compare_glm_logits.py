#!/usr/bin/env python3
from __future__ import annotations
import argparse, pathlib, math
import numpy as np

from tinygrad import Tensor
from tinygrad.apps.llm import Transformer, SimpleTokenizer, build_chat_prompt_ids

try:
  import torch
  from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception as e:
  raise SystemExit(f"missing deps for this script: {e}\nInstall: pip install torch transformers")


def topk_np(x: np.ndarray, k: int) -> tuple[list[int], list[float]]:
  idx = np.argpartition(x, -k)[-k:]
  idx = idx[np.argsort(x[idx])[::-1]]
  return idx.astype(int).tolist(), x[idx].astype(float).tolist()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
  den = (np.linalg.norm(a) * np.linalg.norm(b))
  return float(np.dot(a, b) / den) if den != 0 else float("nan")


def tinygrad_logits(model: Transformer, token_ids: list[int]) -> np.ndarray:
  t = Tensor([token_ids], dtype="int32")
  x = model.token_embd(t)
  for blk in model.blk: x = blk(x, 0)
  return model.output(model.output_norm(x))[:, -1, :].float().numpy()[0]


def tinygrad_next_logits(model: Transformer, token_ids: list[int], next_id: int) -> np.ndarray:
  # prefill to initialize caches
  _ = tinygrad_logits(model, token_ids)
  t = Tensor([[next_id]], dtype="int32")
  x = model.token_embd(t)
  for blk in model.blk: x = blk(x, len(token_ids))
  return model.output(model.output_norm(x))[:, -1, :].float().numpy()[0]


def load_tinygrad_model(gguf_path_or_url: str, max_context: int):
  gguf = Tensor.from_url(gguf_path_or_url) if gguf_path_or_url.startswith(("http://", "https://")) else Tensor(pathlib.Path(gguf_path_or_url))
  return Transformer.from_gguf(gguf, max_context=max_context, realize=True)


def load_hf_model(hf_repo: str, hf_gguf_file: str, dtype: str, tokenizer_repo: str|None=None):
  dt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
  tok = None
  if tokenizer_repo:
    try:
      tok = AutoTokenizer.from_pretrained(tokenizer_repo, use_fast=False, trust_remote_code=True)
    except Exception as e:
      print(f"warning: failed to load HF tokenizer from {tokenizer_repo}: {e}")
  mdl = AutoModelForCausalLM.from_pretrained(hf_repo, gguf_file=hf_gguf_file, torch_dtype=dt, device_map="auto")
  mdl.eval()
  return tok, mdl


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--gguf", required=True, help="Local path or URL to GGUF (your exact file)")
  p.add_argument("--hf_repo", default="unsloth/GLM-4.7-Flash-GGUF", help="HF repo containing same GGUF")
  p.add_argument("--hf_gguf_file", default="GLM-4.7-Flash-MXFP4_MOE.gguf")
  p.add_argument("--tokenizer_repo", default="", help="Optional tokenizer repo override")
  p.add_argument("--prompt", default="Hi")
  p.add_argument("--max_context", type=int, default=256)
  p.add_argument("--topk", type=int, default=10)
  p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
  args = p.parse_args()

  print("loading tinygrad model...")
  tg_model, kv = load_tinygrad_model(args.gguf, args.max_context)
  tg_tok = SimpleTokenizer.from_gguf_kv(kv)
  bos_id = kv.get("tokenizer.ggml.bos_token_id") if kv.get("tokenizer.ggml.add_bos_token", True) else None
  eos_id = kv["tokenizer.ggml.eos_token_id"]
  ids = build_chat_prompt_ids(tg_tok, [{"role": "user", "content": args.prompt}], bos_id, eos_id, add_generation_prompt=True, enable_thinking=True)
  print("tinygrad prompt ids:", ids)

  print("loading transformers model...")
  tok_repo = args.tokenizer_repo or None
  hf_tok, hf_model = load_hf_model(args.hf_repo, args.hf_gguf_file, args.dtype, tokenizer_repo=tok_repo)
  device = next(hf_model.parameters()).device

  # optional tokenizer-template diff visibility
  if hf_tok is not None:
    try:
      hf_ids = hf_tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=True, add_generation_prompt=True)
      print("hf apply_chat_template ids:", hf_ids)
    except Exception as e:
      print("hf apply_chat_template unavailable:", e)
  else:
    print("hf tokenizer unavailable; using tinygrad prompt ids for comparison only")

  # run exact same ids through HF to isolate model math from tokenizer differences
  input_ids = torch.tensor([ids], dtype=torch.long, device=device)
  with torch.no_grad():
    out = hf_model(input_ids=input_ids, use_cache=True)
    hf_logits0 = out.logits[0, -1, :].float().cpu().numpy()

  tg_logits0 = tinygrad_logits(tg_model, ids)
  k = args.topk
  tg_top_ids0, tg_top_vals0 = topk_np(tg_logits0, k)
  hf_top_ids0, hf_top_vals0 = topk_np(hf_logits0, k)
  print("\n[prefill last-token logits]")
  print("tinygrad topk ids:", tg_top_ids0)
  print("hf       topk ids:", hf_top_ids0)
  print("tinygrad topk vals:", [round(v, 4) for v in tg_top_vals0])
  print("hf       topk vals:", [round(v, 4) for v in hf_top_vals0])
  print("argmax match:", int(np.argmax(tg_logits0)) == int(np.argmax(hf_logits0)))
  print("cosine:", round(cosine(tg_logits0.astype(np.float64), hf_logits0.astype(np.float64)), 6))

  # step 2 logits: each runtime gets its own next-token argmax
  tg_next = int(np.argmax(tg_logits0))
  hf_next = int(np.argmax(hf_logits0))
  tg_logits1 = tinygrad_next_logits(tg_model, ids, tg_next)
  with torch.no_grad():
    out2 = hf_model(input_ids=torch.tensor([[hf_next]], dtype=torch.long, device=device),
                    past_key_values=out.past_key_values, use_cache=True)
    hf_logits1 = out2.logits[0, -1, :].float().cpu().numpy()
  tg_top_ids1, tg_top_vals1 = topk_np(tg_logits1, k)
  hf_top_ids1, hf_top_vals1 = topk_np(hf_logits1, k)
  print("\n[decode step-2 logits]")
  print("tinygrad next id:", tg_next, "hf next id:", hf_next)
  print("tinygrad topk ids:", tg_top_ids1)
  print("hf       topk ids:", hf_top_ids1)
  print("tinygrad topk vals:", [round(v, 4) for v in tg_top_vals1])
  print("hf       topk vals:", [round(v, 4) for v in hf_top_vals1])
  print("cosine:", round(cosine(tg_logits1.astype(np.float64), hf_logits1.astype(np.float64)), 6))


if __name__ == "__main__":
  main()
