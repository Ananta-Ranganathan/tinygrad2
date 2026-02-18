#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, shutil, subprocess, time, urllib.request, urllib.error


def llama_completions(base:str, payload:dict, retries:int=12, sleep_s:float=5.0) -> dict:
  req = urllib.request.Request(
    base.rstrip("/") + "/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
  )
  last_err: Exception|None = None
  for _ in range(retries):
    try:
      with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
      last_err = e
      if e.code == 503:
        time.sleep(sleep_s)
        continue
      raise
    except Exception as e:
      last_err = e
      time.sleep(sleep_s)
  raise RuntimeError(f"failed to get llama.cpp response after {retries} retries: {last_err}")

def llama_completions_once(base:str, payload:dict) -> dict:
  req = urllib.request.Request(
    base.rstrip("/") + "/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
  )
  with urllib.request.urlopen(req, timeout=120) as r:
    return json.loads(r.read().decode("utf-8"))

def llama_tokenize(base:str, text:str) -> list[int] | None:
  candidates = [
    (base.rstrip("/") + "/tokenize", {"content": text}),
    (base.rstrip("/") + "/tokenize", {"prompt": text}),
    (base.rstrip("/") + "/v1/tokenize", {"content": text}),
    (base.rstrip("/") + "/v1/tokenize", {"prompt": text}),
  ]
  for url, payload in candidates:
    req = urllib.request.Request(
      url,
      data=json.dumps(payload).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    try:
      with urllib.request.urlopen(req, timeout=30) as r:
        out = json.loads(r.read().decode("utf-8"))
    except Exception:
      continue
    for k in ("tokens", "token_ids", "ids"):
      if isinstance(out, dict) and isinstance(out.get(k), list):
        try: return [int(x) for x in out[k]]
        except Exception: pass
  return None

def latest_dump_id(manifest_path:str) -> int | None:
  if not os.path.exists(manifest_path): return None
  did: int | None = None
  with open(manifest_path, encoding="utf-8") as f:
    for ln in f:
      p = ln.rstrip("\n").split("\t")
      if len(p) < 1 or not p[0].isdigit(): continue
      v = int(p[0])
      did = v if did is None else max(did, v)
  return did


def main():
  p = argparse.ArgumentParser(description="One-shot llama.cpp vs tinygrad intermediate tensor compare")
  p.add_argument("--gguf", default="https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/main/GLM-4.7-Flash-MXFP4_MOE.gguf")
  p.add_argument("--prompt", default="Hi")
  p.add_argument("--max-context", type=int, default=256)
  p.add_argument("--llamacpp-base", default="http://127.0.0.1:8080/v1")
  p.add_argument("--llamacpp-model", default="glm-4.7-flash")
  p.add_argument("--llama-dir", default="/tmp/llama_tensors")
  p.add_argument("--tiny-dir", default="/tmp/tinygrad_tensors")
  p.add_argument("--no-clean", action="store_true")
  p.add_argument("--name-regex", default="")
  p.add_argument("--atol", type=float, default=2e-2)
  p.add_argument("--rtol", type=float, default=2e-2)
  p.add_argument("--prompt-ids", default="", help="Comma-separated token IDs. If set, llama.cpp dump request uses these IDs directly.")
  args = p.parse_args()

  if not args.no_clean:
    shutil.rmtree(args.llama_dir, ignore_errors=True)
    shutil.rmtree(args.tiny_dir, ignore_errors=True)
  os.makedirs(args.llama_dir, exist_ok=True)
  os.makedirs(args.tiny_dir, exist_ok=True)

  # Trigger llama.cpp tensor dump first, before tinygrad model load, to reduce RAM pressure.
  prompt_text = f"[gMASK]<sop><|user|>\n{args.prompt}<|assistant|>\n<think>\n"
  forced_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()] if args.prompt_ids else None
  print("requesting llama.cpp...")
  payload = {
    "model": args.llamacpp_model,
    "prompt": forced_ids if forced_ids is not None else prompt_text,
    "max_tokens": 1,
    "temperature": 0,
    "top_p": 1.0,
    "logprobs": 10,
    "cache_prompt": False,
  }
  out = llama_completions(args.llamacpp_base, payload)
  print("llamacpp.choice_text", out.get("choices", [{}])[0].get("text", ""))
  ll_manifest = os.path.join(args.llama_dir, "manifest.tsv")
  if not os.path.exists(ll_manifest):
    raise SystemExit(
      "llama.cpp dump manifest missing at "
      f"{ll_manifest}\n"
      "The server handled the request but did not dump tensors.\n"
      "Likely causes:\n"
      "1) Server was not started with LLAMA_DUMP_TENSORS_DIR set.\n"
      "2) You're hitting a different server binary (e.g. pip llama-server) instead of patched llama.cpp.\n"
      "Fix: restart patched llama.cpp server with LLAMA_DUMP_TENSORS_DIR set, then rerun this command."
    )
  first_dump_id = latest_dump_id(ll_manifest)
  print("llama_dump_id.primary", first_dump_id)

  # Build tinygrad prompt ids and run tinygrad dump.
  os.environ["TINYGRAD_DUMP_TENSORS_DIR"] = args.tiny_dir
  from tinygrad import Tensor
  from tinygrad.apps.llm import Transformer, SimpleTokenizer
  gguf_t = Tensor.from_url(args.gguf) if args.gguf.startswith(("http://", "https://")) else Tensor(args.gguf)
  print("loading tinygrad model...")
  model, kv = Transformer.from_gguf(gguf_t, max_context=args.max_context)
  tok = SimpleTokenizer.from_gguf_kv(kv)
  bos_id = kv.get("tokenizer.ggml.bos_token_id") if kv.get("tokenizer.ggml.add_bos_token", True) else None
  eos_id = kv["tokenizer.ggml.eos_token_id"]
  ids: list[int] = [bos_id] if bos_id is not None else []
  if tok.preset == "glm4": ids += tok.encode("<sop>")
  ids += tok.role("user") + tok.encode(args.prompt) + tok.end_turn(eos_id) + tok.role("assistant")
  if tok.preset == "glm4": ids += tok.encode("<think>\n")
  print("prompt_ids", ids)
  if forced_ids is not None and forced_ids != ids:
    print("WARNING: provided --prompt-ids differ from tinygrad-built ids")
    print("forced_ids", forced_ids)
  # Probe llama.cpp token-id prompt mode to bypass tokenizer/template ambiguity.
  ids_payload = {
    "model": args.llamacpp_model,
    "prompt": ids,
    "max_tokens": 1,
    "temperature": 0,
    "top_p": 1.0,
    "logprobs": 10,
    "cache_prompt": False,
  }
  try:
    out_ids = llama_completions_once(args.llamacpp_base, ids_payload)
    print("llamacpp.ids_prompt_supported", True)
    print("llamacpp.choice_text_from_ids", out_ids.get("choices", [{}])[0].get("text", ""))
    print("llamacpp.choice_text_from_text", out.get("choices", [{}])[0].get("text", ""))
  except Exception as e:
    print("llamacpp.ids_prompt_supported", False, f"({type(e).__name__}: {e})")
  ll_ids = llama_tokenize(args.llamacpp_base, prompt_text)
  if ll_ids is None:
    print("llama_prompt_ids: <unavailable> (/tokenize not supported)")
  else:
    print("llama_prompt_ids", ll_ids)
    if ll_ids != ids:
      print("WARNING: prompt token mismatch between llama.cpp and tinygrad")
      print("tiny_only_prefix", ids[:16])
      print("llama_only_prefix", ll_ids[:16])

  # Run tinygrad forward once to dump intermediates.
  print("running tinygrad forward...")
  _ = model(Tensor([ids], dtype="int32"), 0).numpy()

  cmd = [
    ".venv/bin/python", "test/null/compare_glm_intermediates.py",
    "--llama-dir", args.llama_dir,
    "--tinygrad-dir", args.tiny_dir,
    "--atol", str(args.atol),
    "--rtol", str(args.rtol),
  ]
  if first_dump_id is not None:
    cmd += ["--llama-dump-id", str(first_dump_id)]
  if args.name_regex:
    cmd += ["--name-regex", args.name_regex]

  print("comparing dumps...")
  r = subprocess.run(cmd)
  raise SystemExit(r.returncode)


if __name__ == "__main__":
  main()
