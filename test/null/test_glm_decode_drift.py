import os, json, urllib.request, urllib.error, unittest
from tinygrad import Tensor


def _clear_model_caches(model) -> None:
  for blk in model.blk:
    for nm in ("cache_k", "cache_v", "cache_kv"):
      if hasattr(blk, nm):
        delattr(blk, nm)


def _next_id_prefill(model, ids:list[int]) -> int:
  _clear_model_caches(model)
  t = Tensor([ids], dtype="int32")
  out = model(t, 0)
  return int(out.item())


def _next_id_cached(model, ids:list[int], is_first:bool) -> int:
  if is_first:
    # Build cache with full prompt once.
    _clear_model_caches(model)
    t = Tensor([ids], dtype="int32")
    out = model(t, 0)
    return int(out.item())
  # Decode one token with cache.
  t = Tensor([[ids[-1]]], dtype="int32")
  out = model(t, len(ids) - 1)
  return int(out.item())


def _llamacpp_decode_ids(base:str, model_name:str, prompt_text:str, n:int) -> list[int]:
  payload = {
    "model": model_name,
    "prompt": prompt_text,
    "max_tokens": n,
    "temperature": 0,
    "top_p": 1.0,
    "logprobs": 1,
  }
  req = urllib.request.Request(
    base.rstrip("/") + "/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
  )
  with urllib.request.urlopen(req, timeout=120) as r:
    out = json.loads(r.read().decode("utf-8"))
  content = out.get("choices", [{}])[0].get("logprobs", {}).get("content", [])
  ids = []
  for c in content:
    if isinstance(c, dict) and "id" in c:
      ids.append(int(c["id"]))
  return ids


@unittest.skipUnless(os.getenv("RUN_GLM_DECODE_DRIFT") == "1", "set RUN_GLM_DECODE_DRIFT=1 to run")
class TestGLMDecodeDrift(unittest.TestCase):
  def test_cached_vs_prefill_stepwise(self):
    from tinygrad.apps.llm import Transformer, SimpleTokenizer, build_chat_prompt_ids, models

    gguf = os.getenv("GLM_GGUF", models["g"])
    gguf_tensor = Tensor.from_url(gguf) if gguf.startswith(("http://", "https://")) else Tensor(gguf)
    model, kv = Transformer.from_gguf(gguf_tensor, max_context=256)
    tok = SimpleTokenizer.from_gguf_kv(kv)
    bos_id = kv.get("tokenizer.ggml.bos_token_id") if kv.get("tokenizer.ggml.add_bos_token", True) else None
    eos_id = kv["tokenizer.ggml.eos_token_id"]

    prompt = os.getenv("GLM_DRIFT_PROMPT", "Hi")
    steps = int(os.getenv("GLM_DRIFT_STEPS", "8"))
    prompt_ids = build_chat_prompt_ids(tok, [{"role": "user", "content": prompt}], bos_id, eos_id,
                                       add_generation_prompt=True, enable_thinking=False)

    ids_cached = list(prompt_ids)
    ids_prefill = list(prompt_ids)
    out_cached, out_prefill = [], []

    for i in range(steps):
      nc = _next_id_cached(model, ids_cached, is_first=(i == 0))
      np = _next_id_prefill(model, ids_prefill)
      out_cached.append(nc)
      ids_cached.append(nc)
      out_prefill.append(np)
      ids_prefill.append(np)

    print("glm_decode_drift.prompt_ids", prompt_ids)
    print("glm_decode_drift.cached_ids", out_cached)
    print("glm_decode_drift.cached_text", tok.decode(out_cached))
    print("glm_decode_drift.prefill_ids", out_prefill)
    print("glm_decode_drift.prefill_text", tok.decode(out_prefill))

    first_div = next((i for i, (a, b) in enumerate(zip(out_cached, out_prefill)) if a != b), None)
    print("glm_decode_drift.first_div_cached_vs_prefill", first_div)
    self.assertIsNone(first_div, f"cache decode diverges from full prefill at step={first_div}")

    # Optional: compare to llama.cpp greedy ids for the same prompt text.
    base = os.getenv("LLAMACPP_BASE")
    model_name = os.getenv("LLAMACPP_MODEL")
    if base and model_name:
      prompt_text = tok.decode(prompt_ids)
      try:
        ll_ids = _llamacpp_decode_ids(base, model_name, prompt_text, steps)
      except urllib.error.URLError as e:
        self.fail(f"llama.cpp unavailable at {base}: {e}")
      print("glm_decode_drift.llamacpp_ids", ll_ids)
      if len(ll_ids) < len(out_cached):
        self.fail(f"llama.cpp returned too few token ids: got={len(ll_ids)} expected={len(out_cached)} ids={ll_ids}")

      first_div_ll = next((i for i, (a, b) in enumerate(zip(out_cached, ll_ids)) if a != b), None)
      print("glm_decode_drift.first_div_cached_vs_llamacpp", first_div_ll)

      # Enforce multi-token agreement, not just first token.
      # - default requires first 2 tokens to match (divergence index >= 2)
      # - set GLM_LLAMACPP_MIN_PREFIX=0 to disable this check.
      min_prefix = int(os.getenv("GLM_LLAMACPP_MIN_PREFIX", "2"))
      if min_prefix > 0:
        matched_prefix = len(out_cached) if first_div_ll is None else int(first_div_ll)
        self.assertGreaterEqual(
          matched_prefix,
          min_prefix,
          f"tinygrad diverges from llama.cpp too early: matched_prefix={matched_prefix}, "
          f"min_prefix={min_prefix}, tinygrad={out_cached}, llamacpp={ll_ids}"
        )


if __name__ == "__main__":
  unittest.main()
