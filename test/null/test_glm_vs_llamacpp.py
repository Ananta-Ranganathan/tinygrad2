import os, json, math, urllib.request, urllib.error, unittest
from tinygrad import Tensor


def _topk_logits(logits, k:int):
  import numpy as np
  idx = np.argpartition(logits, -k)[-k:]
  idx = idx[np.argsort(logits[idx])[::-1]]
  m = float(np.max(logits))
  lse = m + math.log(float(np.exp(logits - m).sum()))
  logprobs = logits[idx] - lse
  return idx.tolist(), logprobs.tolist()


def _llamacpp_completions(base:str, payload:dict) -> dict:
  req = urllib.request.Request(
    base.rstrip("/") + "/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
  )
  with urllib.request.urlopen(req, timeout=120) as r:
    return json.loads(r.read().decode("utf-8"))


def _llamacpp_topk_by_step(resp:dict, k:int) -> list[list[int]]:
  lp = resp.get("choices", [{}])[0].get("logprobs", {})
  content = lp.get("content", [])
  out: list[list[int]] = []
  for c in content:
    entries = c.get("top_logprobs", []) if isinstance(c, dict) else []
    ids: list[int] = []
    for e in entries:
      if isinstance(e, dict) and "id" in e:
        try: ids.append(int(e["id"]))
        except Exception: pass
      if len(ids) >= k: break
    out.append(ids)
  return out


@unittest.skipUnless(os.getenv("RUN_GLM_LLAMACPP_COMPARE") == "1", "set RUN_GLM_LLAMACPP_COMPARE=1 to run llama.cpp comparison")
class TestGLMVsLlamaCpp(unittest.TestCase):
  def _load(self):
    from tinygrad.apps.llm import Transformer, SimpleTokenizer, models
    gguf = os.getenv("GLM_GGUF", models["glm-4.7-flash:30B"])
    gguf_tensor = Tensor.from_url(gguf) if gguf.startswith(("http://", "https://")) else Tensor(gguf)
    model, kv = Transformer.from_gguf(gguf_tensor, max_context=256)
    tok = SimpleTokenizer.from_gguf_kv(kv)
    bos_id = kv.get("tokenizer.ggml.bos_token_id") if kv.get("tokenizer.ggml.add_bos_token", True) else None
    eos_id = kv["tokenizer.ggml.eos_token_id"]
    return model, tok, bos_id, eos_id

  def _prompt_ids(self, tok, bos_id, eos_id):
    ids: list[int] = [bos_id] if bos_id is not None else []
    if tok.preset == "glm4": ids += tok.encode("<sop>")
    ids += tok.role("user") + tok.encode("Hi") + tok.end_turn(eos_id) + tok.role("assistant")
    return ids

  def test_prefill_topk_overlap(self):
    model, tok, bos_id, eos_id = self._load()
    ids = self._prompt_ids(tok, bos_id, eos_id)
    prompt_text = tok.decode(ids)

    t = Tensor([ids], dtype="int32")
    x = model.token_embd(t)
    for blk in model.blk: x = blk(x, 0)
    logits = model.output(model.output_norm(x))[:, -1, :].float().numpy()[0]
    k = int(os.getenv("GLM_COMPARE_TOPK", "10"))
    tg_ids, tg_lps = _topk_logits(logits, k)
    tg_toks = [tok.decode([i]) for i in tg_ids]

    base = os.getenv("LLAMACPP_BASE", "http://127.0.0.1:8080/v1")
    model_name = os.getenv("LLAMACPP_MODEL", "glm-4.7-flash")
    payload = {"model": model_name, "prompt": prompt_text, "max_tokens": 1, "temperature": 0, "top_p": 1.0, "logprobs": k}
    try:
      out = _llamacpp_completions(base, payload)
    except urllib.error.URLError as e:
      self.fail(f"llama.cpp server unavailable at {base}: {e}")

    ll_topk = _llamacpp_topk_by_step(out, k)
    if not ll_topk or not ll_topk[0]:
      self.fail(f"llama.cpp response missing top_logprobs ids. response={out}")
    ll_ids = ll_topk[0]
    ll_toks = [tok.decode([i]) for i in ll_ids]

    print("tinygrad.prompt_ids", ids)
    print("tinygrad.top_tokens", tg_toks)
    print("tinygrad.top_logprobs", [round(x, 4) for x in tg_lps])
    print("llamacpp.top_tokens", ll_toks)
    print("llamacpp.choice_text", out.get("choices", [{}])[0].get("text", ""))

    overlap = len(set(tg_ids) & set(ll_ids))
    self.assertGreaterEqual(overlap, max(2, k // 5), f"low top-k overlap: overlap={overlap}, tg={tg_ids}, ll={ll_ids}")

  def test_multistep_topk_overlap(self):
    # Stronger than first-token-only check: compare several generated steps.
    model, tok, bos_id, eos_id = self._load()
    ids = self._prompt_ids(tok, bos_id, eos_id)
    prompt_text = tok.decode(ids)

    steps = int(os.getenv("GLM_COMPARE_STEPS", "6"))
    k = int(os.getenv("GLM_COMPARE_TOPK", "10"))
    base = os.getenv("LLAMACPP_BASE", "http://127.0.0.1:8080/v1")
    model_name = os.getenv("LLAMACPP_MODEL", "glm-4.7-flash")
    payload = {"model": model_name, "prompt": prompt_text, "max_tokens": steps, "temperature": 0, "top_p": 1.0, "logprobs": k}
    try:
      out = _llamacpp_completions(base, payload)
    except urllib.error.URLError as e:
      self.fail(f"llama.cpp server unavailable at {base}: {e}")

    ll_topk = _llamacpp_topk_by_step(out, k)
    if len(ll_topk) < steps:
      self.fail(f"llama.cpp returned too few topk steps: got={len(ll_topk)} expected={steps} resp={out}")

    tg_ids = list(ids)
    top1_match = 0
    overlap_scores = []
    for s in range(steps):
      # tinygrad prefill logits at each step using the same growing context
      t = Tensor([tg_ids], dtype="int32")
      x = model.token_embd(t)
      for blk in model.blk: x = blk(x, 0)
      logits = model.output(model.output_norm(x))[:, -1, :].float().numpy()[0]
      tg_topk, _ = _topk_logits(logits, k)
      ll_step = ll_topk[s]
      if not ll_step:
        self.fail(f"empty llama.cpp topk at step={s}")

      if tg_topk[0] == ll_step[0]: top1_match += 1
      overlap = len(set(tg_topk) & set(ll_step))
      overlap_scores.append(overlap)

      # advance tinygrad with greedy top1
      tg_ids.append(int(tg_topk[0]))

    print("llamacpp_vs_tinygrad.multistep_overlap", overlap_scores)
    print("llamacpp_vs_tinygrad.multistep_top1_match", top1_match, "/", steps)

    min_avg_overlap = float(os.getenv("GLM_COMPARE_MIN_AVG_OVERLAP", "2.0"))
    min_top1_match = int(os.getenv("GLM_COMPARE_MIN_TOP1_MATCH", "2"))
    self.assertGreaterEqual(sum(overlap_scores) / len(overlap_scores), min_avg_overlap,
                            f"low mean top-k overlap: scores={overlap_scores}")
    self.assertGreaterEqual(top1_match, min_top1_match,
                            f"too few top1 matches: {top1_match}/{steps}, overlap={overlap_scores}")


if __name__ == "__main__":
  unittest.main()
