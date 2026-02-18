import os, unittest
from tinygrad import Tensor


@unittest.skipUnless(os.getenv("RUN_GLM_REGRESSION") == "1", "set RUN_GLM_REGRESSION=1 to run live GLM regression")
class TestGLMRegression(unittest.TestCase):
  @staticmethod
  def _periodic_match_ratio(seq: list[int], period: int) -> float:
    if len(seq) <= period: return 0.0
    n = len(seq) - period
    matches = sum(1 for i in range(n) if seq[i] == seq[i+period])
    return matches / n if n > 0 else 0.0

  def _run_case(self, model, tok, bos_id, eos_id, stop_tokens:set[int], enable_thinking:bool) -> tuple[list[int], list[int], str, dict[int, float]]:
    from tinygrad.apps.llm import build_chat_prompt_ids
    ids = build_chat_prompt_ids(tok, [{"role": "user", "content": "Hi"}], bos_id, eos_id,
                                add_generation_prompt=True, enable_thinking=enable_thinking)
    start_pos = max(len(ids) - 1, 0)
    out: list[int] = []
    for tid in model.generate(ids, start_pos):
      if tid in stop_tokens: break
      out.append(tid)
      if len(out) >= 24: break
    txt = tok.decode(out)
    ratios = {p: self._periodic_match_ratio(out, p) for p in (1, 2, 3, 4)}
    return ids, out, txt, ratios

  @staticmethod
  def _is_degenerate(out: list[int], ratios: dict[int, float]) -> bool:
    if len(out) < 12: return True
    if len(set(out)) < 6: return True
    if max(ratios.values()) >= 0.80: return True
    return False

  def test_hi_prompt_not_two_token_loop(self):
    # Live regression for observed collapse; run both think-enabled and think-disabled scaffolds.
    from tinygrad.apps.llm import Transformer, SimpleTokenizer, build_chat_prompt_ids, models

    model_name = os.getenv("GLM_MODEL_NAME", "g")
    gguf_src = os.getenv("GLM_GGUF_PATH", models[model_name])
    gguf = Tensor(gguf_src) if os.path.exists(gguf_src) else Tensor.from_url(gguf_src)
    model, kv = Transformer.from_gguf(gguf, max_context=256)

    tok = SimpleTokenizer.from_gguf_kv(kv)
    bos_id = kv.get("tokenizer.ggml.bos_token_id") if kv.get("tokenizer.ggml.add_bos_token", True) else None
    eos_id = kv["tokenizer.ggml.eos_token_id"]
    stop_tokens = {eos_id} | ({tok.encode("<|user|>")[0]} if tok.preset == "glm4" else set())

    results = []
    for enable_thinking in (True, False):
      ids, out, txt, ratios = self._run_case(model, tok, bos_id, eos_id, stop_tokens, enable_thinking=enable_thinking)
      print(f"glm_regression.enable_thinking={enable_thinking}.prompt_ids", ids)
      print(f"glm_regression.enable_thinking={enable_thinking}.out_ids", out)
      print(f"glm_regression.enable_thinking={enable_thinking}.out_text", txt)
      print(f"glm_regression.enable_thinking={enable_thinking}.periodic_match", ratios)
      results.append((enable_thinking, out, txt, ratios))

    # At least one scaffold variant should avoid short-cycle collapse.
    if all(self._is_degenerate(out, ratios) for _, out, _, ratios in results):
      details = " | ".join([f"thinking={en} ids={out} text={txt!r} ratios={rat}" for en, out, txt, rat in results])
      self.fail(f"both scaffold variants degenerate: {details}")


if __name__ == "__main__":
  unittest.main()
