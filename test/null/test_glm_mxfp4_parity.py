import os, unittest, ctypes
import numpy as np
from tinygrad import Tensor, fetch
from tinygrad.nn.state import ggml_data_to_tensor

import ggml


def _cos(a:np.ndarray, b:np.ndarray) -> float:
  af, bf = a.reshape(-1).astype(np.float32), b.reshape(-1).astype(np.float32)
  d = float(np.linalg.norm(af) * np.linalg.norm(bf))
  return 1.0 if d == 0.0 else float(np.dot(af, bf) / d)


def _ggml_tensor_to_ref_f32(tensor: ggml.ggml_tensor_p) -> np.ndarray:
  ggml_type = tensor.contents.type
  n_dims = ggml.ggml_n_dims(tensor)
  n_el = ggml.ggml_nelements(tensor)
  shape = tuple(reversed(tensor.contents.ne[:n_dims]))

  # Dequantize with ggml's native conversion path.
  ctx = ggml.ggml_init(ggml.ggml_init_params(mem_size=n_el * 5 + 500, mem_buffer=None))
  ntensor = ggml.ggml_new_tensor(ctx, ggml.GGML_TYPE_F32, n_dims, tensor.contents.ne)
  type_traits = ggml.ggml_internal_get_type_traits(ggml_type)
  type_traits.to_float(ggml.ggml_get_data(tensor), ggml.ggml_get_data_f32(ntensor), n_el)

  arr = (ctypes.c_float * n_el).from_address(ggml.ggml_get_data(ntensor))
  out = np.ctypeslib.as_array(arr).copy().reshape(shape)
  ggml.ggml_free(ctx)
  return out


@unittest.skipUnless(os.getenv("RUN_GLM_MXFP4_PARITY") == "1", "set RUN_GLM_MXFP4_PARITY=1 to run")
@unittest.skipUnless(getattr(ggml, "GGML_TYPE_COUNT", 0) > 39, "ggml build lacks MXFP4 support (type 39)")
class TestGLMMXFP4Parity(unittest.TestCase):
  def test_attn_mxfp4_dequant_matches_reference(self):
    default_gguf = "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/main/GLM-4.7-Flash-MXFP4_MOE.gguf"
    gguf = os.getenv("GLM_GGUF", default_gguf)
    fp = str(fetch(gguf)) if gguf.startswith(("http://", "https://")) else gguf

    # Open GGUF with ggml reference loader.
    init_ctx = ctypes.cast(ggml.ggml_init(ggml.ggml_init_params(mem_size=0, mem_buffer=None, no_alloc=False)), ctypes.POINTER(ctypes.c_void_p))
    gguf_params = ggml.gguf_init_params(ctx=init_ctx, no_alloc=False)
    gguf_ctx = ggml.gguf_init_from_file(str(fp).encode("utf8"), gguf_params)
    param_ctx = gguf_params.ctx.contents.value

    # The suspect tensors in MLA absorb/project path.
    names = [
      "blk.0.attn_k_b.weight",
      "blk.0.attn_v_b.weight",
      "blk.1.attn_k_b.weight",
      "blk.1.attn_v_b.weight",
    ]
    for name in names:
      t = ggml.ggml_get_tensor(param_ctx, name.encode("utf-8"))
      self.assertTrue(bool(t), f"missing tensor {name} in GGUF")
      ggml_type = int(t.contents.type)
      self.assertEqual(ggml_type, 39, f"{name} expected MXFP4(39), got {ggml_type}")

      n_dims = ggml.ggml_n_dims(t)
      shape = tuple(reversed(t.contents.ne[:n_dims]))
      n = int(np.prod(shape, dtype=np.int64))
      type_traits = ggml.ggml_internal_get_type_traits(ggml_type)
      nbytes = int((n // type_traits.blck_size) * type_traits.type_size)
      raw_ptr = ggml.ggml_get_data(t)
      raw = np.frombuffer((ctypes.c_uint8 * nbytes).from_address(raw_ptr), dtype=np.uint8).copy()

      tg = ggml_data_to_tensor(Tensor(raw), n, ggml_type).numpy().reshape(shape).astype(np.float32)
      ref = _ggml_tensor_to_ref_f32(t).astype(np.float32)

      diff = np.abs(tg - ref)
      mx, mean, cos = float(diff.max()), float(diff.mean()), _cos(tg, ref)
      print(f"glm_mxfp4_parity.{name}.max_abs", mx)
      print(f"glm_mxfp4_parity.{name}.mean_abs", mean)
      print(f"glm_mxfp4_parity.{name}.cos", cos)

      # Expect dequant parity to be extremely tight.
      np.testing.assert_allclose(tg, ref, rtol=1e-6, atol=1e-6, err_msg=f"dequant mismatch for {name}")

    ggml.gguf_free(gguf_ctx)
    ggml.ggml_free(init_ctx)


if __name__ == "__main__":
  unittest.main()
