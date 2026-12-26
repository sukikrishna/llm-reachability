"""Let safe-rlhf (written for transformers 4.x) import under transformers 5.

Only names that moved are restored; no behaviour of transformers or of safe-rlhf is changed:
  transformers.tokenization_utils.{BatchEncoding, PaddingStrategy, TruncationStrategy} (now in tokenization_utils_base)
  transformers.models.qwen2.modeling_qwen2.{_CONFIG_FOR_DOC, QWEN2_INPUTS_DOCSTRING} (doc strings, removed in v5)
"""
import importlib

import transformers.tokenization_utils_base as _tub

_tu = importlib.import_module("transformers.tokenization_utils")
for _n in ("BatchEncoding", "PaddingStrategy", "TruncationStrategy"):
    if not hasattr(_tu, _n):
        setattr(_tu, _n, getattr(_tub, _n))

import transformers.models.qwen2.modeling_qwen2 as _q2

if not hasattr(_q2, "_CONFIG_FOR_DOC"):
    _q2._CONFIG_FOR_DOC = "Qwen2Config"
if not hasattr(_q2, "QWEN2_INPUTS_DOCSTRING"):
    _q2.QWEN2_INPUTS_DOCSTRING = ""
