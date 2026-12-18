"""Shared GigaAM engine settings without inference dependencies."""

MULTILINGUAL_MODEL_NAME = "gigaam-multilingual-v2"
V4_CTC_MODEL_NAME = "gigaam-v4-ctc"

GIGAAM_PRECISIONS = ("int8", "int4", "fp16", "fp32")
DEFAULT_PRECISION = GIGAAM_PRECISIONS[0]
