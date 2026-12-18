---
type: Compatibility Report
description: Records ONNX Runtime external-weight path verification for both GigaAM ASR families and how to stage a compatible local package.
created: "2026-11-28"
---

# GigaAM ASR external weights

ONNX Runtime 1.32.0 on Ubuntu x86-64 rejected Multilingual-v2 FP16 and FP32 when the encoder was a regular file and its `.weights.bin` symlink resolved outside the model directory. macOS arm64 reproduced the rejection with the same library version. A macOS scratch run also reported an open-time path error for a sidecar hardlink whose inode had an alias in another cache directory. Giving the sidecar a separate inode via an APFS clone restored inference and produced the same transcript.

The Hub client created pinned snapshots from published metadata and existing verified release payloads. Reuse of those payloads avoided another weight download. With an empty Suite model root and offline mode enabled, ONNX Runtime 1.32.0 on macOS arm64 ran real speech through Multilingual-v2 FP16, Multilingual-v2 FP32 and v4 CTC FP16 in both cache layouts.

| Hub client | Layout | Result |
| --- | --- | --- |
| 1.25.0 | Snapshot links into the repository blob directory | All three model runs transcribed the clip |
| 1.32.0 | Snapshot links through the repository into the shared Xet blob store | All three model runs transcribed the clip |

v4 CTC graph files are self-contained. The shared Suite resolver can read either verified cache directly. If ONNX Runtime rejects an external weights path, the original error is retained as the cause and the Suite shows how to stage the Multilingual-v2 files together. Runtime path validation stays enabled. [Hub cache layout](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache) · [Multilingual-v2 pinned package](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/tree/2ba2f3882940b11703320abcbf3163b0247a57ef) · [v4 CTC pinned package](https://huggingface.co/ai-babai/gigaam-v4-onnx/tree/b383b237364db47ff2e0682cde51be5396c97b7b/ctc-e2e)
