# 05 - Required Parity Checklist

Paste this checklist to the LLM before review.

If the LLM cannot answer these questions, the implementation is not ready.

## Copy-Paste Checklist

```text
Review the new engine implementation against this TTS Audio Suite parity checklist.

Architecture:
- Did you use a processor instead of putting engine logic in unified nodes?
- Are unified nodes only doing thin routing/delegation?
- Is engine-specific orchestration in processors/adapters?

Model loading and lifecycle:
- Did you use unified_model_interface.load_model() in all model-loading paths?
- Does Clear VRAM / unload / reload work?
- Did you avoid __del__ destructors that auto-unload models after generation?
- Are model variants unloaded or reused correctly instead of accumulating VRAM?

Downloads and dependencies:
- Did you verify the real Hugging Face / ModelScope / official file layout?
- Do models download into organized ComfyUI/models/TTS/ folders?
- Did you prevent silent downloads into random cache folders?
- Did you document dependency conflicts or install.py changes?
- Did you test `--no-deps` on Main/T5 and simple patching before falling back to the shared T4 runtime?
- Did you avoid creating another environment or downloading/reinstalling Torch or Transformers without explicit maintainer approval?
- If runtime isolation is recommended, does the engine expose the standard runtime selector, default to the recommended mode, route every choice honestly, and document why?

Audio format:
- Did you verify the model native sample rate?
- Does output use valid ComfyUI audio dict/tensor shape?
- Did you resample only when needed?
- Did you avoid pitch/speed bugs from wrong sample-rate metadata?

Generated audio cache:
- Did you add generated audio cache where applicable?
- Does the cache key include text, voice/reference audio identity, model variant, seed, and all behavior-affecting params?
- Did you test generating the same input twice and confirm cache behavior?

Text features:
- Did you wire character tags if this node supports text generation?
- Does a missing character use narrator fallback while an existing but invalid voice (for example, missing required transcript) raises a clear error?
- Did you wire pause tags?
- Did you wire parameter switching for real native parameters?
- Did you avoid adding fake unsupported parameters?
- Did you remove misleading controls like language selection if unsupported?
- If the engine supports language control, did you normalize the user-facing language UI/logs honestly and map them back to official backend codes without breaking segment/alias language switching?
- Did you reuse the suite chunking/chunk-combination controls instead of inventing duplicate engine-local chunk UI or chunk-silence parameters?

SRT features:
- If this is a TTS engine, did you implement the SRT path?
- Did you add interrupt checks in long SRT loops?
- Does SRT use the shared timing/assembly/reporting systems correctly, using the real existing APIs instead of guessed helper names?
- Did you avoid unnecessary timing-mode restrictions?
- Does character switching work in SRT if text character tags are supported?

UX:
- Did you add progress feedback for long generation?
- Did you preserve useful console observability parity instead of making the engine run silently (for example input-text echo and live it/s/progress)?
- Are error messages clear when required inputs are missing?
- Are tooltips honest about limitations, license, VRAM, and expected text length?

Docs and metadata:
- Did you update YAML-backed engine metadata?
- For catalog-driven integrations, use existing machine-readable capabilities before adding per-model rules. Test with a previously unseen catalog entry and no Suite override; keep missing data distinct from an unsupported feature.
- Did you regenerate docs/tables if metadata changed?
- Did you document model paths and download sources?
- Did you add examples or notes for special native features?
- If the engine needs a secondary environment, does the engine table clearly show that?

Manual tests:
- Did TTS Text work?
- Did SRT TTS work for every TTS engine?
- Did Voice Changer work if scoped?
- Did ASR work if scoped?
- Did character tags work?
- Did pause tags work?
- Did parameter switching work?
- Did Clear VRAM then regenerate work, and did unload actually tear down runtime/cache state instead of only moving weights to CPU?
- Did interrupt/cancel work in long generation?

Live ComfyUI integration evidence:
- Was validation run in the canonical Windows ComfyUI environment?
- Was ComfyUI restarted after the final Python changes, and can you show that the tested process started after those edits?
- After restart, was the browser refreshed and the FL-MCP browser bridge confirmed connected before canvas checks?
- If FL-MCP was available, did you follow tests/FL_MCP_VALIDATION.md and identify which MCP checks were run?
- If FL-MCP was unavailable, did you perform and document the equivalent manual checks instead of claiming MCP validation?
- Are the engine node and relevant unified nodes present without import or registration errors?
- Does the saved workflow JSON contain the expected node types, links, and widget values?
- Does the workflow load without missing/broken node state?
- Was the workflow queued, and does execution history show successful completion or the full actionable error?
- Does each successful run produce the expected audio output artifact?
- Was a canvas screenshot captured for UI inspection without treating the screenshot as execution proof?
- Did you record tested, failed, and skipped cases, including the reason for every skip?
- Did a human assess subjective audio quality separately?
```

## Important Failures This Prevents

This checklist exists because working audio is not enough.

Common failures:

- Engine works once, then fails after ComfyUI unloads models.
- SRT generation cannot be cancelled.
- Cache is missing, so repeated generations waste time and VRAM.
- UI exposes fake language/speed/emotion controls.
- Reference audio uses the wrong sample rate and changes pitch.
- Character tags work in TTS Text but not SRT.
- Pause tags break because segments are handled incorrectly.
- Model files download to a hidden cache instead of `ComfyUI/models/TTS/`.
- Unified node gets filled with engine-specific code.

If any item fails, fix it before PR review.

---

Navigation: [Guide Hub](README.md) | Previous: [04 - Implementation Order For LLM](04_IMPLEMENTATION_ORDER_FOR_LLM.md) | Next: [06 - User Prompts To Copy Paste](06_USER_PROMPTS_TO_COPY_PASTE.md)
