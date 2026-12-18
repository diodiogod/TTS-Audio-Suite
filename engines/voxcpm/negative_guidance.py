"""Experimental TTS Audio Suite guidance, not part of OpenBMB's VoxCPM API."""

from copy import deepcopy

import torch


class _Prefilled(Exception):
    """Stop the negative pass before it draws any diffusion noise."""


@torch.inference_mode()
def generate_guided(runtime, kwargs, negative_text, strength):
    """Blend the negative condition into VoxCPM2's zero CFG row, not the audio."""
    model = runtime.tts_model
    base, residual = model.base_lm, model.residual_lm
    decoder = model.feat_decoder
    initial_mu = None

    def capture(module, args, inputs):
        nonlocal initial_mu
        initial_mu = inputs["mu"].clone()
        raise _Prefilled

    # Reference encoding can consume random numbers. Preserve the positive
    # pass's seeded noise, just as in the standalone blind comparisons.
    device = next(model.parameters()).device
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), decoder.register_forward_pre_hook(capture, with_kwargs=True):
        try:
            runtime.generate(**{**kwargs, "text": negative_text})
        except _Prefilled:
            pass
    if initial_mu is None:
        raise RuntimeError("VoxCPM2 negative guidance could not capture the decoder input.")

    # Only the prompt histories differ. Both branches follow the same generated
    # patches; keep the package's sampler, stop decision and CFG-Zero* scaling.
    caches = deepcopy((base.kv_cache, residual.kv_cache))
    lengths = [cache.current_length for cache in caches]
    mu = initial_mu
    pending = None
    guided = False

    def reset(module, args):
        # Official bad-case retries prefill the positive LM again.
        nonlocal mu, pending
        mu, pending = initial_mu, None
        for cache, length in zip(caches, lengths):
            if cache.current_length > length:
                cache.kv_cache[..., length:cache.current_length, :].zero_()
                cache.current_length = length

    def remember(module, args, embedding):
        nonlocal pending
        pending = embedding[:, 0, :]

    def step(lm, x):
        position = torch.tensor([lm.kv_cache.step()], device=x.device)
        return lm.forward_step(x, position).clone()

    def advance(module, args):
        nonlocal mu, pending
        if pending is None:
            return
        original = base.kv_cache, residual.kv_cache
        base.kv_cache, residual.kv_cache = caches
        try:
            hidden = model.fsq_layer(step(base, pending))
            fused = model.fusion_concat_proj(torch.cat((hidden, pending), dim=-1))
            detail = step(residual, fused)
            mu = torch.cat((model.lm_to_dit_proj(hidden), model.res_to_dit_proj(detail)), dim=-1)
            pending = None
        finally:
            base.kv_cache, residual.kv_cache = original

    def blend(module, args):
        nonlocal guided
        condition = args[1]
        if condition.shape[0] != 2 or condition[1:].shape != mu.shape:
            raise RuntimeError("Unsupported VoxCPM2 negative guidance batch layout.")
        condition[1:].lerp_(mu, strength)
        guided = True

    with (
        base.register_forward_pre_hook(reset),
        model.enc_to_lm_proj.register_forward_hook(remember),
        decoder.register_forward_pre_hook(advance),
        decoder.estimator.register_forward_pre_hook(blend),
    ):
        result = runtime.generate(**kwargs)
    if not guided:
        raise ValueError("VoxCPM2 negative guidance requires at least two inference steps.")
    return result
