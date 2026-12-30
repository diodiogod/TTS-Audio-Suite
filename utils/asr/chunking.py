"""Choose sample-accurate boundaries for Suite-managed ASR."""
import numpy as np


def _pause_cut(audio, sample_rate):
    # GigaAM's 20 ms energy frames. Look near the limit to retain model context.
    frame = max(1, sample_rate // 50)
    size = len(audio)
    search = min(5 * sample_rate, size // 2) // frame
    if search < 8:
        return None
    frames = audio[:size // frame * frame].reshape(-1, frame)
    power = np.mean(frames ** 2, axis=1)
    # Require contrast with speech. A constant quiet signal is not a pause.
    threshold = min(0.01 ** 2, float(power.max()) * 0.01)
    quiet = power[-search:] < threshold
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False)).reshape(-1, 2)
    # Prefer sustained pauses, then allow a shorter 160 ms gap.
    for minimum in (25, 8):
        for first, last in reversed(edges):
            if last - first >= minimum:
                return int((len(power) - search + (first + last) // 2) * frame)
    return None


def chunk_ranges(audio, sample_rate, chunk_size, overlap):
    """Return half-open sample ranges. Only forced cuts need overlapping audio."""
    if chunk_size <= 0:
        return [(0, len(audio))]
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("ASR overlap must be zero or greater and smaller than chunk_size")

    limit = int(chunk_size * sample_rate)
    shared = int(overlap * sample_rate)
    if limit <= shared:
        raise ValueError("ASR chunk size must exceed overlap by at least one sample")
    ranges = []
    start = 0
    while start + limit < len(audio):
        cut = _pause_cut(audio[start:start + limit], sample_rate)
        end = start + (cut or limit)
        # A large fallback overlap can put a previous boundary inside this window.
        if ranges and end <= ranges[-1][1]:
            cut = None
            end = start + limit
        ranges.append((start, end))
        start = end if cut else end - shared
    ranges.append((start, len(audio)))
    return ranges


def iter_chunks(audio, sample_rate, ranges):
    """Yield audio, absolute offset and actual overlap in seconds."""
    import comfy.model_management as management
    from comfy.utils import ProgressBar
    from utils.asr.progress_callback import ASRIterationProgress

    progress = ProgressBar(len(ranges))
    previous_end = 0
    with ASRIterationProgress("chunks", total=len(ranges)) as console:
        for start, end in ranges:
            management.throw_exception_if_processing_interrupted()
            yield audio[start:end], start / sample_rate, (previous_end - start) / sample_rate
            previous_end = end
            progress.update(1)
            console.update()
