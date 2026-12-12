"""
ASR Progress Callback for ComfyUI Integration
Token-level progress tracking with it/s and ETA.
"""

import time
import comfy.model_management as model_management


class ASRIterationProgress:
    """Render Suite-style terminal progress for measured inference steps."""

    def __init__(self, unit, *, total=None):
        self.unit = unit
        self.total = total
        self.steps = 0
        self.frame = 0
        self.line_width = 0

    def __enter__(self):
        self.start_time = time.perf_counter()
        self.last_update = self.start_time - 0.5
        return self

    def update(self, *, fraction=None, detail=""):
        self.steps += 1
        now = time.perf_counter()
        if now - self.last_update < 0.5 and self.steps != self.total and fraction != 1.0:
            return

        elapsed = now - self.start_time
        rate = self.steps / elapsed if elapsed else 0.0
        count = str(self.steps)
        if self.total is not None:
            count += f"/{self.total}"
            fraction = self.steps / self.total
            if rate:
                detail = f"ETA {(self.total - self.steps) / rate:.0f}s"

        width = 12
        if fraction is None:
            # The native decoder does not know its final iteration count in advance.
            travel = width - 3
            offset = self.frame % (2 * travel)
            start = min(offset, 2 * travel - offset)
            bar = "░" * start + "███" + "░" * (travel - start)
        else:
            filled = int(min(fraction, 1.0) * width)
            bar = "█" * filled + "░" * (width - filled)

        line = f"   Progress: [{bar}] {count} {self.unit} | {rate:.1f} it/s | {elapsed:.0f}s"
        if detail:
            line += f" | {detail}"
        self.line_width = max(self.line_width, len(line))
        print("\r" + line.ljust(self.line_width), end="", flush=True)
        self.last_update = now
        self.frame += 1

    def __exit__(self, exc_type, _exc_value, _traceback):
        if not self.steps:
            return
        if exc_type is not None:
            print(flush=True)
            return

        elapsed = time.perf_counter() - self.start_time
        average = self.steps / elapsed if elapsed else 0.0
        line = f"   Complete: {self.steps} {self.unit} in {elapsed:.1f}s (avg {average:.1f} it/s)"
        print("\r" + line.ljust(self.line_width), flush=True)


class ASRProgressStreamer:
    def __init__(self, max_new_tokens: int, progress_bar=None, label: str = "ASR"):
        self.max_new_tokens = max_new_tokens
        self.progress_bar = progress_bar
        self.label = label
        self.generated_tokens = 0
        self.start_time = time.time()
        self.last_update = 0.0

    def put(self, value):
        if model_management.interrupt_processing:
            raise InterruptedError("Qwen3-ASR generation interrupted by user")

        # value is a batch of token ids; count tokens
        try:
            new_tokens = len(value)
        except Exception:
            new_tokens = 1

        self.generated_tokens += new_tokens

        if self.progress_bar is not None:
            try:
                self.progress_bar.update(new_tokens)
            except Exception:
                pass

        now = time.time()
        if now - self.last_update >= 0.5:
            elapsed = now - self.start_time
            its = self.generated_tokens / elapsed if elapsed > 0 else 0.0
            bar_width = 12
            total = self.max_new_tokens if self.max_new_tokens > 0 else 1
            filled = int(min(1.0, self.generated_tokens / total) * bar_width)
            bar = f"[{'█' * filled}{'░' * (bar_width - filled)}]"
            print(f"\r   {self.label} Progress: {bar} {self.generated_tokens}/{total} | {its:.1f} it/s", end="", flush=True)
            self.last_update = now

    def end(self):
        elapsed = time.time() - self.start_time
        avg = self.generated_tokens / elapsed if elapsed > 0 else 0.0
        print(f"\r   {self.label} Complete: {self.generated_tokens} tokens in {elapsed:.1f}s (avg {avg:.1f} it/s)" + " " * 20)
