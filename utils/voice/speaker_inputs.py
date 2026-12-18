"""Legacy ComfyUI optional inputs for speaker sockets added by the frontend."""

import re


SPEAKER_INPUT_PATTERN = re.compile(r"speaker([2-9]|[1-9][0-9]+)")


class DynamicSpeakerInputs(dict):
    """Advertise the initial socket and validate the numbered sockets added later."""

    def __init__(self, inputs, speaker_input):
        super().__init__(inputs)
        self.speaker_input = speaker_input

    def __contains__(self, key):
        return super().__contains__(key) or (
            isinstance(key, str) and SPEAKER_INPUT_PATTERN.fullmatch(key) is not None
        )

    def __missing__(self, key):
        if key in self:
            return self.speaker_input
        raise KeyError(key)

    def get(self, key, default=None):
        return self[key] if key in self else default
