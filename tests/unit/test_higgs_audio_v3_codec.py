from types import SimpleNamespace

import pytest
import torch

from engines.higgs_audio_v3.native import HiggsAudioCodec, apply_delay_pattern, reverse_delay_pattern


class RecordingCodec(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(codebook_size=1024)
        self.received_codes = None

    def decode(self, codes):
        self.received_codes = codes
        return SimpleNamespace(audio_values=torch.zeros(1, 1, codes.shape[-1]))


@pytest.mark.unit
@pytest.mark.parametrize("tail", [[], [[1025, 101], [1024, -1]]])
def test_decode_keeps_all_complete_frames_before_stream_tokens(tail):
    complete = [[12, 42], [11, 1023], [2, 0]]
    codes = torch.tensor(complete + tail)
    codec_model = RecordingCodec()
    codec = HiggsAudioCodec(codec_model, torch.device("cpu"))

    waveform = codec.decode(reverse_delay_pattern(apply_delay_pattern(codes)))

    torch.testing.assert_close(codec_model.received_codes, torch.tensor(complete).T.unsqueeze(0))
    assert waveform.shape == (len(complete),)


@pytest.mark.unit
def test_decode_rejects_missing_complete_frames_before_invoking_model():
    codec_model = RecordingCodec()
    codec = HiggsAudioCodec(codec_model, torch.device("cpu"))

    with pytest.raises(RuntimeError, match="no complete audio codec frames"):
        codec.decode(torch.tensor([[1025, 101], [1024, -1]]))

    assert codec_model.received_codes is None
