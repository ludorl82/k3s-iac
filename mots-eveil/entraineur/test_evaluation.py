"""The evaluation must judge a model the way the device does (numpy only).

ESPHome sums the last N RAW outputs. pymicro-wakeword already averages over the
manifest's window, so reading it as is smooths twice and hides short spikes:
false detections were under-counted until 2026-12-23.

A short clip was also measured with nothing after it, although the model
answers just after the end of the word: fixed on 2026-12-24.
"""

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent

def fake_pymicro(outputs):
    """pymicro_wakeword reduced to what matters here: the probability it
    returns is ALREADY averaged over sliding_window_size outputs."""
    class Model:
        output_scale, output_zero_point = 1 / 256, 0

        def __init__(self, window):
            self.sliding_window_size = window
            self._probabilities = deque(maxlen=window)
            self._features = []

        @classmethod
        def from_config(cls, path):
            return cls(json.loads(Path(path).read_text())["micro"]["sliding_window_size"])

        def reset(self):
            self._probabilities.clear()

        def process_streaming_prob(self, output):
            self._probabilities.append(output / 256)
            if len(self._probabilities) < self.sliding_window_size:
                return 0.0
            return sum(self._probabilities) / len(self._probabilities)

    class Features:
        def process_streaming(self, pcm):
            return iter(outputs)

    m = types.ModuleType("pymicro_wakeword")
    m.MicroWakeWord, m.MicroWakeWordFeatures = Model, Features
    return m


def load_trainer():
    spec = importlib.util.spec_from_file_location("trainer_under_test", HERE / "entrainer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class RawOutputs(unittest.TestCase):
    # Five loud outputs: exactly one full window of 5 above any level.
    SPIKE = [0] * 20 + [255] * 5 + [0] * 20

    def listen(self, window):
        t = load_trainer()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, {"pymicro_wakeword": fake_pymicro(self.SPIKE)}):
            j = Path(d) / "m.json"
            j.write_text(json.dumps({"micro": {"sliding_window_size": window}}))
            return t, t.Listener(j).output_bytes(np.zeros(16000))

    def test_outputs_are_not_smoothed_whatever_the_manifest_window(self):
        for window in (1, 5, 10):
            with self.subTest(window=window):
                self.assertEqual(self.listen(window)[1].tolist(), self.SPIKE)

    def test_a_short_spike_triggers_like_on_the_device(self):
        t, outputs = self.listen(5)
        counts = t.count_per_level(t.window_sums(outputs, 5), 5)
        self.assertEqual(int(counts[-1]), 1)  # even at the strictest level, 254


def late_pymicro(clip_frames):
    """A model that answers like the real ones: five loud outputs starting
    90 ms AFTER the end of the clip. It only gives them if the audio is long enough."""
    fake = fake_pymicro([])

    class Features:
        def process_streaming(self, pcm):
            n = len(pcm) // 2 // 480  # one output per 30 ms
            return iter([255 if clip_frames + 3 <= k < clip_frames + 8 else 0 for k in range(n)])

    fake.MicroWakeWordFeatures = Features
    return fake


class SilenceAfterTheClip(unittest.TestCase):
    def test_a_word_heard_just_after_the_end_of_the_clip_counts(self):
        t = load_trainer()
        clip = np.zeros(20 * 480)  # 0.6 s
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, {"pymicro_wakeword": late_pymicro(20)}), \
                mock.patch.object(t, "read_audio", lambda p: clip):
            j = Path(d) / "m.json"
            j.write_text(json.dumps({"micro": {"sliding_window_size": 5}}))
            m = t.measure(j, {"positifs": {"speaker": ["a.wav"]}, "proches": ["b.wav"], "long": {}}, (5,))
        self.assertEqual(m["positifs"]["speaker"]["5"], [255 * 5])
        self.assertEqual(m["proches"]["5"], [255 * 5])  # a near phrase is judged the same way


if __name__ == "__main__":
    unittest.main()
