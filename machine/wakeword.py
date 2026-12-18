"""Wake word: sit quietly until you say "hey jarvis", then listen like normal.

Uses openWakeWord (free, offline, runs on the CPU). It ships a few ready-made phrases; the AI cannot
train new ones for you, so each phrase below maps to a personality instead of a custom name.
"""
from __future__ import annotations

from pathlib import Path

WAKE_FRAME = 1280        # 80 ms at 16 kHz: the frame size openWakeWord wants
SAMPLE_RATE = 16000

# the ready-made phrases and the personality each one calls up
WAKE_PERSONAS = {
    "hey_jarvis": "jarvis",
    "hey_mycroft": "tars",
    "hey_rhasspy": "guardian",
    "alexa": "sage",
}


def parse_words(spec: str) -> list[str]:
    """'Hey Jarvis, alexa' -> ['hey_jarvis', 'alexa'] (only phrases that exist)."""
    words = []
    for w in (spec or "").replace(";", ",").split(","):
        w = "_".join(w.strip().lower().replace("-", " ").split())
        if w and w not in words:
            words.append(w)
    return words


def persona_for(word: str, default: str = "jarvis") -> str:
    return WAKE_PERSONAS.get(word, default)


class WakeDetector:
    """wait() blocks until a wake phrase is heard and returns its name (None if the stream ends)."""

    def __init__(self, words: list[str], threshold: float = 0.5, model_path: str = "", device=None,
                 model_factory=None, stream_factory=None):
        self.words = words or ["hey_jarvis"]
        self.threshold, self.device = threshold, device
        self.model_path = model_path
        self._model_factory, self._stream_factory = model_factory, stream_factory
        self._model = None

    @property
    def names(self) -> list[str]:
        return [Path(self.model_path).stem] if self.model_path else self.words

    def prepare(self) -> None:
        """Load the model, downloading the ready-made ones the first time (a few MB)."""
        if self._model is not None:
            return
        if self._model_factory is not None:
            self._model = self._model_factory(self.model_path or self.words)
            return
        import openwakeword
        from openwakeword.model import Model
        def wanted():
            # openWakeWord rewrites the list it is given (names become file paths), so hand it a fresh copy
            return [self.model_path] if self.model_path else list(self.words)
        try:
            self._model = Model(wakeword_models=wanted(), inference_framework="onnx")
        except Exception:
            if self.model_path:
                raise
            openwakeword.utils.download_models()
            self._model = Model(wakeword_models=wanted(), inference_framework="onnx")

    def _open_stream(self):
        if self._stream_factory:
            return self._stream_factory()
        import sounddevice as sd
        return sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                              blocksize=WAKE_FRAME, device=self.device)

    def match(self, scores: dict) -> str | None:
        """The wake phrase whose score passed the threshold (best one), or None."""
        best, best_score = None, self.threshold
        for key, score in scores.items():
            k = str(key).lower().replace(" ", "_")
            for name in self.names:
                if (k == name or k.startswith(name + "_")) and float(score) >= best_score:
                    best, best_score = name, float(score)
        return best

    def wait(self) -> str | None:
        import numpy as np
        self.prepare()
        reset = getattr(self._model, "reset", None)
        if reset:
            reset()                                   # forget the audio from before
        with self._open_stream() as stream:
            while True:
                data, _ = stream.read(WAKE_FRAME)
                frame = np.asarray(data).reshape(-1).astype(np.int16)
                hit = self.match(self._model.predict(frame))
                if hit:
                    return hit
