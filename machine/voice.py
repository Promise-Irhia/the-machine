"""Voice: microphone listening with silence detection, speech-to-text and text-to-speech.

Hearing:  sounddevice (mic) -> Endpointer (finds where you start and stop talking) -> STT
          STT backends: faster-whisper (local, offline after a one-time model download) or Google web.
Speaking: Piper neural voices (natural, free, offline) when installed; otherwise Windows built-in voices
          through PowerShell's System.Speech.
          Each persona gets its own voice profile (see personas.py).

The conversation is half-duplex: the machine stops listening while it talks, so it never hears itself.
"""
from __future__ import annotations

import collections
import os
import re
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_LEN = SAMPLE_RATE * FRAME_MS // 1000   # 480 samples
PRE_ROLL_FRAMES = 10                          # keep 300 ms before speech starts so the first word isn't clipped

# ----------------------------------------------------------------------------
# Making replies speakable
# ----------------------------------------------------------------------------
_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_BULLET = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+", re.M)
_RULE = re.compile(r"^\s*[-=_*]{3,}\s*$", re.M)
_EMPHASIS = re.compile(r"(?<!\w)(\*{1,3}|_{1,3})(?=\S)(.+?)(?<=\S)\1(?!\w)")


def clean_for_speech(text: str, max_chars: int = 1500) -> str:
    """Strip markdown, code, links and emoji so a speech synthesizer reads it naturally."""
    t = _CODE_BLOCK.sub(" ", text)
    t = _LINK.sub(r"\1", t)
    t = _URL.sub(" ", t)
    t = t.replace("`", "")
    t = _EMOJI.sub("", t)
    t = _RULE.sub("", t)
    t = _HEADING.sub("", t)
    t = _BULLET.sub("", t)
    t = _EMPHASIS.sub(r"\2", t)
    t = t.replace("|", ", ").replace("&", " and ").replace("~", "about ")
    t = t.replace("->", " to ").replace("→", " to ")
    t = re.sub(r"(\d)\s?%", r"\1 percent", t)
    lines = []
    for line in t.splitlines():
        line = re.sub(r"\s+", " ", line).strip(" ,")
        if line:
            lines.append(line if line[-1] in ".!?:;" else line + ".")
    out = " ".join(lines)
    if len(out) > max_chars:
        cut = out[:max_chars]
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        out = cut[:end + 1] if end > max_chars // 2 else cut
    return out.strip()


# ----------------------------------------------------------------------------
# Finding the start and end of an utterance
# ----------------------------------------------------------------------------
class Endpointer:
    """Energy-based voice activity detector. Feed it one RMS value per 30 ms frame.

    feed() returns: "wait" (nothing yet), "speech" (you are talking), "done" (you stopped),
    "timeout" (no one spoke). The noise floor is measured over the first few frames, so it adapts
    to a quiet room or a noisy fan. Clicks shorter than ~150 ms are ignored.
    """

    def __init__(self, frame_ms: int = FRAME_MS, min_rms: float = 300.0, start_ratio: float = 3.0,
                 max_threshold: float = 2500.0, calib_frames: int = 12, silence_ms: int = 900,
                 max_ms: int = 30000, no_speech_ms: int = 8000, min_voiced_frames: int = 5):
        self.frame_ms, self.min_rms, self.start_ratio = frame_ms, min_rms, start_ratio
        self.max_threshold, self.calib_frames = max_threshold, calib_frames
        self.silence_ms, self.max_ms, self.no_speech_ms = silence_ms, max_ms, no_speech_ms
        self.min_voiced_frames = min_voiced_frames
        self.n = 0
        self._noise_sum = 0.0
        self.threshold = min_rms
        self.started = False
        self.voiced = 0
        self.silence = 0
        self._start_n = 0

    def _reset(self) -> None:
        self.started, self.voiced, self.silence = False, 0, 0

    def feed(self, rms: float) -> str:
        self.n += 1
        if self.n <= self.calib_frames:
            self._noise_sum += rms
            if self.n == self.calib_frames:
                noise = self._noise_sum / self.calib_frames
                self.threshold = min(max(self.min_rms, noise * self.start_ratio), self.max_threshold)
            return "wait"
        if not self.started:
            if rms > self.threshold:
                self.started, self.voiced, self.silence, self._start_n = True, 1, 0, self.n
                return "speech"
            return "timeout" if self.n * self.frame_ms >= self.no_speech_ms else "wait"
        if rms > self.threshold:
            self.voiced += 1
            self.silence = 0
        elif rms > self.threshold * 0.5:
            self.silence = 0
        else:
            self.silence += 1
        too_long = (self.n - self._start_n) * self.frame_ms >= self.max_ms
        if self.silence * self.frame_ms >= self.silence_ms or too_long:
            if self.voiced < self.min_voiced_frames:
                self._reset()          # it was just a click or a cough
                return "wait"
            return "done"
        return "speech"


# ----------------------------------------------------------------------------
# Speech to text
# ----------------------------------------------------------------------------
_HALLUCINATIONS = {"you", "thank you", "thanks for watching", "thank you for watching"}


def _drop_artifacts(text: str, seconds: float) -> str:
    """Whisper sometimes invents 'thank you' from near-silence; ignore that on very short clips."""
    norm = re.sub(r"[^a-z ]", "", text.lower()).strip()
    return "" if (norm in _HALLUCINATIONS and seconds < 2.0) else text.strip()


class WhisperSTT:
    """Local, offline speech recognition (faster-whisper). First use downloads the model once."""

    PROMPT = ("Jarvis, TARS, Guardian, Sage, Critic, the Machine, blackjack, Aviator, Kelly, Elo, "
              "SportyBet, Bet9ja, odds, accumulator, parlay, xG.")

    def __init__(self, model_name: str = "base.en", hints: str = ""):
        self.model_name = model_name
        self.hints = hints            # extra words to listen for, such as the names you gave the personas
        self._model = None

    def load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio, sample_rate: int = SAMPLE_RATE) -> str:
        import numpy as np
        if sample_rate != SAMPLE_RATE:
            raise ValueError("expected 16 kHz audio")
        model = self.load()
        samples = np.asarray(audio).astype(np.float32) / 32768.0
        segments, _ = model.transcribe(
            samples, language="en" if self.model_name.endswith(".en") else None, beam_size=1,
            vad_filter=True, condition_on_previous_text=False, initial_prompt=(self.PROMPT + " " + self.hints).strip())
        text = " ".join(s.text.strip() for s in segments if getattr(s, "no_speech_prob", 0.0) < 0.6)
        return _drop_artifacts(text, len(samples) / sample_rate)


class GoogleSTT:
    """Free Google web speech recognition via the SpeechRecognition package. Needs internet."""

    def transcribe(self, audio, sample_rate: int = SAMPLE_RATE) -> str:
        import speech_recognition as sr
        recognizer = sr.Recognizer()
        data = sr.AudioData(audio.astype("<i2").tobytes(), sample_rate, 2)
        try:
            text = recognizer.recognize_google(data)
        except sr.UnknownValueError:
            return ""
        return _drop_artifacts(text, len(audio) / sample_rate)


def make_stt(backend: str = "whisper", model: str = "base.en", hints: str = ""):
    if backend == "google":
        return GoogleSTT()
    if backend == "whisper":
        return WhisperSTT(model, hints)
    raise ValueError(f"unknown STT backend {backend!r} (use 'whisper' or 'google')")


# ----------------------------------------------------------------------------
# Microphone
# ----------------------------------------------------------------------------
class Listener:
    """Records one utterance from the microphone and returns it as text (None if nobody spoke)."""

    def __init__(self, stt, device=None, stream_factory=None, **endpointer_kwargs):
        self.stt, self.device = stt, device
        self._stream_factory = stream_factory
        self._ep_kwargs = endpointer_kwargs

    def prepare(self) -> None:
        """Load the speech model now so the first question isn't slow."""
        load = getattr(self.stt, "load", None)
        if load:
            load()

    def _open_stream(self):
        if self._stream_factory:
            return self._stream_factory()
        import sounddevice as sd
        return sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                              blocksize=FRAME_LEN, device=self.device)

    def listen(self) -> str | None:
        import numpy as np
        ep = Endpointer(**self._ep_kwargs)
        pre = collections.deque(maxlen=PRE_ROLL_FRAMES)
        buf: list = []
        with self._open_stream() as stream:
            while True:
                data, _ = stream.read(FRAME_LEN)
                frame = np.asarray(data).reshape(-1)
                rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
                pre.append(frame)
                state = ep.feed(rms)
                if ep.started:
                    buf = list(pre) if not buf else buf + [frame]
                else:
                    buf = []
                if state == "timeout":
                    return None
                if state == "done":
                    break
        text = self.stt.transcribe(np.concatenate(buf), SAMPLE_RATE)
        return text.strip() or None


# ----------------------------------------------------------------------------
# Text to speech
# ----------------------------------------------------------------------------
_PS_SPEAK = r'''
param([string]$Gender = "Male", [string]$Culture = "en-US", [int]$Rate = 0,
      [string]$Name = "", [string]$TextFile)
Add-Type -AssemblyName System.Speech
$text = [System.IO.File]::ReadAllText($TextFile, [System.Text.Encoding]::UTF8)
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($Name -ne "") {
    try { $s.SelectVoice($Name) } catch { }
} else {
    $g = [System.Speech.Synthesis.VoiceGender]$Gender
    try {
        $c = New-Object System.Globalization.CultureInfo($Culture)
        $s.SelectVoiceByHints($g, [System.Speech.Synthesis.VoiceAge]::NotSet, 0, $c)
    } catch {
        try { $s.SelectVoiceByHints($g) } catch { }
    }
}
$s.Rate = $Rate
$s.Speak($text)
'''

_PS_LIST = (
    "Add-Type -AssemblyName System.Speech; "
    "(New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices() | "
    "ForEach-Object { $_.VoiceInfo } | "
    "Select-Object Name, Gender, Culture | Format-Table -AutoSize | Out-String"
)


class NullSpeaker:
    """Used when no speech engine is available (for example outside Windows)."""
    available = False

    def speak(self, text: str, persona: str = "jarvis") -> None:
        return None

    def list_voices(self) -> str:
        return "No text-to-speech engine available on this system."


class WindowsSpeaker:
    available = True

    def __init__(self, workdir: str | Path, profiles: dict, powershell: str = "powershell"):
        self.profiles, self.powershell = profiles, powershell
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.script = self.workdir / "speak.ps1"
        self.script.write_text(_PS_SPEAK, encoding="utf-8")

    def profile(self, persona: str) -> dict:
        p = dict(self.profiles.get(persona) or {"gender": "Male", "culture": "en-US", "rate": 0})
        p["name"] = os.environ.get(f"MACHINE_VOICE_{persona.upper()}", "")
        return p

    @staticmethod
    def build_command(powershell: str, script, profile: dict, text_file) -> list[str]:
        return [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(script),
                "-Gender", str(profile.get("gender", "Male")),
                "-Culture", str(profile.get("culture", "en-US")),
                "-Rate", str(int(profile.get("rate", 0))),
                "-Name", str(profile.get("name", "")),
                "-TextFile", str(text_file)]

    def speak(self, text: str, persona: str = "jarvis") -> None:
        text = text.strip()
        if not text:
            return
        fd, path = tempfile.mkstemp(suffix=".txt", dir=self.workdir)
        os.close(fd)
        try:
            Path(path).write_text(text, encoding="utf-8")
            cmd = self.build_command(self.powershell, self.script, self.profile(persona), path)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=flags)
            try:
                proc.wait()
            except KeyboardInterrupt:      # Ctrl+C silences it immediately
                proc.kill()
                raise
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def list_voices(self) -> str:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.run([self.powershell, "-NoProfile", "-Command", _PS_LIST],
                             capture_output=True, text=True, timeout=30, creationflags=flags)
        return (out.stdout or out.stderr).strip()


# ----------------------------------------------------------------------------
# Piper: natural offline neural voices
# ----------------------------------------------------------------------------
def find_piper_module() -> str | None:
    """Name of the installed Piper module ('piper_tts' in current releases, 'piper' in older ones)."""
    for name in ("piper_tts", "piper"):
        try:
            if importlib.util.find_spec(name) is not None:
                return name
        except (ImportError, ValueError):
            continue
    return None


def piper_voice_name(persona: str, profiles: dict) -> str:
    env = os.environ.get(f"MACHINE_PIPER_{persona.upper()}", "").strip()
    return env or str((profiles.get(persona) or {}).get("piper", ""))


def download_piper_voices(names, data_dir, module: str | None = None, python: str | None = None,
                         run=subprocess.run) -> list:
    """Download voices one by one. Returns [(name, ok, message)]."""
    module = module or find_piper_module() or "piper_tts"
    python = python or sys.executable
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        try:
            proc = run([python, "-m", f"{module}.download_voices", "--data-dir", str(data_dir), name],
                       capture_output=True, text=True, timeout=600)
            ok = proc.returncode == 0
            msg = "" if ok else (proc.stderr or proc.stdout or "failed").strip().splitlines()[-1][:200]
        except Exception as exc:
            ok, msg = False, str(exc)
        results.append((name, ok, msg))
    return results


def list_piper_voices(module: str | None = None, python: str | None = None, run=subprocess.run) -> str:
    module = module or find_piper_module() or "piper_tts"
    proc = run([python or sys.executable, "-m", f"{module}.download_voices"],
               capture_output=True, text=True, timeout=120)
    return (proc.stdout or proc.stderr or "").strip()


def play_wav(path) -> None:
    """Play a WAV file and wait for it to finish. Ctrl+C stops the sound."""
    import wave
    try:
        import numpy as np
        import sounddevice as sd
        with wave.open(str(path), "rb") as w:
            rate, ch = w.getframerate(), w.getnchannels()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if ch > 1:
            data = data.reshape(-1, ch)
        try:
            sd.play(data, rate)
            sd.wait()
        except KeyboardInterrupt:
            sd.stop()
            raise
        return
    except ImportError:
        pass
    import winsound                      # Windows fallback
    winsound.PlaySound(str(path), winsound.SND_FILENAME)


class PiperSpeaker:
    """Speaks with Piper voices; falls back to another speaker when a voice file is missing or fails."""
    available = True

    def __init__(self, voices_dir, profiles: dict, fallback=None, python: str | None = None,
                 module: str | None = None, player=play_wav, runner=subprocess.run, warn=print):
        self.voices_dir, self.profiles = Path(voices_dir), profiles
        self.fallback = fallback
        self.python = python or sys.executable
        self.module = module or find_piper_module() or "piper_tts"
        self.player, self.runner, self.warn = player, runner, warn
        self._warned: set = set()

    @staticmethod
    def build_synth_command(python, module, voice, data_dir, wav, text) -> list[str]:
        return [str(python), "-m", module, "-m", voice, "--data-dir", str(data_dir),
                "-f", str(wav), "--", text]

    def voice_for(self, persona: str) -> str:
        return piper_voice_name(persona, self.profiles)

    def has_voice(self, voice: str) -> bool:
        return bool(voice) and (self.voices_dir / f"{voice}.onnx").exists() \
            and (self.voices_dir / f"{voice}.onnx.json").exists()

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.warn(msg)

    def _fallback(self, text: str, persona: str) -> None:
        if self.fallback is not None:
            self.fallback.speak(text, persona)

    def speak(self, text: str, persona: str = "jarvis") -> None:
        text = text.strip()
        if not text:
            return
        voice = self.voice_for(persona)
        if not self.has_voice(voice):
            self._warn_once(voice, f"(Voice '{voice or persona}' is not downloaded; using the Windows voice. "
                                   "Type /getvoices to download the natural ones.)")
            return self._fallback(text, persona)
        fd, wav = tempfile.mkstemp(suffix=".wav", dir=self.voices_dir)
        os.close(fd)
        try:
            cmd = self.build_synth_command(self.python, self.module, voice, self.voices_dir, wav, text)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = self.runner(cmd, capture_output=True, text=True, timeout=120, creationflags=flags)
                ok = proc.returncode == 0 and os.path.getsize(wav) > 44
            except Exception:
                ok = False
            if not ok:
                self._warn_once("synth:" + voice, "(Piper could not speak; using the Windows voice.)")
                return self._fallback(text, persona)
            self.player(wav)
        finally:
            try:
                os.remove(wav)
            except OSError:
                pass

    def list_voices(self) -> str:
        lines = ["Natural (Piper) voices:"]
        for key in self.profiles:
            v = self.voice_for(key)
            lines.append(f"  {key:9} {v or '-':26} {'ready' if self.has_voice(v) else 'not downloaded (/getvoices)'}")
        if self.fallback is not None:
            lines += ["", "Windows voices (fallback):", self.fallback.list_voices()]
        return "\n".join(lines)


def make_speaker(workdir: str | Path, profiles: dict, voices_dir: str | Path | None = None):
    base = WindowsSpeaker(workdir, profiles) if (os.name == "nt" and shutil.which("powershell")) else None
    if voices_dir is not None and find_piper_module():
        return PiperSpeaker(voices_dir, profiles, fallback=base)
    return base or NullSpeaker()
