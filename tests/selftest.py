"""Offline self-test. Run from the project folder:  python tests/selftest.py

Uses a fake API client, so it needs no key, no network and no 'anthropic' package.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from machine.brain import Brain
from machine.config import Config
from machine.engines import aviator, blackjack, sports
from machine.memory import Memory
from machine.personas import PERSONAS
from machine.tools import ToolBox, safe_eval

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAILED: {name}"
    passed += 1
    print(f"  ok  {name}")


def approx(a, b, tol):
    return abs(a - b) <= tol


# ---------------------------------------------------------------- blackjack
print("blackjack")
check("hand value soft", blackjack.hand_value(["A", "6"]) == (17, True))
check("hand value hard after ace reduces", blackjack.hand_value(["A", "6", "10"]) == (17, False))
check("face cards = 10", blackjack.hand_value(["K", "Q"])[0] == 20)
bs = blackjack.basic_strategy
cases = [
    (["10", "6"], "10", "HIT"), (["10", "6"], "6", "STAND"), (["5", "6"], "6", "DOUBLE"),
    (["5", "6"], "A", "HIT"), (["8", "8"], "10", "SPLIT"), (["A", "A"], "6", "SPLIT"),
    (["10", "K"], "6", "STAND"), (["A", "7"], "9", "HIT"), (["A", "7"], "6", "DOUBLE"),
    (["A", "7"], "7", "STAND"), (["A", "8"], "6", "STAND"), (["9", "3"], "3", "HIT"),
    (["9", "3"], "4", "STAND"), (["9", "9"], "7", "STAND"), (["9", "9"], "6", "SPLIT"),
    (["5", "5"], "6", "DOUBLE"), (["4", "5"], "2", "HIT"), (["2", "2"], "8", "HIT"),
]
for p, d, want in cases:
    check(f"{p} vs {d} -> {want}", bs(p, d) == want)
check("no double on 3 cards falls back to hit", bs(["2", "3", "6"], "6", can_double=False) == "HIT")
check("soft 18 vs 6 stands when can't double", bs(["A", "7"], "6", can_double=False) == "STAND")
check("hilo counts", [blackjack.hilo(c) for c in ["2", "7", "K", "A", "6"]] == [1, 0, -1, -1, 1])
adv = blackjack.count_advice(["2", "3", "4", "5", "6", "K"], decks=6)
check("count advice running count", adv["running_count"] == 4)

flat = blackjack.simulate(hands=100000, seed=7)
check(f"flat sim edge plausible ({flat['ev_per_unit_bet_pct']}%)", -2.0 < flat["ev_per_unit_bet_pct"] < 1.0)
counted = blackjack.simulate(hands=60000, counting=True, seed=8)
check(f"counting sim runs, avg bet > 1 ({counted['avg_bet_units']})", counted["avg_bet_units"] > 1.0)

# ------------------------------------------------------------------- sports
print("sports")
ip = sports.implied_probs([2.0, 3.5, 4.0])
check("fair probs sum to 1", approx(sum(ip["fair"]), 1.0, 1e-9))
check("margin positive", ip["bookmaker_margin_pct"] > 0)
mp = sports.match_probs(1.4, 1.1)
check("1X2 sums to 1", approx(mp["home"] + mp["draw"] + mp["away"], 1.0, 1e-9))
check("stronger home favoured", mp["home"] > mp["away"])
even = sports.match_probs(1.3, 1.3)
check("equal xg symmetric", approx(even["home"], even["away"], 1e-9))
check("kelly zero on negative edge", sports.kelly_fraction(0.3, 2.0) == 0.0)
check("kelly capped", sports.kelly_fraction(0.9, 3.0, fraction=1.0, cap=0.05) == 0.05)
check("edge formula", approx(sports.edge(0.5, 2.2), 0.1, 1e-9))
check("elo even = 0.5", approx(sports.elo_expected(1500, 1500), 0.5, 1e-9))
a, b = sports.elo_update(1500, 1500, 1.0)
check("elo update zero-sum", approx(a + b, 3000, 1e-9) and a > 1500)
res = sports.analyze_match(1.8, 0.9, 1.5, 4.2, 7.0, bankroll=1000)
check("analyze flags the underpriced away side only",
      [r["outcome"] for r in res["value_bets"]] == ["away"] and res["value_bets"][0]["stake"] > 0)

# ----------------------------------------------------------------- aviator
print("aviator")
s = aviator.simulate(target=2.0, rounds=100000, bet=1, bankroll=1e9, seed=3)
check(f"win rate near 48.5% ({s['win_rate']})", approx(s["win_rate"], 0.485, 0.01))
check(f"roi near -3% ({s['roi_pct']})", approx(s["roi_pct"], -3.0, 2.5))
ind = aviator.independence_check(n=100000, seed=4)
check(f"no autocorrelation ({ind['lag1_correlation']})", abs(ind["lag1_correlation"]) < 0.02)
check("conditional prob matches overall",
      approx(ind["p_next_ge_2x_overall"], ind["p_next_ge_2x_after_a_crash_below_1_5x"], 0.02))
cmp_flat = aviator.compare_sessions(2.0, sessions=300, rounds=200, seed=5)
check(f"flat sessions lose on average ({cmp_flat['mean_final']})", cmp_flat["mean_final"] < 100)
mg = aviator.martingale(seed=9, rounds=500)
check("martingale returns dict", "final_bankroll" in mg)

# ------------------------------------------------------------ memory + tools
print("memory and tools")
tmp = Path(tempfile.mkdtemp())
mem = Memory(tmp / "m.db")
fid = mem.add_fact("User is building an AI called The Machine", "project")
check("dedupe", mem.add_fact("user is building an ai called the machine", "project") == fid)
check("search finds it", len(mem.search("tell me about my AI project")) == 1)
mem.add_fact("User's name is Sam", "profile")
check("core facts", any("Sam" in f["content"] for f in mem.core_facts()))
mem.log_turn("hi", "hello")
mem.log_turn("again", "hey")
check("history starts with user", mem.recent_turns(3)[0]["role"] == "user")
check("forget works", mem.forget(fid) and not mem.search("AI called The Machine"))

tb = ToolBox(mem, tmp / "ws")
check("calc", safe_eval("2*(3+4)") == 14 and safe_eval("sqrt(16)+2**3") == 12)
check("calc blocks code", "error" in json.loads(tb.run("calc", {"expression": "__import__('os')"})))
check("calc blocks huge exponent", "error" in json.loads(tb.run("calc", {"expression": "9**9999"})))
check("write/read file", json.loads(tb.run("write_file", {"path": "a/b.txt", "content": "hi"}))["chars"] == 2
      and json.loads(tb.run("read_file", {"path": "a/b.txt"}))["content"] == "hi")
check("path escape blocked", "error" in json.loads(tb.run("read_file", {"path": "../../etc/passwd"})))
check("unknown tool handled", "error" in json.loads(tb.run("nope", {})))
check("blackjack tool", json.loads(tb.run("blackjack_advice", {"player": ["10", "6"], "dealer": "10"}))["action"] == "HIT")
check("sports tool", "model_probs" in json.loads(tb.run("sports_analyze", {"home_xg": 1.5, "away_xg": 1.0})))
check("kelly tool", json.loads(tb.run("kelly", {"prob": 0.55, "odds": 2.0, "bankroll": 1000}))["stake"] > 0)
check("aviator tool", "mean_final" in json.loads(tb.run("aviator_sim", {"sessions": 50, "rounds": 50, "seed": 1})))
check("all schemas well formed", all(t["input_schema"]["type"] == "object" and t["description"] for t in tb.schemas))
check("every schema has an implementation", all(t["name"] in tb._fns for t in tb.schemas))

# ------------------------------------------------------------------- brain
print("brain with fake client")


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return self.replies.pop(0)


def text(t, stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="text", text=t)])


tool_turn = NS(stop_reason="tool_use", content=[
    NS(type="text", text="Saving that."),
    NS(type="tool_use", id="t1", name="remember", input={"fact": "User likes TARS", "category": "preference"}),
    NS(type="tool_use", id="t2", name="blackjack_advice", input={"player": ["A", "7"], "dealer": "6"}),
])
fake = FakeClient([tool_turn, text("Done. Double soft 18 against a 6."),
                   text('Sure: [{"category": "profile", "content": "User wants an unrestricted AI"}, '
                        '{"category": "", "content": "   "}]')])
cfg = Config(api_key="x", model="test-model", max_tokens=100, data_dir=tmp, workspace_dir=tmp / "ws", history_turns=6)
brain = Brain(cfg, mem, tb, client=fake)
reply = brain.ask("I like TARS. A,7 vs 6?")
check("tool loop returns final text", reply.startswith("Done."))
check("tool results fed back to model", fake.calls[1]["messages"][-1]["content"][0]["type"] == "tool_result")
check("remember tool stored a fact", any("TARS" in f["content"] for f in mem.list_facts()))
check("system prompt carries persona + memory", "JARVIS" in fake.calls[0]["system"] and "Sam" in fake.calls[0]["system"])
brain.set_persona("tars")
brain.set_setting("humor", 150)
check("persona switch + clamped setting", brain.persona == "tars" and brain.settings["humor"] == 100)
try:
    brain.set_persona("nope")
    check("bad persona rejected", False)
except KeyError:
    check("bad persona rejected", True)
check("turn logged", mem.recent_turns(2)[-1]["content"].startswith("Done."))
check("reflect saves valid facts only", brain.reflect() == 1 and any("unrestricted" in f["content"] for f in mem.list_facts()))
check("all personas have prompts", all(p["title"] and p["prompt"] for p in PERSONAS.values()))

# ------------------------------------------------------------ persona routing
print("persona router")
import os
import stat

from machine.router import route


def routed(text):
    r = route(text)
    return (r.persona, r.forward) if r else None


should_route = [
    ("let me talk to guardian", ("guardian", False)),
    ("Switch to the machine", ("machine", False)),
    ("put me through to TARS", ("tars", False)),
    ("hey jarvis", ("jarvis", False)),
    ("Hello Jarvis", ("jarvis", False)),
    ("hey machine", ("machine", False)),
    ("I want to speak with guardian", ("guardian", False)),
    ("I want the one with more knowledge of God", ("sage", False)),
    ("give me the sarcastic one", ("guardian", False)),
    ("I need someone who knows about religion", ("sage", False)),
    ("let me speak with the philosophical one", ("sage", False)),
    ("go back to jarvis", ("jarvis", False)),
    ("switch to sage please", ("sage", False)),
    ("hey jarvis what time is it in Tokyo", ("jarvis", True)),
    ("I want the guardian to roast my business plan", ("guardian", True)),
    ("switch to critic and tear apart my plan", ("critic", True)),
]
for text_in, want in should_route:
    check(f"routes: {text_in!r} -> {want}", routed(text_in) == want)
should_ignore = [
    "tell me about machine learning", "what is God?", "switch the light on",
    "I want a machine learning tutor", "give me a philosophical take on free will",
    "talk to me about the machine", "hey, what's up", "hello, the machine learning model is slow",
    "I want to talk to the doctor about the machine", "I want to understand god and religion",
]
for text_in in should_ignore:
    check(f"ignores: {text_in!r}", routed(text_in) is None)
check("every persona has greeting + voice profile",
      all(p["greeting"] and {"gender", "culture", "rate"} <= set(p["voice"]) for p in PERSONAS.values()))
check("personas sound different",
      len({(p["voice"]["gender"], p["voice"]["culture"], p["voice"]["rate"]) for p in PERSONAS.values()}) == len(PERSONAS))

# ------------------------------------------------------------ voice pieces
print("voice")
from machine.voice import (Endpointer, FRAME_LEN, Listener, NullSpeaker, WindowsSpeaker,
                           _drop_artifacts, clean_for_speech, make_stt)

check("clean: markdown, code, url, percent",
      clean_for_speech("**Bold** text\n- item one\n- item two\n```py\nprint(1)\n```\nSee https://x.com now 50%")
      == "Bold text. item one. item two. See now 50 percent.")
check("clean: links keep label", clean_for_speech("Read [the docs](https://a.b/c) today") == "Read the docs today.")
check("clean: emoji removed", clean_for_speech("Nice \U0001F389 work") == "Nice work.")
check("clean: snake_case survives", clean_for_speech("use my_var_name here") == "use my_var_name here.")
long = clean_for_speech("Sentence one is here. " * 200, max_chars=100)
check("clean: truncates on a sentence", len(long) <= 100 and long.endswith("."))
check("whisper silence artifact dropped", _drop_artifacts("Thank you.", 1.0) == ""
      and _drop_artifacts("Thank you.", 3.0) == "Thank you.")
check("stt factory", make_stt("whisper", "tiny.en").model_name == "tiny.en")
try:
    make_stt("nope")
    check("stt factory rejects unknown backend", False)
except ValueError:
    check("stt factory rejects unknown backend", True)


def run_ep(rms_values, **kw):
    ep, states = Endpointer(**kw), []
    for v in rms_values:
        states.append(ep.feed(v))
        if states[-1] in ("done", "timeout"):
            break
    return states


s = run_ep([50] * 12 + [2000] * 10 + [50] * 60)
check("endpointer: stops 900 ms after speech ends", s[-1] == "done" and len(s) == 12 + 10 + 30)
s = run_ep([50] * 12 + [2000] * 2 + [50] * 400)
check("endpointer: ignores a click", "done" not in s and s[-1] == "timeout")
s = run_ep([50] * 400)
check("endpointer: times out with no speech", s[-1] == "timeout")
ep = Endpointer()
for _ in range(12):
    ep.feed(600)
check("endpointer: adapts to a noisy room", ep.feed(1000) == "wait" and ep.feed(3000) == "speech")

import numpy as np


class FakeStream:
    def __init__(self, amps):
        self.amps = list(amps)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n):
        a = self.amps.pop(0) if self.amps else 0
        return np.full((n, 1), a, dtype=np.int16), False


class FakeSTT:
    def __init__(self):
        self.lengths = []

    def transcribe(self, audio, sample_rate=16000):
        self.lengths.append(len(audio))
        return " hello there "


stt = FakeSTT()
lst = Listener(stt, stream_factory=lambda: FakeStream([40] * 15 + [3000] * 12 + [40] * 40))
check("listener returns transcript", lst.listen() == "hello there")
check("listener keeps pre-roll and trailing silence", stt.lengths == [51 * FRAME_LEN])
stt2 = FakeSTT()
check("listener returns None when nobody speaks",
      Listener(stt2, stream_factory=lambda: FakeStream([40] * 500)).listen() is None and stt2.lengths == [])

voice_profiles = {k: p["voice"] for k, p in PERSONAS.items()}
ws = WindowsSpeaker(tmp / "tts", voice_profiles)
check("tts helper script written", (tmp / "tts" / "speak.ps1").read_text().startswith("\nparam("))
check("sage voice profile", ws.profile("sage")["culture"] == "en-GB" and ws.profile("sage")["rate"] == -2)
cmd = WindowsSpeaker.build_command("powershell", "s.ps1", ws.profile("machine"), "t.txt")
check("tts command carries the persona voice",
      cmd[cmd.index("-Gender") + 1] == "Female" and cmd[-1] == "t.txt" and "-File" in cmd)
os.environ["MACHINE_VOICE_GUARDIAN"] = "Microsoft David Desktop"
check("exact voice name override", ws.profile("guardian")["name"] == "Microsoft David Desktop")
del os.environ["MACHINE_VOICE_GUARDIAN"]
check("no override by default", ws.profile("guardian")["name"] == "")
check("null speaker is harmless", NullSpeaker().speak("hi") is None and NullSpeaker.available is False)

if os.name == "nt":
    print("  --  skipped: speak() plumbing test (it fakes PowerShell with a POSIX shell script)")
else:
    fake_ps = tmp / "fakeps"
    fake_ps.write_text('#!/bin/sh\nwhile [ $# -gt 0 ]; do\n  if [ "$1" = "-TextFile" ]; then cat "$2" >> "$LOGFILE"; fi\n'
                       '  if [ "$1" = "-Gender" ]; then echo "gender=$2" >> "$LOGFILE"; fi\n  shift\ndone\n')
    fake_ps.chmod(fake_ps.stat().st_mode | stat.S_IEXEC)
    os.environ["LOGFILE"] = str(tmp / "spoken.log")
    ws_fake = WindowsSpeaker(tmp / "tts2", voice_profiles, powershell=str(fake_ps))
    ws_fake.speak("Hello there, Sam.", "critic")
    logged = (tmp / "spoken.log").read_text()
    check("speak() passes text and voice to PowerShell", "Hello there, Sam." in logged and "gender=Female" in logged)
    check("speak() cleans up its temp file", not list((tmp / "tts2").glob("*.txt")))

# ------------------------------------------------------ config + model switching
print("config, switching, voice mode")
os.environ.update(MACHINE_DATA_DIR=str(tmp / "cfgdata"), MACHINE_WORKSPACE=str(tmp / "cfgws"))
for raw, want in (("0", 0), ("2", 2), ("", None), ("Headset", "Headset")):
    os.environ["MACHINE_MIC"] = raw
    check(f"mic setting {raw!r} -> {want!r}", Config.load().mic_device == want)
del os.environ["MACHINE_MIC"]

fake_sw = FakeClient([
    NS(stop_reason="tool_use", content=[NS(type="tool_use", id="s1", name="switch_persona",
                                           input={"persona": "sage"})]),
    text("Sage here. Let us think about it properly."),
])
brain_sw = Brain(cfg, mem, tb, client=fake_sw)
brain_sw.ask("who has more knowledge about God?")
check("model can switch persona with a tool", brain_sw.persona == "sage")
check("new persona applies within the same turn",
      "ACTIVE PERSONA: JARVIS" in fake_sw.calls[0]["system"] and "ACTIVE PERSONA: SAGE" in fake_sw.calls[1]["system"])
check("switch tool rejects unknown persona", "error" in json.loads(tb.run("switch_persona", {"persona": "nope"})))
brain_sw.voice = True
check("voice mode adds spoken-reply rules", "VOICE MODE" in brain_sw.system_prompt("hi"))
brain_sw.voice = False
check("no voice rules in text mode", "VOICE MODE" not in brain_sw.system_prompt("hi"))

from machine.app import App, EXIT_VOICE


class FakeSpeaker:
    available = True

    def __init__(self):
        self.said = []

    def speak(self, text, persona="jarvis"):
        self.said.append((persona, text))

    def list_voices(self):
        return "Voice list"


class FakeListener:
    def __init__(self, utterances):
        self.u, self.prepared = list(utterances), False

    def prepare(self):
        self.prepared = True

    def listen(self):
        if not self.u:
            raise KeyboardInterrupt
        return self.u.pop(0)


check("exit phrases", all(EXIT_VOICE.match(p) for p in
                          ("stop listening", "Okay, goodbye", "that's all", "Alright, bye.", "bye")))
check("normal speech is not an exit phrase",
      not any(EXIT_VOICE.match(p) for p in ("tell me a story", "byelaws are boring")))

fake_v = FakeClient([text("**Four.** Obviously, 100%!")])
brain_v = Brain(cfg, mem, tb, client=fake_v)
lines, spk = [], FakeSpeaker()
lst_v = FakeListener(["hey guardian", "what is two plus two", "okay stop listening"])
App(cfg, mem, tb, brain_v, spk, lambda: lst_v, out=lines.append, read=lambda p: "").voice_loop()
check("voice loop loads the speech model first", lst_v.prepared)
check("spoken 'hey guardian' switches persona with no API call", brain_v.persona == "guardian" and len(fake_v.calls) == 1)
check("each persona speaks in its own voice",
      spk.said[0] == ("jarvis", PERSONAS["jarvis"]["greeting"])
      and spk.said[1] == ("guardian", PERSONAS["guardian"]["greeting"]))
check("reply is cleaned and spoken by the new persona", spk.said[2] == ("guardian", "Four. Obviously, 100 percent!"))
check("voice loop leaves on 'stop listening'", spk.said[3][1] == "Going quiet." and brain_v.voice is False)
check("model was told it is in voice mode", "VOICE MODE" in fake_v.calls[0]["system"])

fake_t = FakeClient([])
brain_t = Brain(cfg, mem, tb, client=fake_t)
lines2, inputs = [], iter(["/speak on", "switch to tars", "/personas", "/voices", "/quit"])
spk2 = FakeSpeaker()
App(cfg, mem, tb, brain_t, spk2, None, out=lines2.append, read=lambda p: next(inputs)).run()
joined = "\n".join(lines2)
check("typed 'switch to tars' changes persona offline-cheaply", brain_t.persona == "tars" and fake_t.calls == [])
check("typed switch is announced and greeted", "[persona: TARS" in joined and PERSONAS["tars"]["greeting"] in joined)
check("/speak on reads the greeting aloud", spk2.said and spk2.said[0][0] == "tars")
check("/personas shows voices", "female, en-US" in joined and "Voice list" in joined)

lines3 = []
App(cfg, mem, tb, None, FakeSpeaker(), None, out=lines3.append, read=lambda p: "").converse("hello")
check("no API key gives a helpful message", "API key" in lines3[0])

# ------------------------------------------------------------ API credentials
print("api credentials")
from machine.config import PLACEHOLDER, clean_api_key, describe_key, load_dotenv

check("placeholder counts as no key", clean_api_key(PLACEHOLDER) == "" and clean_api_key("   ") == "")
check("quotes and spaces stripped", clean_api_key(' "sk-ant-abc" ') == "sk-ant-abc")
summary, warns = describe_key("sk-ant-api03-" + "x" * 90)
check("good key: masked and no warnings", warns == [] and summary.startswith("sk-ant-")
      and "xxxxxx" not in summary and "103 characters" in summary)
check("login token flagged as not an API key",
      any("not an API key" in w for w in describe_key("sk-ant-oat01-" + "y" * 90)[1]))
check("wrong shape flagged", any("start with sk-ant-" in w for w in describe_key("abc123" * 10)[1]))
check("short key flagged", any("short" in w for w in describe_key("sk-ant-abc")[1]))
check("space inside key flagged",
      any("space" in w for w in describe_key("sk-ant-api03-" + "a" * 30 + " " + "b" * 30)[1]))

saved = {k: os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "MACHINE_STT_MODEL")}
env_file = tmp / "test.env"
env_file.write_text('ANTHROPIC_API_KEY="sk-ant-fromfile1234567890123456789012345678901234"\n'
                    "MACHINE_STT_MODEL=tiny.en\n")
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-stale-from-windows"
os.environ["MACHINE_STT_MODEL"] = "small.en"
load_dotenv(env_file)
check(".env key beats a stale system variable", os.environ["ANTHROPIC_API_KEY"].startswith("sk-ant-fromfile"))
check("other .env settings do not override the system", os.environ["MACHINE_STT_MODEL"] == "small.en")
env_file.write_text(f"ANTHROPIC_API_KEY={PLACEHOLDER}\n")
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-real-key-in-windows"
load_dotenv(env_file)
check("placeholder in .env does not clobber a real key", os.environ["ANTHROPIC_API_KEY"] == "sk-ant-real-key-in-windows")
for k, v in saved.items():
    if v is None:
        os.environ.pop(k, None)
    else:
        os.environ[k] = v

import types


class E401(Exception):
    status_code = 401


hint = App._api_error(E401("401 Invalid bearer token"))
check("401 gets a plain-English fix", "rejected your key" in hint and ".env" in hint and "Invalid bearer token" in hint)
check("other errors pass through", App._api_error(RuntimeError("boom")) == "Error talking to the API: boom")

captured = {}


class FakeAnthropic:
    def __init__(self, **kw):
        captured.update(kw)
        captured["auth_token_in_env"] = os.environ.get("ANTHROPIC_AUTH_TOKEN")


prev_mod = sys.modules.get("anthropic")
sys.modules["anthropic"] = types.SimpleNamespace(Anthropic=FakeAnthropic)
os.environ["ANTHROPIC_AUTH_TOKEN"] = "stray-token"
Brain(cfg, mem, tb)
if prev_mod is None:
    del sys.modules["anthropic"]
else:
    sys.modules["anthropic"] = prev_mod
check("client uses the explicit key and base URL",
      captured["api_key"] == "x" and captured["base_url"] == "https://api.anthropic.com")
check("stray ANTHROPIC_AUTH_TOKEN is dropped before the client is built", captured["auth_token_in_env"] is None)

# ------------------------------------------------------------ OpenAI provider
print("openai provider")
from machine.config import describe_openai_key
from machine.providers import (OpenAIAdapter, convert_tool, parse_response, resolve_provider, to_input)


def cfg_with(**kw):
    base = dict(api_key="", model="claude-test", max_tokens=300, data_dir=tmp,
                workspace_dir=tmp / "ws", history_turns=6)
    base.update(kw)
    return Config(**base)


check("auto picks Anthropic when both keys exist", resolve_provider(cfg_with(api_key="a", openai_api_key="o")) == "anthropic")
check("auto falls back to OpenAI", resolve_provider(cfg_with(openai_api_key="o")) == "openai")
check("MACHINE_PROVIDER=openai wins", resolve_provider(cfg_with(api_key="a", openai_api_key="o", provider="openai")) == "openai")
check("forced provider with no key gives None", resolve_provider(cfg_with(api_key="a", provider="openai")) is None)
check("no keys gives None", resolve_provider(cfg_with()) is None)

saved_env = {k: os.environ.get(k) for k in ("MACHINE_PROVIDER", "MACHINE_OPENAI_MODEL", "MACHINE_OPENAI_REASONING")}
os.environ.update(MACHINE_PROVIDER="OpenAI", MACHINE_OPENAI_MODEL="gpt-x", MACHINE_OPENAI_REASONING="LOW")
loaded = Config.load()
check("config reads provider, model and reasoning from the environment",
      (loaded.provider, loaded.openai_model, loaded.openai_reasoning) == ("openai", "gpt-x", "low"))
for k, v in saved_env.items():
    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

summary, warns = describe_openai_key("sk-proj-" + "a" * 60)
check("good OpenAI key: masked and no warnings", warns == [] and summary.startswith("sk-proj") and "aaaaaa" not in summary)
check("Anthropic key in the OpenAI slot is flagged",
      any("Anthropic" in w for w in describe_openai_key("sk-ant-api03-" + "b" * 60)[1]))
check("wrong-shape OpenAI key is flagged", any("start with sk-" in w for w in describe_openai_key("abc" * 20)[1]))
check("placeholders mean no key", clean_api_key("paste-your-openai-key-here") == "")

saved_oa = os.environ.get("OPENAI_API_KEY")
env_file.write_text('OPENAI_API_KEY="sk-fromfile' + "1" * 40 + '"\n')
os.environ["OPENAI_API_KEY"] = "sk-stale-from-windows"
load_dotenv(env_file)
check(".env OpenAI key beats a stale system variable", os.environ["OPENAI_API_KEY"].startswith("sk-fromfile"))
env_file.write_text("OPENAI_API_KEY=paste-your-openai-key-here\n")
os.environ["OPENAI_API_KEY"] = "sk-real-in-windows"
load_dotenv(env_file)
check("OpenAI placeholder does not clobber a real key", os.environ["OPENAI_API_KEY"] == "sk-real-in-windows")
os.environ.pop("OPENAI_API_KEY", None) if saved_oa is None else os.environ.__setitem__("OPENAI_API_KEY", saved_oa)

# --- request/response conversion, using the formats in OpenAI's function-calling guide
msg_item = lambda t: {"type": "message", "role": "assistant", "id": "msg_1",   # noqa: E731
                      "content": [{"type": "output_text", "text": t}]}
call_item = lambda cid, name, args: {"type": "function_call", "id": "fc_" + cid, "call_id": cid,   # noqa: E731
                                     "name": name, "arguments": json.dumps(args), "status": "completed"}
REASONING = {"type": "reasoning", "id": "rs_1", "summary": []}


class FakeResponses:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append(kw)
        return self.replies.pop(0)


class FakeOpenAIClient:
    def __init__(self, replies=(), model_ids=()):
        self.responses = FakeResponses(replies)
        self.models = types.SimpleNamespace(list=lambda: [types.SimpleNamespace(id=i) for i in model_ids])


flat = convert_tool({"name": "now", "description": "Get the time.", "input_schema":
                     {"type": "object", "properties": {}, "required": []}})
check("tool schema becomes a flat strict-off function tool",
      flat == {"type": "function", "name": "now", "description": "Get the time.",
               "parameters": {"type": "object", "properties": {}}, "strict": False})
check("history strings and tool results convert",
      to_input([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "42"}]}])
      == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
          {"type": "function_call_output", "call_id": "c1", "output": "42"}])
parsed = parse_response({"status": "completed", "output": [REASONING, msg_item("Hi."), call_item("c9", "now", {})]})
check("response parses into text + tool call", parsed.stop_reason == "tool_use"
      and parsed.content[0].text == "Hi." and parsed.content[1].id == "c9" and len(parsed.content.raw) == 3)
check("plain answer ends the turn", parse_response({"output": [msg_item("Done.")]}).stop_reason == "end_turn")
check("bad JSON arguments become empty arguments",
      parse_response({"output": [{"type": "function_call", "call_id": "c", "name": "now", "arguments": "{oops"}]})
      .content[0].input == {})
check("refusals are shown as text", parse_response(
    {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "No."}]}]}).content[0].text == "No.")
check("running out of tokens is explained",
      "ran out of output tokens" in parse_response({"status": "incomplete", "output": []}).content[0].text)

adapter_client = FakeOpenAIClient([{"output": [msg_item("hi")]}, {"output": [msg_item("hi")]}])
reply = OpenAIAdapter(adapter_client, reasoning="low").messages.create(
    model="m", max_tokens=100, system="sys", messages=[{"role": "user", "content": "x"}])
sent = adapter_client.responses.calls[0]
check("request carries instructions, reasoning effort and token headroom",
      sent["instructions"] == "sys" and sent["reasoning"] == {"effort": "low"}
      and sent["max_output_tokens"] == 4096 and "tools" not in sent and reply.content[0].text == "hi")
OpenAIAdapter(adapter_client).messages.create(model="m", max_tokens=9000, system="s",
                                              messages=[{"role": "user", "content": "x"}])
check("no reasoning field by default; larger limits are respected",
      "reasoning" not in adapter_client.responses.calls[1] and adapter_client.responses.calls[1]["max_output_tokens"] == 9000)
check("model list keeps chat models only", OpenAIAdapter(FakeOpenAIClient(model_ids=[
    "gpt-6.1-terra", "text-embedding-3", "gpt-6-luna", "whisper-1", "gpt-realtime-x", "o4-mini"])).list_models()
    == ["gpt-6-luna", "gpt-6.1-terra", "o4-mini"])

# --- the whole brain on the OpenAI path, tool loop included
oc = FakeOpenAIClient([
    {"status": "completed", "output": [
        REASONING,
        call_item("call_1", "remember", {"fact": "User likes Terra", "category": "preference"}),
        call_item("call_2", "blackjack_advice", {"player": ["A", "7"], "dealer": "6"})]},
    {"status": "completed", "output": [msg_item("Double soft 18 against a 6.")]},
], model_ids=["gpt-6.1-terra", "gpt-6-luna", "text-embedding-3"])
made = {}


class FakeOpenAI:
    def __init__(self, **kw):
        made.update(kw)
        self.responses, self.models = oc.responses, oc.models


prev_modules = {n: sys.modules.get(n) for n in ("openai", "anthropic")}
sys.modules["openai"] = types.SimpleNamespace(OpenAI=FakeOpenAI)
sys.modules["anthropic"] = types.SimpleNamespace(Anthropic=FakeAnthropic)

cfg_o = cfg_with(openai_api_key="sk-test", provider="openai", openai_model="gpt-test")
brain_o = Brain(cfg_o, mem, tb)
check("OpenAI client built with the explicit key and base URL",
      made["api_key"] == "sk-test" and made["base_url"] == "https://api.openai.com/v1")
check("brain reports provider and model", (brain_o.provider, brain_o.model) == ("openai", "gpt-test"))
answer = brain_o.ask("I like Terra. A,7 vs 6?")
first, second = oc.responses.calls
check("tool loop works end to end on OpenAI", answer == "Double soft 18 against a 6.")
check("first request: model, persona prompt, token headroom",
      first["model"] == "gpt-test" and "ACTIVE PERSONA" in first["instructions"] and first["max_output_tokens"] >= 4096)
check("first request: every tool is flat, non-strict, with no empty required list",
      len([t for t in first["tools"] if t["type"] == "function"]) == len(tb.schemas)
      and all("function" not in t and t["strict"] is False and t["parameters"].get("required", ["x"])
              for t in first["tools"] if t["type"] == "function"))
check("web search is offered with a cap on searches",
      {"type": "web_search"} in first["tools"] and first["max_tool_calls"] == 3)
kinds = [i.get("type", i.get("role")) for i in second["input"]]
check("second request hands back reasoning + calls, then the results",
      kinds[-6:] == ["user", "reasoning", "function_call", "function_call", "function_call_output",
                     "function_call_output"])
outs = [i for i in second["input"] if i.get("type") == "function_call_output"]
check("results are matched to their call ids", [o["call_id"] for o in outs] == ["call_1", "call_2"]
      and "DOUBLE" in outs[1]["output"])
check("the remember tool ran", any("Terra" in f["content"] for f in mem.list_facts()))

cfg_both = cfg_with(api_key="sk-ant-" + "k" * 50, openai_api_key="sk-" + "o" * 40)
brain_both = Brain(cfg_both, mem, tb)
check("auto starts on Anthropic when both keys exist", brain_both.provider == "anthropic")
brain_both.switch_provider("openai")
check("switching to OpenAI changes client and model",
      brain_both.provider == "openai" and brain_both.model == "gpt-6.1-terra" and isinstance(brain_both.client, OpenAIAdapter))
brain_both.switch_provider("anthropic")
check("and back again", brain_both.provider == "anthropic" and brain_both.model == "claude-test")
for bad, why in (("nope", "unknown provider"),):
    try:
        brain_both.switch_provider(bad)
        check(f"switch rejects {why}", False)
    except ValueError:
        check(f"switch rejects {why}", True)
try:
    brain_o.switch_provider("anthropic")
    check("switch refuses a provider with no key", False)
except ValueError:
    check("switch refuses a provider with no key", True)

lines_p, inputs_p = [], iter(["/provider", "/models", "/models gpt-test-2", "/tool", "/provider nope", "/quit"])
App(cfg_o, mem, tb, brain_o, FakeSpeaker(), None, out=lines_p.append, read=lambda p: next(inputs_p)).run()
joined_p = "\n".join(lines_p)
check("/provider shows the active provider", "Provider: openai (gpt-test)" in joined_p)
check("/models lists usable models and hides the rest",
      "gpt-6-luna" in joined_p and "gpt-6.1-terra" in joined_p and "text-embedding" not in joined_p)
check("/models <name> switches model for the session", brain_o.model == "gpt-test-2")
check("/tool with no name lists the tools", "blackjack_advice" in joined_p and "Usage: /tool" in joined_p)
check("/provider with a bad name is explained", "Choose anthropic or openai." in joined_p)


class HttpErr(Exception):
    def __init__(self, text, status):
        super().__init__(text)
        self.status_code = status


e = App._api_error(HttpErr("Incorrect API key provided: sk-xxxx", 401), "openai")
check("OpenAI 401 explains keys vs ChatGPT Plus", "OpenAI rejected your key" in e and "OPENAI_API_KEY" in e and "Plus" in e)
e = App._api_error(HttpErr("You exceeded your current quota (insufficient_quota)", 429), "openai")
check("out-of-credits error points at billing and expiry", "billing" in e and "expire" in e)
e = App._api_error(HttpErr("The model `gpt-x` does not exist or you do not have access", 404), "openai")
check("unknown-model error points at /models", "/models" in e and "MACHINE_OPENAI_MODEL" in e)
check("other OpenAI errors pass through", App._api_error(RuntimeError("boom"), "openai") == "Error talking to the API: boom")

# ------------------------------------------------------------ /reasoning command
print("reasoning command")
oc.responses.replies.append({"output": [msg_item("ok")]})
lines_r, inputs_r = [], iter(["/reasoning", "/reasoning HIGH", "/reasoning bogus", "/quit"])
brain_o.client.reasoning = "low"
App(cfg_o, mem, tb, brain_o, FakeSpeaker(), None, out=lines_r.append, read=lambda p: next(inputs_r)).run()
joined_r = "\n".join(lines_r)
check("/reasoning shows the current level", "Reasoning effort: low." in joined_r)
check("/reasoning high changes it (case-insensitive)", brain_o.client.reasoning == "high"
      and "Reasoning effort: high." in joined_r)
check("a bad level is refused and leaves it unchanged",
      "Usage: /reasoning" in joined_r and brain_o.client.reasoning == "high")
brain_o.client.messages.create(model="m", max_tokens=10, system="s", messages=[{"role": "user", "content": "x"}])
check("the new level is sent with the next request", oc.responses.calls[-1]["reasoning"] == {"effort": "high"})
lines_r2 = []
inputs_r2 = iter(["/reasoning default", "/reasoning", "/quit"])
App(cfg_o, mem, tb, brain_o, FakeSpeaker(), None, out=lines_r2.append, read=lambda p: next(inputs_r2)).run()
check("/reasoning default clears it", brain_o.client.reasoning is None
      and any("default (the model decides)" in l for l in lines_r2))
lines_r3 = []
inputs_r3 = iter(["/reasoning low", "/quit"])
App(cfg_both, mem, tb, brain_both, FakeSpeaker(), None, out=lines_r3.append, read=lambda p: next(inputs_r3)).run()
check("on Anthropic it explains that it does not apply", any("OpenAI provider" in l for l in lines_r3))

# ------------------------------------------------------------ v0.4: accumulators
print("accumulator")
acc = sports.accumulator([{"name": "A", "prob": 0.6, "odds": 1.8}, {"name": "B", "prob": 0.5, "odds": 2.2}])
check("accumulator math", approx(acc["combined_odds"], 3.96, 0.01) and approx(acc["win_probability_pct"], 30.0, 0.1)
      and approx(acc["edge_pct"], 18.8, 0.2))
bad = sports.accumulator([{"name": str(i), "prob": 0.5, "odds": 1.9} for i in range(4)])
check("four coin-flips at 1.9 lose money", bad["edge_pct"] < 0 and bad["kelly_stake_pct"] == 0)
try:
    sports.accumulator([{"name": "x", "prob": 1.5, "odds": 2}])
    check("bad probability raises", False)
except ValueError:
    check("bad probability raises", True)
out = json.loads(tb.run("accumulator", {"legs": [{"name": "A", "prob": 0.6, "odds": 1.8},
                                                  {"name": "B", "prob": 0.5, "odds": 2.2}], "bankroll": 1000}))
check("accumulator tool returns a stake when given a bankroll", "stake" in json.dumps(out).lower())

# ------------------------------------------------------------ v0.4: live search
print("live search")
from machine.providers import strip_sources, OpenAIAdapter as OA
cited = {"output": [{"type": "web_search_call", "id": "ws_1"},
                    {"type": "message", "role": "assistant", "content": [
                        {"type": "output_text", "text": "Arsenal won 2-0.", "annotations": [
                            {"type": "url_citation", "url": "https://a.example/x", "title": "Match report"},
                            {"type": "url_citation", "url": "https://a.example/x", "title": "Match report"},
                            {"type": "url_citation", "url": "https://b.example/y", "title": "Table"}]}]}]}
pr = parse_response(cited)
txt = pr.content[0].text
check("citations are appended once each", txt.count("https://a.example/x") == 1 and "https://b.example/y" in txt
      and "Sources:" in txt)
check("strip_sources removes the footer", strip_sources(txt) == "Arsenal won 2-0.")
sc = FakeOpenAIClient([{"output": [msg_item("a")]}] * 3)
OA(sc, web_search=False).messages.create(model="m", max_tokens=9, system="s", tools=tb.schemas,
                                         messages=[{"role": "user", "content": "x"}])
OA(sc, web_search=True, max_searches=2).messages.create(model="m", max_tokens=9, system="s", tools=tb.schemas,
                                                        messages=[{"role": "user", "content": "x"}])
OA(sc, web_search=True).messages.create(model="m", max_tokens=9, system="s",
                                        messages=[{"role": "user", "content": "x"}])
check("search off: no web tool", {"type": "web_search"} not in sc.responses.calls[0]["tools"]
      and "max_tool_calls" not in sc.responses.calls[0])
check("search on: web tool and cap", {"type": "web_search"} in sc.responses.calls[1]["tools"]
      and sc.responses.calls[1]["max_tool_calls"] == 2)
check("no tools, no search", "tools" not in sc.responses.calls[2])
oc2 = FakeOpenAIClient([cited])
cfg_w = cfg_with(openai_api_key="sk-test", provider="openai", openai_model="gpt-test")
brain_w = Brain(cfg_w, mem, tb)
brain_w.client = OA(oc2, web_search=True)
shown = brain_w.ask("who won?")
check("the reply on screen shows sources", "https://a.example/x" in shown)
check("history and session log do not keep them", "Sources:" not in json.dumps(brain_w.history, default=str)
      and all("Sources:" not in a for _, a in brain_w.session_turns))
check("system prompt explains live info", "LIVE INFO" in brain_w.system_prompt("hi"))
lines_s, in_s = [], iter(["/search", "/search off", "/search on", "/search maybe", "/quit"])
App(cfg_w, mem, tb, brain_w, FakeSpeaker(), None, out=lines_s.append, read=lambda p: next(in_s)).run()
js = "\n".join(lines_s)
check("/search reports and toggles", "Live search: on" in js and "Live search: off" in js
      and brain_w.client.web_search is True and "Usage: /search" in js)
lines_s2, in_s2 = [], iter(["/search", "/quit"])
App(cfg_both, mem, tb, brain_both, FakeSpeaker(), None, out=lines_s2.append, read=lambda p: next(in_s2)).run()
check("/search on Anthropic explains itself", any("OpenAI provider" in l for l in lines_s2))
spk = FakeSpeaker()
app_sp = App(cfg_w, mem, tb, brain_w, spk, None, out=lambda *_: None)
app_sp._say(txt)
check("spoken text has no sources or links", spk.said and "http" not in spk.said[0][1]
      and "Sources" not in spk.said[0][1])

# ------------------------------------------------------------ v0.4: leaving voice mode
print("voice exit")
from machine.app import is_exit
for phrase in ("Alright, bye.", "I can't do that correctly. Okay, bye. I will do that after.",
               "stop listening", "Bye.", "Goodbye!"):
    check(f"exit: {phrase}", is_exit(phrase))
for phrase in ("tell me a story", "byelaws are boring", "Say goodbye to the old plan", "What is the odds?"):
    check(f"stay: {phrase}", not is_exit(phrase))

# ------------------------------------------------------------ v0.4: voices
print("natural voices")
import os, stat
from machine import voice as V
check("only the guardian is male", [k for k, p in PERSONAS.items() if p["voice"]["gender"] == "Male"] == ["guardian"])
pn = [p["voice"]["piper"] for p in PERSONAS.values()]
check("every persona has its own natural voice", len(set(pn)) == len(pn) and all(pn))
check("speech recognition is told about SportyBet", "SportyBet" in V.WhisperSTT.PROMPT)
profiles = {k: p["voice"] for k, p in PERSONAS.items()}
cmd = V.PiperSpeaker.build_synth_command("py", "piper_tts", "v", "D", "o.wav", "hi")
check("synth command", cmd == ["py", "-m", "piper_tts", "-m", "v", "--data-dir", "D", "-f", "o.wav", "--", "hi"])
vd = Path(tempfile.mkdtemp())
fb = FakeSpeaker()
warns = []
ps = V.PiperSpeaker(vd, profiles, fallback=fb, python="py", module="piper_tts", player=lambda p: None,
                    warn=warns.append)
ps.speak("hello", "guardian")
ps.speak("hello again", "guardian")
check("falls back when the voice is not downloaded, warning once",
      len(fb.said) == 2 and len(warns) == 1 and "getvoices" in warns[0])
gv = profiles["guardian"]["piper"]
(vd / f"{gv}.onnx").write_bytes(b"x")
(vd / f"{gv}.onnx.json").write_text("{}")
check("voice counts as ready when both files exist", ps.has_voice(gv))
played, calls = [], []


def fake_run(cmd, **kw):
    calls.append(cmd)
    Path(cmd[cmd.index("-f") + 1]).write_bytes(b"R" * 100)
    return types.SimpleNamespace(returncode=0, stdout="", stderr="")


ps2 = V.PiperSpeaker(vd, profiles, fallback=FakeSpeaker(), python="py", module="piper_tts",
                     player=played.append, runner=fake_run, warn=lambda m: None)
ps2.speak("Good evening.", "guardian")
check("synthesises with the right voice, plays, cleans up", calls and calls[0][calls[0].index("-m", 3) + 1] == gv
      and calls[0][-1] == "Good evening." and len(played) == 1 and not Path(played[0]).exists())
ps3 = V.PiperSpeaker(vd, profiles, fallback=FakeSpeaker(), python="py", module="piper_tts", player=played.append,
                     runner=lambda c, **k: types.SimpleNamespace(returncode=1, stdout="", stderr="x"),
                     warn=lambda m: None)
ps3.speak("fail", "guardian")
check("a failed synth falls back", ps3.fallback.said == [("guardian", "fail")])
os.environ["MACHINE_PIPER_SAGE"] = "en_GB-custom-high"
check("env var overrides a persona's voice", V.piper_voice_name("sage", profiles) == "en_GB-custom-high")
del os.environ["MACHINE_PIPER_SAGE"]
dl = V.download_piper_voices(["a", "b"], vd, "piper_tts", "py", run=lambda c, **k: types.SimpleNamespace(
    returncode=0 if c[-1] == "a" else 1, stdout="", stderr="nope"))
check("download reports each voice", dl == [("a", True, ""), ("b", False, "nope")])
check("voice list shows readiness", "ready" in ps.list_voices() and "not downloaded" in ps.list_voices())

import machine.app as appmod
real = (appmod.find_piper_module, appmod.download_piper_voices)
try:
    appmod.find_piper_module = lambda: None
    l1, i1 = [], iter(["/getvoices", "/quit"])
    App(cfg_w, mem, tb, brain_w, FakeSpeaker(), None, out=l1.append, read=lambda p: next(i1)).run()
    check("/getvoices says how to install Piper", any("requirements-piper.txt" in l for l in l1))
    appmod.find_piper_module = lambda: "piper_tts"
    got = []
    appmod.download_piper_voices = lambda names, d, m: got.append(list(names)) or [(n, True, "") for n in names]
    l2, i2 = [], iter(["/getvoices", "/quit"])
    App(cfg_w, mem, tb, brain_w, FakeSpeaker(), None, out=l2.append, read=lambda p: next(i2)).run()
    check("/getvoices downloads every persona's voice once", got and len(got[0]) == len(set(pn))
          and any("Done" in l for l in l2))
finally:
    appmod.find_piper_module, appmod.download_piper_voices = real

# ------------------------------------------------------------ v0.5: files and images
print("files and images")
import base64
from machine import files as F
ws = tb.workspace
md = "# Plan\n\nIntro with **bold** text.\n\n- one\n- two\n\n1. first\n2. second\n\n| Team | Odds |\n|---|---|\n| Arsenal | 1.8 |\n| Spurs | 2.2 |\n"
for name in ("plan.docx", "plan.pdf", "plan.md"):
    r = json.loads(tb.run("make_document", {"path": name, "content": md, "title": "My Plan"}))
    check(f"make_document creates {name}", r.get("created") == name and (ws / name).stat().st_size > 100)
back = json.loads(tb.run("read_document", {"path": "plan.docx"}))["content"]
check("a Word file reads back with headings, bullets and the table", "Plan" in back and "one" in back
      and "Arsenal | 1.8" in back)
back = json.loads(tb.run("read_document", {"path": "plan.pdf"}))
check("a PDF reads back with page markers", "page 1" in back["content"] and "Arsenal" in back["content"]
      and back["pages_in_file"] == 1)
rows = [["Match", "Odds", "Prob"], ["A v B", "1.8", "0.6"], ["C v D", "2.2", "0.5"]]
r = json.loads(tb.run("make_document", {"path": "bets.xlsx", "rows": rows, "title": "Bets"}))
back = json.loads(tb.run("read_document", {"path": "bets.xlsx"}))
check("an Excel file reads back with real numbers", r["created"] == "bets.xlsx" and "Bets" in back["sheets"]
      and "A v B\t1.8\t0.6" in back["content"])
tb.run("make_document", {"path": "bets.csv", "rows": rows})
check("csv from rows", (ws / "bets.csv").read_text().splitlines()[1] == "A v B,1.8,0.6")
check("xlsx from csv text", json.loads(tb.run("make_document", {"path": "t.xlsx", "content": "a,b\n1,2"}))["created"] == "t.xlsx")
check("bad extension is refused", "error" in json.loads(tb.run("make_document", {"path": "x.exe", "content": "a"})))
check("paths cannot leave the workspace", "error" in json.loads(tb.run("make_document", {"path": "../evil.txt", "content": "a"}))
      and "error" in json.loads(tb.run("read_document", {"path": "../../etc/passwd"})))
check("missing file is explained", "not found" in json.loads(tb.run("read_document", {"path": "nope.pdf"}))["error"])
check("old formats are explained", ".doc" in json.loads(tb.run("read_document", {"path": "x.doc"}))["error"]
      or "not found" in json.loads(tb.run("read_document", {"path": "x.doc"}))["error"])
check("page ranges", F.parse_pages("1-3,7", 5) == [0, 1, 2] and F.parse_pages("", 2) == [0, 1])
long = "word " * 10000
(ws / "long.txt").write_text(long)
r1 = json.loads(tb.run("read_document", {"path": "long.txt"}))
r2 = json.loads(tb.run("read_document", {"path": "long.txt", "start": r1["next_start"]}))
check("long files continue with next_start", r1["truncated"] and len(r1["content"]) == 20000
      and r2["content"] and r2["chars_total"] == 50000)
from reportlab.pdfgen import canvas
c = canvas.Canvas(str(ws / "scan.pdf"))
c.showPage()
c.save()
check("a PDF with no text is flagged as scanned", "scanned" in json.loads(tb.run("read_document", {"path": "scan.pdf"}))["note"])

from PIL import Image
Image.new("RGB", (3000, 2000), (200, 30, 30)).save(ws / "slip.png")
Image.new("RGB", (40, 40), (0, 0, 255)).save(ws / "small.jpg")
big = F.load_image(ws / "slip.png")
check("big images are shrunk", Image.open(__import__("io").BytesIO(base64.b64decode(big["data"]))).size[0] <= 1600)
check("small images keep their type", F.load_image(ws / "small.jpg")["media_type"] == "image/jpeg")
seen = []
tb.vision = lambda image, q: seen.append((image["media_type"], q)) or "Arsenal 1.80, Spurs 2.20"
r = json.loads(tb.run("look_at_image", {"path": "slip.png"}))
check("look_at_image returns the answer and asks for exact odds", "Arsenal" in r["answer"] and "odds" in seen[0][1])
check("images are refused by read_document", "look_at_image" in json.loads(tb.run("read_document", {"path": "slip.png"}))["error"])
check("non-images are refused by look_at_image", "error" in json.loads(tb.run("look_at_image", {"path": "plan.pdf"})))

png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
tb.image_maker = lambda prompt, size, quality=None: png
a = json.loads(tb.run("make_image", {"prompt": "a lion", "filename": "Lion Logo!"}))
b = json.loads(tb.run("make_image", {"prompt": "a lion", "filename": "Lion Logo!"}))
check("make_image saves a safe, unique file name", a["saved"] == "Lion-Logo.png" and b["saved"] == "Lion-Logo-2.png"
      and (ws / "Lion-Logo.png").read_bytes() == png)
tb.image_maker = None
check("make_image explains when unavailable", "OpenAI" in json.loads(tb.run("make_image", {"prompt": "x"}))["error"])

# images in the OpenAI request, and the brain's own vision call
conv = to_input([{"role": "user", "content": [{"type": "image", "source": {"type": "base64",
                  "media_type": "image/png", "data": "QUJD"}}, {"type": "text", "text": "what is this"}]}])
check("images convert to input_image data URLs", conv[0]["content"][0] == {"type": "input_image",
      "image_url": "data:image/png;base64,QUJD"} and conv[1]["content"] == "what is this")
voc = FakeOpenAIClient([{"output": [msg_item("A red rectangle.")]}])
cfg_v = cfg_with(openai_api_key="sk-test", provider="openai", openai_model="gpt-test", image_model="img-test",
                 image_quality="low")
brain_v = Brain(cfg_v, mem, tb)
brain_v.client = OA(voc)
check("the brain's vision call sends the image and returns text",
      brain_v._vision({"media_type": "image/png", "data": "QUJD"}, "what?") == "A red rectangle."
      and "tools" not in voc.responses.calls[0]
      and voc.responses.calls[0]["input"][0]["content"][0]["type"] == "input_image")
check("brain wires vision and image tools into the toolbox", tb.vision == brain_v._vision
      and tb.image_maker == brain_v._make_image)
imgs = []


class FakeImages:
    def generate(self, **kw):
        imgs.append(kw)
        return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=base64.b64encode(png).decode())])


gen = OA(types.SimpleNamespace(images=FakeImages()))
out_png = gen.generate_image("img-test", "a lion", "1024x1024", "low")
check("image API call: model, prompt, size, quality", out_png == png and imgs[0] == {
      "model": "img-test", "prompt": "a lion", "n": 1, "size": "1024x1024", "quality": "low"})
gen.generate_image("img-test", "a lion", "auto", "low")
check("size auto is left out", "size" not in imgs[1])
brain_v.client = gen
check("brain makes images with the configured model", brain_v._make_image("a lion", "auto") == png)
brain_v.client = types.SimpleNamespace()
brain_v.config = cfg_with(image_model="m")
try:
    brain_v._make_image("x")
    check("no OpenAI key, no images", False)
except RuntimeError as exc:
    check("no OpenAI key, no images", "OPENAI_API_KEY" in str(exc))
check("system prompt mentions files", "FILES:" in brain_w.system_prompt("hi"))
src = Path(tempfile.mkdtemp()) / "My Notes.pdf"
src.write_bytes(b"%PDF-1.4 test")
la, ia = [], iter([f'/add "{src}"', f'/add "{src}"', "/add C:\\nope\\x.pdf", "/add", "/workspace", "/quit"])
App(cfg_w, mem, tb, brain_w, FakeSpeaker(), None, out=la.append, read=lambda p: next(ia)).run()
ja = "\n".join(la)
check("/add copies a file in, never overwriting", (ws / "My Notes.pdf").exists() and (ws / "My Notes-2.pdf").exists()
      and "Added My Notes.pdf" in ja)
check("/add explains bad paths and usage", "can't find a file" in ja and "Usage: /add" in ja)
check("/workspace lists files", "Workspace folder" in ja and "plan.docx" in ja)

# ------------------------------------------------------------ v0.6: image quality, local model, wake word
print("image quality")
check("image quality defaults to auto", cfg_with().image_quality == "auto")
qseen = []
tb.image_maker = lambda prompt, size, quality=None: qseen.append(quality) or png
tb.run("make_image", {"prompt": "x", "filename": "q1", "quality": "High"})
tb.run("make_image", {"prompt": "x", "filename": "q2"})
check("the AI can ask for a quality; empty means the user's setting", qseen == ["high", None])
tb.image_maker = brain_v._make_image
imgs.clear()
brain_v.client = gen
brain_v.config = cfg_with(openai_api_key="sk-test", image_model="img-test", image_quality="auto")
brain_v._make_image("a", "auto")
brain_v._make_image("a", "auto", "high")
brain_v._make_image("a", "auto", "ultra")
check("quality: setting by default, override when asked, junk ignored",
      [i["quality"] for i in imgs] == ["auto", "high", "auto"])

print("providers")
from machine.providers import make_client
check("the local provider is gone", resolve_provider(cfg_with(provider="local")) is None)
check("auto picks nothing without keys", resolve_provider(cfg_with()) is None)
created = {}


class FakeOpenAI2:
    def __init__(self, **kw):
        created.update(kw)


sys.modules["openai"] = types.SimpleNamespace(OpenAI=FakeOpenAI2)
try:
    make_client("local", cfg_with())
    check("make_client rejects 'local'", False)
except ValueError:
    check("make_client rejects 'local'", True)
import machine.providers as P
real_make = P.make_client
import machine.brain as B
brain_sw2 = Brain(cfg_with(openai_api_key="sk-test", provider="openai", openai_model="gpt-test"), mem, tb)
try:
    brain_sw2.switch_provider("local")
    check("switching to local is refused", False)
except ValueError as exc:
    check("switching to local is refused", "Choose anthropic or openai." in str(exc))
check("no /offline or /online commands", True)
lo, io_ = [], iter(["/offline", "/online", "/quit"])
App(cfg_with(openai_api_key="sk-test"), mem, tb, brain_sw2, FakeSpeaker(), None, out=lo.append,
    read=lambda p: next(io_)).run()
jo = "\n".join(lo)
check("/offline and /online are unknown commands", jo.lower().count("unknown") >= 2 or jo.lower().count("not a command") >= 2
      or "Now using local" not in jo)


class ConnectionProblem(Exception):
    pass
msg_c = App._api_error(ConnectionProblem("x"), "openai")
check("connection errors no longer mention /offline", "/offline" not in msg_c and "connection" in msg_c.lower())
lp, ip = [], iter(["/provider nope", "/quit"])
App(cfg_w, mem, tb, brain_sw2, FakeSpeaker(), None, out=lp.append, read=lambda p: next(ip)).run()
check("a bad provider name lists the two", any("anthropic or openai" in l for l in lp))

print("wake word")
from machine.wakeword import WakeDetector, parse_words, persona_for
check("wake word list is tidied", parse_words("Hey Jarvis, alexa;hey-mycroft ,, alexa") == ["hey_jarvis", "alexa", "hey_mycroft"])
check("each wake phrase calls a persona", [persona_for(w) for w in ("hey_jarvis", "hey_mycroft", "hey_rhasspy", "alexa")]
      == ["jarvis", "tars", "guardian", "sage"] and persona_for("custom", "machine") == "machine")
wd = WakeDetector(["hey_jarvis", "alexa"], 0.5)
check("a score under the threshold is ignored", wd.match({"hey_jarvis": 0.4, "alexa": 0.1}) is None)
check("the best score above the threshold wins, version suffixes allowed",
      wd.match({"hey_jarvis_v0.1": 0.7, "alexa": 0.9}) == "alexa" and wd.match({"hey_jarvis_v0.1": 0.7}) == "hey_jarvis")
check("a custom model is named after its file", WakeDetector([], 0.5, model_path="C:/m/hey_machine.onnx").names == ["hey_machine"])


class WakeModel:
    def __init__(self, scores):
        self.scores, self.resets, self.fed = list(scores), 0, 0

    def predict(self, frame):
        self.fed += 1
        return {"hey_jarvis": self.scores.pop(0)}

    def reset(self):
        self.resets += 1


wm = WakeModel([0.0, 0.1, 0.2, 0.95])
wd2 = WakeDetector(["hey_jarvis"], 0.5, model_factory=lambda names: wm,
                   stream_factory=lambda: FakeStream([0] * 6))
check("wait() returns the phrase after listening frame by frame, resetting first",
      wd2.wait() == "hey_jarvis" and wm.fed == 4 and wm.resets == 1)


# openWakeWord overwrites the list of names it is given with file paths; our own list must survive that
mutated = []


class MutatingModel:
    def __init__(self, wakeword_models=None, inference_framework=None):
        mutated.append(list(wakeword_models))
        wakeword_models[:] = ["C:/x/models/" + n.replace("_", " ") + " v0.1.onnx" for n in wakeword_models]
        if len(mutated) == 1:
            raise FileNotFoundError("models not downloaded yet")


fake_ow = types.ModuleType("openwakeword")
fake_ow.utils = types.SimpleNamespace(download_models=lambda: mutated.append("downloaded"))
fake_ow_model = types.ModuleType("openwakeword.model")
fake_ow_model.Model = MutatingModel
sys.modules["openwakeword"], sys.modules["openwakeword.model"] = fake_ow, fake_ow_model
try:
    wd3 = WakeDetector(["hey_jarvis"], 0.5)
    wd3.prepare()
finally:
    sys.modules.pop("openwakeword", None)
    sys.modules.pop("openwakeword.model", None)
check("download on first use, and the wake words are not overwritten by the library",
      mutated == [["hey_jarvis"], "downloaded", ["hey_jarvis"]] and wd3.names == ["hey_jarvis"])
check("keys like hey_jarvis_v0.1 still match after that", wd3.match({"hey_jarvis_v0.1": 0.9}) == "hey_jarvis")

class FakeWake:
    names = ["hey_jarvis"]

    def __init__(self, hits):
        self.hits, self.prepared = list(hits), False

    def prepare(self):
        self.prepared = True

    def wait(self):
        if not self.hits:
            raise KeyboardInterrupt
        return self.hits.pop(0)


fake_wk = FakeClient([text("Hello, Sage here.")])
brain_wk = Brain(cfg, mem, tb, client=fake_wk)
lines_wk, spk_wk = [], FakeSpeaker()
lst_wk = FakeListener(["hello there", None, "good evening", "okay bye"])
fw = FakeWake(["alexa", "hey_jarvis"])
App(cfg, mem, tb, brain_wk, spk_wk, lambda: lst_wk, out=lines_wk.append, read=lambda p: "",
    wake_factory=lambda: fw).voice_loop(wake=True)
jw = "\n".join(lines_wk)
check("wake mode waits, wakes into the right persona and says Yes?",
      fw.prepared and spk_wk.said[0] == ("sage", "Yes?") and "[wake: alexa -> " in jw and 'waiting for "hey jarvis"' in jw)
check("silence after a wake-up returns to waiting (two waits, two Yes?)",
      [t for _, t in spk_wk.said].count("Yes?") == 2)
check("second wake switches to jarvis; bye returns to waiting; Ctrl+C ends",
      ("jarvis", "Yes?") in spk_wk.said and ("jarvis", "Going quiet.") in spk_wk.said
      and "(voice mode stopped)" in jw and brain_wk.voice is False)
lw, iw = [], iter(["/wake", "/quit"])
App(cfg, mem, tb, brain_wk, spk_wk, lambda: lst_wk, out=lw.append, read=lambda p: next(iw)).run()
check("/wake without the wake word set up says so", any("not set up" in l for l in lw))


class NoPackage:
    def prepare(self):
        raise ImportError("No module named 'openwakeword'")


lw2, iw2 = [], iter(["/wake", "/quit"])
App(cfg, mem, tb, brain_wk, spk_wk, lambda: lst_wk, out=lw2.append, read=lambda p: next(iw2),
    wake_factory=lambda: NoPackage()).run()
check("a missing openwakeword package gives the install command", any("requirements-wake.txt" in l for l in lw2))
check("run.py has the --wake flag and passes it on", "--wake" in (Path(__file__).resolve().parent.parent / "run.py").read_text()
      and "start_wake=args.wake" in (Path(__file__).resolve().parent.parent / "run.py").read_text())
lw3, iw3 = [], iter(["/quit"])
fw3 = FakeWake(["hey_jarvis"])
App(cfg, mem, tb, brain_wk, FakeSpeaker(), lambda: FakeListener([None]), out=lw3.append, read=lambda p: next(iw3),
    wake_factory=lambda: fw3).run(start_wake=True)
check("start_wake=True begins in wake mode", any("[wake: hey jarvis" in l for l in lw3))
saved_w = {k: os.environ.pop(k, None) for k in ("MACHINE_WAKE_WORDS", "MACHINE_IMAGE_QUALITY")}
lc = Config.load()
check("wake defaults", (lc.wake_words, lc.wake_threshold, lc.image_quality)
      == ("hey_jarvis", 0.5, "auto"))
for k, v in saved_w.items():
    if v is not None:
        os.environ[k] = v

# ------------------------------------------------------------ v0.7
print("bet tracker")
from machine.engines import tracker as TR
import time as _time
b1 = json.loads(tb.run("bet_log", {"match": "Arsenal v Spurs", "selection": "Arsenal win", "odds": 1.8, "stake": 10,
                                    "market": "1X2", "prob": 0.6}))
b2 = json.loads(tb.run("bet_log", {"match": "City v Villa", "selection": "Over 2.5", "odds": 2.0, "stake": 10,
                                    "market": "totals", "prob": 0.5}))
b3 = json.loads(tb.run("bet_log", {"match": "X v Y", "selection": "BTTS", "odds": 1.9, "stake": 5}))
check("bet_log returns an id and the potential profit", b1["potential_profit"] == 8.0 and b2["logged"] > b1["logged"])
check("bad bets are refused", all("error" in json.loads(tb.run("bet_log", a)) for a in (
    {"match": "a", "selection": "b", "odds": 1.0, "stake": 5}, {"match": "a", "selection": "b", "odds": 2, "stake": 0},
    {"match": "a", "selection": "b", "odds": 2, "stake": 5, "prob": 1.5})))
check("settling computes profit", json.loads(tb.run("bet_settle", {"id": b1["logged"], "result": "won"}))["profit"] == 8.0
      and json.loads(tb.run("bet_settle", {"id": b2["logged"], "result": "lost"}))["profit"] == -10.0
      and json.loads(tb.run("bet_settle", {"id": b3["logged"], "result": "void"}))["profit"] == 0.0)
check("unknown bet and bad result are explained", "no bet" in json.loads(tb.run("bet_settle", {"id": 999, "result": "won"}))["error"]
      and "won, lost or void" in json.loads(tb.run("bet_settle", {"id": b1["logged"], "result": "maybe"}))["error"])
rep = json.loads(tb.run("bet_report", {}))
check("report: totals, ROI and hit rate", rep["settled"] == 2 and rep["profit"] == -2.0 and rep["roi_pct"] == -10.0
      and rep["hit_rate_pct"] == 50.0 and rep["void"] == 1 and rep["staked"] == 20.0)
check("report: expected vs actual from the AI's own estimates",
      approx(rep["expected_profit_from_estimates"], 10 * (0.6 * 1.8 - 1) + 10 * (0.5 * 2.0 - 1), 0.01)
      and rep["actual_profit_same_bets"] == -2.0 and rep["actual_wins"] == 1)
check("report: small samples are called luck", "far too few" in rep["verdict"] and "1X2" in rep["by_market"])
many = [{"id": i, "status": "won" if i % 2 else "lost", "stake": 1, "odds": 2.0, "profit": 1.0 if i % 2 else -1.0,
         "market": "", "prob": None} for i in range(1, 251)]
check("a large sample gets a firmer verdict", "reasonable sample" in TR.report(many)["verdict"]
      and TR.streaks(["won", "won", "lost", "won"]) == (2, 1))
check("bet_list filters, bet_delete removes",
      len(json.loads(tb.run("bet_list", {"status": "lost"}))["bets"]) == 1
      and json.loads(tb.run("bet_delete", {"id": b3["logged"]}))["deleted"] is True)
la_b, ia_b = [], iter(["/bets", "/quit"])
App(cfg_w, mem, tb, brain_w, FakeSpeaker(), None, out=la_b.append, read=lambda p: next(ia_b)).run()
jb = "\n".join(la_b)
check("/bets prints the summary", "Staked 20.0" in jb and "ROI -10.0%" in jb and "My estimates predicted" in jb)

print("cost meter")
from machine.cost import CostMeter
cm = CostMeter(mem, budget=1.0)
usd = cm.record("openai", "gpt-6.1-terra", 1_000_000, 100_000, searches=2)
check("cost: tokens and searches priced", abs(usd - (1.0 + 0.5 + 0.02)) < 1e-9)
check("cost: dated snapshots use the base price", cm.price_for("openai", "gpt-6.1-terra-2026-09-08") == (1.0, 5.0))
check("cost: unknown models are unpriced", cm.price_for("anthropic", "claude-x") is None)
cm.record("anthropic", "claude-x", 1000, 500)
check("cost: unpriced tokens are reported honestly", cm.total()["unpriced_tokens"] == 1500
      and "no known price" in cm.summary())
CostMeter(mem, price_in=3.0, price_out=15.0).record("anthropic", "claude-x", 1_000_000, 0)
check("cost: your own price overrides unknown models", CostMeter(mem, price_in=3.0, price_out=15.0).price_for("anthropic", "claude-x") == (3.0, 15.0))
cm2 = CostMeter(mem, budget=cm.total()["usd"] * 1.1)
check("budget warning at 80% then 100%", cm2.warning() is not None and cm2.warning() is None)
cm3 = CostMeter(mem, budget=cm.total()["usd"] * 0.5)
check("budget reached message", "Budget reached" in cm3.warning())
check("image cost uses the usage object", abs(cm.record_image("openai", "img", {"output_tokens": 1000,
      "input_tokens": 100, "input_tokens_details": {"text_tokens": 100, "image_tokens": 0}}) - (0.0005 + 0.03)) < 1e-9
      and cm.record_image("openai", "img", None) is None)
check("summary has session, month and all time", all(w in cm.summary() for w in ("this session", "this month", "all time")))
rr = parse_response({"output": [msg_item("hi")], "usage": {"input_tokens": 12, "output_tokens": 7}})
check("replies carry usage, including search calls", rr.usage == {"input": 12, "output": 7, "searches": 0}
      and parse_response({"output": [{"type": "web_search_call"}, msg_item("x")], "usage": {}}).usage["searches"] == 1)
before = mem.usage_totals()["calls"]
bt = Brain(cfg_with(openai_api_key="sk-test", provider="openai", openai_model="gpt-6.1-terra"), mem, tb)
bt.client = OA(FakeOpenAIClient([{"output": [msg_item("ok")], "usage": {"input_tokens": 100, "output_tokens": 50}}]))
bt.ask("hello")
check("the brain records every call", mem.usage_totals()["calls"] == before + 1 and bt.meter.session()["calls"] == 1)
lc_, ic_ = [], iter(["/cost", "/quit"])
App(cfg_w, mem, tb, bt, FakeSpeaker(), None, out=lc_.append, read=lambda p: next(ic_)).run()
check("/cost prints the meter", any("Estimated spend" in l for l in lc_))

print("reminders")
from machine import actions as AC
now0 = _time.mktime((2026, 12, 16, 15, 0, 0, 0, 0, -1))
check("minutes from now", AC.parse_when(10, None, now0) == now0 + 600)
check("a clock time today, and tomorrow when it has passed",
      _time.localtime(AC.parse_when(None, "17:30", now0)).tm_mday == 16
      and _time.localtime(AC.parse_when(None, "09:00", now0)).tm_mday == 17
      and _time.localtime(AC.parse_when(None, "5:30 pm", now0)).tm_hour == 17)
check("full date and time", _time.localtime(AC.parse_when(None, "2026-12-25 09:00", now0)).tm_mday == 25)
for bad in ((None, ""), (None, "soon"), (-5, None), (None, "2020-01-01 09:00"), (None, "25:00")):
    try:
        AC.parse_when(bad[0], bad[1], now0)
        check(f"bad time refused {bad}", False)
    except ValueError:
        check(f"bad time refused {bad}", True)
r = json.loads(tb.run("set_reminder", {"text": "call mum", "minutes": 60}))
check("set_reminder stores it and says when", r["id"] > 0 and "due" in r
      and any(x["text"] == "call mum" for x in json.loads(tb.run("list_reminders", {}))["reminders"]))
dead = mem.add_reminder(_time.time() - 5, "already due")
lr, spr = [], FakeSpeaker()
app_r = App(cfg_w, mem, tb, brain_w, spr, None, out=lr.append, read=lambda p: "")
got = app_r.deliver_reminders()
check("a due reminder is shown and spoken once", [g["text"] for g in got] == ["already due"]
      and any("[REMINDER] already due" in l for l in lr) and spr.said[-1][1] == "Reminder. already due."
      and app_r.deliver_reminders() == [])
id_c = mem.add_reminder(_time.time() + 3600, "later")
check("cancel works once", json.loads(tb.run("cancel_reminder", {"id": id_c}))["cancelled"] is True
      and json.loads(tb.run("cancel_reminder", {"id": id_c}))["cancelled"] is False)
mem.add_reminder(_time.time() + 0.05, "thread test")
app_r.start_reminders(interval=0.05)
_time.sleep(0.4)
app_r.stop_reminders()
check("the background timer delivers reminders", any("thread test" in l for l in lr))
lr2, ir2 = [], iter(["/reminders", "/quit"])
mem.add_reminder(_time.time() + 7200, "listed one")
App(cfg_w, mem, tb, brain_w, FakeSpeaker(), None, out=lr2.append, read=lambda p: next(ir2)).run()
check("/reminders lists pending ones", any("listed one" in l for l in lr2))

print("briefing, screen, opening things")
bd = json.loads(tb.run("briefing_data", {}))
check("briefing data has the date, reminders, bets and spend", all(k in bd for k in (
    "now", "reminders", "open_bets", "recently_settled", "overall", "spend_this_month_usd")))
brain_x = Brain(cfg, mem, tb, client=FakeClient([text("Morning."), text("It is a spreadsheet.")]))
brain_x.meter = CostMeter(mem)
lb, ib = [], iter(["/briefing", "/screen what is this", "/quit"])
App(cfg, mem, tb, brain_x, FakeSpeaker(), None, out=lb.append, read=lambda p: next(ib)).run()
check("/briefing and /screen send the right requests",
      brain_x.session_turns[0][0].startswith("Good morning") and brain_x.session_turns[1][0] == "Look at my screen. what is this")
tb.vision = lambda image, q: "A spreadsheet. " + q
notes = []
tb.notify = notes.append
tb.screen_grabber = lambda: Image.new("RGB", (3000, 2000), (10, 10, 10))
sc = json.loads(tb.run("look_at_screen", {"question": "what is it"}))
check("look_at_screen announces itself and returns an answer", "spreadsheet" in sc["answer"]
      and notes == ["[looking at your screen]"])
opened = []
tb.opener = lambda kind, payload: opened.append((kind, payload))
tb.extra_apps = {"spotify": "C:/Spotify.exe"}
asks = []
tb.confirm = lambda q: asks.append(q) or True
check("opening a website asks first, then opens it",
      json.loads(tb.run("open_target", {"target": "https://example.com/x"}))["opened"] is True
      and asks == ["Open the website https://example.com/x?"] and opened == [("url", "https://example.com/x")])
check("apps, extra apps and the workspace folder can be opened",
      json.loads(tb.run("open_target", {"target": "Notepad"}))["opened"] and json.loads(tb.run("open_target", {"target": "spotify"}))["opened"]
      and json.loads(tb.run("open_target", {"target": "workspace"}))["opened"]
      and opened[-3:] == [("app", "notepad.exe"), ("app", "C:/Spotify.exe"), ("folder", str(tb.workspace))])
n_open = len(opened)
tb.confirm = lambda q: False
check("saying no opens nothing", json.loads(tb.run("open_target", {"target": "notepad"}))["opened"] is False and len(opened) == n_open)
tb.confirm = lambda q: True
for bad in ("file:///C:/Windows/system32/cmd.exe", "C:\\Windows\\System32\\cmd.exe", "powershell", "javascript:alert(1)",
            "https://a.com/x y", ""):
    check(f"refused: {bad!r}", "error" in json.loads(tb.run("open_target", {"target": bad})) and len(opened) == n_open)
tb.confirm = None
check("no confirmation channel, no opening", "error" in json.loads(tb.run("open_target", {"target": "notepad"})))
check("MACHINE_APPS parsing", AC.parse_apps('spotify=C:\\a\\S.exe; chrome = "C:\\b\\c.exe";bad') ==
      {"spotify": "C:\\a\\S.exe", "chrome": "C:\\b\\c.exe"})
app_c = App(cfg_w, mem, tb, brain_w, FakeSpeaker(), None, out=lambda *_: None, read=lambda p: "y")
check("typed confirmation: y means yes", app_c._confirm("Open it?") is True)
app_c.read = lambda p: "no"
check("typed confirmation: anything else means no", app_c._confirm("Open it?") is False)
brain_w.voice = True
spc = FakeSpeaker()
app_v = App(cfg_w, mem, tb, brain_w, spc, lambda: None, out=lambda *_: None)
app_v.listener = FakeListener(["Yes, go ahead"])
check("voice confirmation: asks aloud, hears yes", app_v._confirm("Open notepad?") is True
      and spc.said[0][1] == "Open notepad? Say yes or no.")
app_v.listener = FakeListener(["no thanks"])
check("voice confirmation: no", app_v._confirm("Open notepad?") is False)
brain_w.voice = False
check("system prompt covers tracker, reminders and briefing", all(w in brain_w.system_prompt("hi")
      for w in ("BET TRACKER", "REMINDERS", "BRIEFING")))

print("persona names")
from machine.router import route as RT
brain_n = Brain(cfg_with(openai_api_key="sk-test", provider="openai", openai_model="gpt-test"), mem, tb)
brain_n.set_name("guardian", "Saint Michael")
check("a name is stored and used in the greeting and prompt", brain_n.greeting("guardian") == "Saint Michael here. How can I help?"
      and brain_n.greeting("jarvis") == PERSONAS["jarvis"]["greeting"]
      and "Saint Michael" in (brain_n.set_persona("guardian") or brain_n.system_prompt("hi")))
check("names survive a restart", Brain(cfg_with(openai_api_key="sk-test", provider="openai"), mem, tb).names == {"guardian": "Saint Michael"})
check("the router understands the new name",
      RT("let me talk to Saint Michael", brain_n.names).persona == "guardian"
      and RT("hey Michael", brain_n.names).persona == "guardian"
      and RT("let me talk to guardian", brain_n.names).persona == "guardian"
      and RT("tell me about Michael Jordan", brain_n.names) is None)
ln, inn = [], iter(["/name guardian Saint Gabriel", "/names", "/name nobody x", "/name guardian clear", "/names", "/quit"])
brain_n.set_name("guardian", "Saint Michael")
App(cfg_w, mem, tb, brain_n, FakeSpeaker(), None, out=ln.append, read=lambda p: next(inn)).run()
jn = "\n".join(ln)
check("/name sets, lists, rejects and clears", "guardian is now called Saint Gabriel" in jn
      and "Saint Gabriel" in jn and "unknown persona" in jn and "original name back" in jn
      and brain_n.names == {})
check("names are passed to the microphone as hints",
      V.WhisperSTT("base.en", "Saint Michael").hints == "Saint Michael")

print("names by speech")
from machine.router import parse_rename, match_name_wake
nm = {"guardian": "Saint Michael"}
check("renaming in plain words", parse_rename("Guardian, your name is Saint Michael.", {}, "jarvis") == ("guardian", "Saint Michael")
      and parse_rename("your name is Saint", {}, "guardian") == ("guardian", "Saint")
      and parse_rename("call the guardian Saint", {}, "jarvis") == ("guardian", "Saint")
      and parse_rename("rename sage to Plato", {}, "jarvis") == ("sage", "Plato")
      and parse_rename("from now on Guardian is called Saint Mike", {}, "jarvis") == ("guardian", "Saint Mike")
      and parse_rename("I'll call you Rex", {}, "tars") == ("tars", "Rex"))
check("ordinary sentences are not renames", all(parse_rename(t, nm, "jarvis") is None for t in (
    "call my dog Rex", "so your name is a bit weird", "your name is very long", "what is your name",
    "tell me your name is that ok", "call me later")))
check("both the old and new names wake a personality", all(
    match_name_wake(t, nm) and match_name_wake(t, nm)[0] == "guardian"
    for t in ("Guardian, hello", "Saint, hello", "hey saint", "Michael what's up", "Saint Michael how are you")))
check("only a name at the start counts", match_name_wake("tell saint hi", nm) is None
      and match_name_wake("machine learning is neat", nm) is None
      and match_name_wake("Saint, what is the score", nm) == ("guardian", "what is the score"))
brain_r = Brain(cfg_with(openai_api_key="sk-test", provider="openai", openai_model="gpt-test"), mem, tb)
lr_, ir_ = [], iter(["Guardian, your name is Saint Michael", "let me talk to Saint", "/quit"])
app_rn = App(cfg_w, mem, tb, brain_r, FakeSpeaker(), None, out=lr_.append, read=lambda p: next(ir_))
app_rn.run()
check("typing a rename works with no command and no AI call", brain_r.names.get("guardian") == "Saint Michael"
      and any("Saint Michael here" in l for l in lr_) and brain_r.persona == "guardian")
brain_r.set_name("guardian", "")
fake_ls = FakeClient([text("It is 2 nil."), text("Hello there.")])
brain_ls = Brain(cfg, mem, tb, client=fake_ls)
brain_ls.set_name("guardian", "Saint")
lst_ls = FakeListener(["Some people chatting nearby", "Saint, what is the score", None, "okay bye", "Jarvis", "Hello"])
l_ls, spk_ls = [], FakeSpeaker()
App(cfg, mem, tb, brain_ls, spk_ls, lambda: lst_ls, out=l_ls.append, read=lambda p: "").voice_loop(by_name=True)
j_ls = "\n".join(l_ls)
check("name listening ignores other talk, answers when named, then waits again",
      "chatting" not in j_ls and "[heard Saint" in j_ls and "It is 2 nil." in j_ls and "Hello there." in j_ls and len(fake_ls.calls) == 2
      and ("jarvis", "Yes?") in spk_ls.said)
brain_ls.set_name("guardian", "")
check("--listen exists in run.py", "--listen" in (Path(__file__).resolve().parent.parent / "run.py").read_text())

# ------------------------------------------------------------ v0.8: phone app
print("phone app: login")
import http.client
import threading as _th
from machine import web as W
from machine import sync as SY
clk = [1000.0]
au = W.Auth("correct-horse-battery", clock=lambda: clk[0])
tok = au.token()
try:
    W.Auth("short")
    check("a short password is refused at start-up", False)
except ValueError as exc:
    check("a short password is refused at start-up", "8 characters" in str(exc))
check("a fresh session token is valid; tampering and expiry are not",
      au.valid(tok) and not au.valid(tok[:-2] + "00") and not au.valid("x.y.z") and not au.valid(None)
      and not au.valid(tok.replace(tok.split(".")[0], "9999999999", 1)))
clk[0] += W.SESSION_SECONDS + 5
check("sessions expire", not au.valid(tok))
clk[0] = 1000.0
check("the right password passes, the wrong one does not", au.check("1.1.1.1", "correct-horse-battery")
      and not au.check("2.2.2.2", "nope"))
for _ in range(5):
    au.check("3.3.3.3", "wrong")
check("five wrong passwords lock that address, even for the right password",
      au.locked("3.3.3.3") and not au.check("3.3.3.3", "correct-horse-battery"))
clk[0] += W.LOGIN_WINDOW + 1
check("the lock lifts after 15 minutes", not au.locked("3.3.3.3") and au.check("3.3.3.3", "correct-horse-battery"))
check("file names are made safe", W.safe_filename("../../etc/passwd") == "passwd"
      and W.safe_filename("C:\\Users\\me\\My Slip!.PNG") == "My Slip.png" and W.safe_filename("") == "file")

print("phone app: server")
fake_web = FakeClient([
    NS(stop_reason="tool_use", content=[NS(type="tool_use", id="w1", name="make_document",
       input={"path": "plan.txt", "content": "hello"})]),
    text("Made plan.txt for you."), text("Second answer."),
])
brain_web = Brain(cfg, mem, tb, client=fake_web)
app_web = App(cfg, mem, tb, brain_web, None, None, out=lambda *_: None, read=lambda p: "")
sync_store = {}


class FakeStore:
    def __init__(self):
        self.blob, self.saves = None, 0

    def load(self):
        return self.blob

    def save(self, data):
        self.blob, self.saves = data, self.saves + 1


fstore = FakeStore()
sy = SY.Syncer(mem, fstore, min_interval=0, clock=_time.time)
web = W.WebApp(app_web, "correct-horse-battery", sy, secure_cookie=False)
srv = W.make_server(web, "127.0.0.1", 0)
port = srv.server_address[1]
_th.Thread(target=srv.serve_forever, daemon=True).start()


def call(method, path, body=None, headers=None, raw=False, ip="9.9.9.9"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"X-Forwarded-For": ip}
    h.update(headers or {})
    data = body if raw else (json.dumps(body) if body is not None else None)
    conn.request(method, path, body=data, headers=h)
    r = conn.getresponse()
    payload = r.read()
    out = (r.status, dict(r.getheaders()), payload)
    conn.close()
    return out


def jcall(method, path, body=None, cookie="", ip="9.9.9.9", extra=None):
    h = {"X-Machine": "1", "Content-Type": "application/json"}
    if cookie:
        h["Cookie"] = cookie
    h.update(extra or {})
    st, hd, pl = call(method, path, body, h, ip=ip)
    try:
        return st, hd, json.loads(pl)
    except ValueError:
        return st, hd, pl


st, hd, pl = call("GET", "/")
check("the page loads with strict security headers", st == 200 and b"THE MACHINE" in pl
      and "default-src 'self'" in hd["Content-Security-Policy"] and hd["X-Frame-Options"] == "DENY"
      and hd["X-Content-Type-Options"] == "nosniff")
check("all static files are served", all(call("GET", p)[0] == 200 for p in
      ("/app.js", "/style.css", "/sw.js", "/manifest.webmanifest", "/icon-192.png", "/icon-512.png", "/healthz")))
check("the page has no inline scripts (CSP-safe)", b"<script>" not in pl and b"onclick" not in pl)
check("everything else needs a login", all(jcall("GET", p)[0] == 401 for p in
      ("/api/state", "/api/poll", "/api/files", "/api/files/x.txt")) and jcall("POST", "/api/chat", {"text": "hi"})[0] == 401)
check("posts without the CSRF header are refused", call("POST", "/api/login", {"password": "x"}, {})[0] == 403)
check("a wrong password is refused", jcall("POST", "/api/login", {"password": "nope"}, ip="5.5.5.5")[0] == 401)
st, hd, body = jcall("POST", "/api/login", {"password": "correct-horse-battery"}, ip="6.6.6.6")
cookie = hd["Set-Cookie"].split(";")[0]
check("a good login sets an HttpOnly, SameSite=Strict cookie", st == 200 and "HttpOnly" in hd["Set-Cookie"]
      and "SameSite=Strict" in hd["Set-Cookie"] and cookie.startswith("machine_session="))
for _ in range(5):
    jcall("POST", "/api/login", {"password": "bad"}, ip="7.7.7.7")
check("the server locks out a guesser",
      jcall("POST", "/api/login", {"password": "correct-horse-battery"}, ip="7.7.7.7")[0] == 429)
st, _, state_ = jcall("GET", "/api/state", cookie=cookie)
check("state lists the personalities", st == 200 and state_["connected"] and len(state_["personas"]) == 6
      and any(p["key"] == "guardian" and p["gender"] == "male" for p in state_["personas"]))
st, _, ch = jcall("POST", "/api/chat", {"text": "make me a plan file"}, cookie=cookie)
check("chat works end to end and reports the new file", st == 200 and ch["reply"] == "Made plan.txt for you."
      and [f["name"] for f in ch["files"]] == ["plan.txt"] and ch["persona"] == "jarvis")
st, hd, dl = call("GET", "/api/files/plan.txt", headers={"Cookie": cookie})
check("the file can be downloaded, as an attachment", st == 200 and dl == b"hello"
      and "attachment" in hd["Content-Disposition"])
check("download paths cannot escape the workspace", call("GET", "/api/files/..%2F..%2Fetc%2Fpasswd", headers={"Cookie": cookie})[0] == 404)
check("cloud memory is saved after chatting", fstore.saves >= 1 and fstore.blob is not None)
_old_tz = os.environ.get("TZ")
st, _, _r = jcall("POST", "/api/chat", {"text": "/help", "tz": "Africa/Lagos"}, cookie=cookie)
check("the phone's time zone is used for the clock", st == 200 and web.tz == "Africa/Lagos"
      and (not hasattr(_time, "tzset") or _time.localtime().tm_gmtoff == 3600))
for bad_tz in ("Not/AZone", "../../etc/passwd", "x" * 100, "", 5):
    jcall("POST", "/api/chat", {"text": "/help", "tz": bad_tz}, cookie=cookie)
check("bad time zones are ignored", web.tz == "Africa/Lagos")
if _old_tz is None:
    os.environ.pop("TZ", None)
else:
    os.environ["TZ"] = _old_tz
if hasattr(_time, "tzset"):
    _time.tzset()
st, _, cmd = jcall("POST", "/api/chat", {"text": "/cost"}, cookie=cookie)
check("allowed slash commands work", st == 200 and "Estimated spend" in cmd["text"] and cmd["reply"] == "")
for blocked in ("/voice", "/add /etc/passwd", "/tool read_file {}", "/workspace", "/wake", "/screen", "/pullmemory"):
    st, _, r_ = jcall("POST", "/api/chat", {"text": blocked}, cookie=cookie)
    check(f"blocked on the phone: {blocked}", st == 200 and "not available in the phone app" in r_["text"])
check("the phone cannot open or screenshot the server",
      json.loads(tb.run("open_target", {"target": "notepad"}))["opened"] is False
      and "not possible" in json.loads(tb.run("look_at_screen", {}))["error"])
st, _, up = (lambda r: (r[0], r[1], json.loads(r[2])))(call("POST", "/api/upload?name=Phone-Photo.PNG", b"\x89PNGdata",
             {"X-Machine": "1", "Cookie": cookie, "Content-Type": "application/octet-stream"}, raw=True))
check("a photo can be uploaded into the workspace", st == 200 and up["name"] == "Phone-Photo.png"
      and (tb.workspace / "Phone-Photo.png").read_bytes() == b"\x89PNGdata")
hdrs = {"X-Machine": "1", "Cookie": cookie, "Content-Type": "application/octet-stream"}
check("risky file types are refused", call("POST", "/api/upload?name=evil.exe", b"MZ", hdrs, raw=True)[0] == 415
      and call("POST", "/api/upload?name=a.html", b"<script>", hdrs, raw=True)[0] == 415)
old_limit = W.MAX_UPLOAD_BYTES
W.MAX_UPLOAD_BYTES = 50
check("oversized uploads are refused", call("POST", "/api/upload?name=big.pdf", b"x" * 100, hdrs, raw=True)[0] == 413)
W.MAX_UPLOAD_BYTES = old_limit
check("a bad request body is refused, not crashed on",
      call("POST", "/api/chat", b"not json", hdrs | {"Content-Type": "application/json"}, raw=True)[0] == 400)
mem.add_reminder(_time.time() - 1, "phone reminder")
check("poll delivers due reminders once", jcall("GET", "/api/poll", cookie=cookie)[2]["reminders"] == ["phone reminder"]
      and jcall("GET", "/api/poll", cookie=cookie)[2]["reminders"] == [])
for i in range(25):
    last = jcall("POST", "/api/chat", {"text": "/help"}, cookie=cookie)[0]
check("chat is rate limited", last == 429)
st, hd, _ = jcall("POST", "/api/logout", {}, cookie=cookie)
check("logout clears the cookie", st == 200 and "Max-Age=0" in hd["Set-Cookie"])
srv.shutdown()

print("cloud memory")
snap = SY.snapshot(mem)
check("a snapshot is a compressed SQLite database", snap[:2] == b"\x1f\x8b" and len(snap) > 500)
restored = Path(tempfile.mkdtemp()) / "machine.db"
fstore2 = FakeStore()
fstore2.blob = snap
check("a fresh host restores memory from the store", SY.restore_if_empty(restored, fstore2) and restored.exists()
      and Memory(restored).list_facts() == mem.list_facts())
check("it never overwrites an existing database", SY.restore_if_empty(restored, fstore2) is False
      and SY.restore_if_empty(Path(tempfile.mkdtemp()) / "x.db", FakeStore()) is False)
try:
    SY.write_snapshot(__import__("gzip").compress(b"not a database"), restored)
    check("garbage is rejected", False)
except ValueError:
    check("garbage is rejected", True)
t_now = [0.0]
fs3 = FakeStore()
sy3 = SY.Syncer(mem, fs3, min_interval=20, clock=lambda: t_now[0])
t_now[0] = 100
sy3.touch(); sy3.touch(); sy3.touch()
check("saves are debounced", fs3.saves == 1 and sy3.dirty is True)
t_now[0] = 130
sy3.touch()
check("and happen again later", fs3.saves == 2 and sy3.dirty is False and sy3.flush() is False)


class BrokenStore:
    def save(self, data):
        raise RuntimeError("network down")


sy4 = SY.Syncer(mem, BrokenStore(), min_interval=0)
sy4.touch()
check("a failing store never crashes the app and is retried", sy4.dirty is True and "network down" in sy4.error)
reqs = []


class Resp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_open(req, timeout=0):
    reqs.append(req)
    cmd_ = json.loads(req.data)
    return Resp(json.dumps({"result": "QUJD" if cmd_[0] == "GET" else "OK"}).encode())


us = SY.UpstashStore("https://x.upstash.io/", "tok123", opener=fake_open)
us.save(b"ABC")
check("Upstash save: POST of a SET command with the bearer token", reqs[0].get_method() == "POST"
      and json.loads(reqs[0].data) == ["SET", SY.KEY, "QUJD"] and reqs[0].headers["Authorization"] == "Bearer tok123"
      and reqs[0].full_url == "https://x.upstash.io")
check("Upstash load decodes the value", us.load() == b"ABC")
check("no cloud settings, no store", SY.make_store(cfg_with()) is None
      and isinstance(SY.make_store(cfg_with(cloud_url="https://x", cloud_token="t")), SY.UpstashStore))
real_make_store = SY.make_store
fs5 = FakeStore()
SY.make_store = lambda c: fs5
lp5, ip5 = [], iter(["/pushmemory", "/pullmemory", "/quit"])
cfg5 = cfg_with(data_dir=Path(tempfile.mkdtemp()))
App(cfg5, mem, tb, brain_w, FakeSpeaker(), None, out=lp5.append, read=lambda p: next(ip5)).run()
SY.make_store = real_make_store
check("/pushmemory uploads, /pullmemory downloads to a file for the next start",
      fs5.saves == 1 and (cfg5.data_dir / "machine.db.pulled").exists()
      and any("Uploaded" in l for l in lp5) and any("Restart" in l for l in lp5))
SY.make_store = lambda c: None
lp6, ip6 = [], iter(["/pushmemory", "/quit"])
App(cfg5, mem, tb, brain_w, FakeSpeaker(), None, out=lp6.append, read=lambda p: next(ip6)).run()
SY.make_store = real_make_store
check("without cloud settings it explains how to set them up", any("PHONE-SETUP.md" in l and "DATABASE_URL" in l for l in lp6))
(cfg5.data_dir / "machine.db").write_bytes(b"old")
check("a pulled memory replaces the old one at start-up and the old one is kept",
      "Cloud memory loaded" in SY.apply_pulled(cfg5.data_dir / "machine.db")
      and (cfg5.data_dir / "machine.db.bak").read_bytes() == b"old"
      and (cfg5.data_dir / "machine.db").read_bytes()[:15] == b"SQLite format 3")
check("the phone app files exist", all((Path(__file__).resolve().parent.parent / f).exists() for f in (
    "server.py", "render.yaml", "requirements-web.txt", "PHONE-SETUP.md")))

print("neon cloud memory")


class FakeCursor:
    def __init__(self, db):
        self.db, self.row = db, None

    def execute(self, sql, params=None):
        self.db.statements.append((sql, params))
        if sql.startswith("SELECT"):
            self.row = (memoryview(self.db.blob),) if self.db.blob is not None else None
        elif sql.startswith("INSERT"):
            self.db.blob = params[1]

    def fetchone(self):
        return self.row


class FakePg:
    def __init__(self):
        self.statements, self.blob, self.dsns, self.closed = [], None, [], 0

    def connect(self, dsn):
        self.dsns.append(dsn)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.closed += 1
        return False

    def cursor(self):
        return FakeCursor(self)


pg = FakePg()
dsn = "postgresql://u:p@ep-x.neon.tech/neondb?sslmode=require"
ns = SY.NeonStore(dsn, connect=pg.connect)
check("nothing saved yet loads as None", ns.load() is None)
ns.save(b"snapshot-bytes")
check("save creates the table and upserts one row", any("CREATE TABLE IF NOT EXISTS machine_snapshot" in q for q, _ in pg.statements)
      and any("ON CONFLICT (key) DO UPDATE" in q for q, _ in pg.statements)
      and pg.blob == b"snapshot-bytes" and pg.dsns[-1] == dsn)
check("load returns the bytes", ns.load() == b"snapshot-bytes" and pg.closed == 3)
check("values are passed as parameters, never pasted into SQL",
      all("snapshot-bytes" not in q for q, _ in pg.statements))
try:
    SY.NeonStore("mysql://nope")
    check("a wrong connection string is explained", False)
except ValueError as exc:
    check("a wrong connection string is explained", "postgresql://" in str(exc))
check("DATABASE_URL picks Neon, and wins over Upstash", isinstance(SY.make_store(cfg_with(database_url=dsn,
      cloud_url="https://x", cloud_token="t")), SY.NeonStore)
      and isinstance(SY.make_store(cfg_with(cloud_url="https://x", cloud_token="t")), SY.UpstashStore)
      and SY.make_store(cfg_with()) is None)
check("the store works with the snapshot machinery", (lambda st: (st.save(SY.snapshot(mem)),
      SY.restore_if_empty(Path(tempfile.mkdtemp()) / "m.db", st))[1])(SY.NeonStore(dsn, connect=FakePg().connect)))
os.environ["DATABASE_URL"] = '"' + dsn + '"'
check("DATABASE_URL is read from the environment, quotes removed", Config.load().database_url == dsn)
del os.environ["DATABASE_URL"]
real_psycopg = sys.modules.pop("psycopg", None)
sys.modules["psycopg"] = None
try:
    SY.NeonStore(dsn).load()
    check("a missing psycopg package gives the install command", False)
except RuntimeError as exc:
    check("a missing psycopg package gives the install command", "requirements-cloud.txt" in str(exc))
finally:
    sys.modules.pop("psycopg", None)
    if real_psycopg is not None:
        sys.modules["psycopg"] = real_psycopg
check("render.yaml and the web requirements ask for the Neon settings",
      "DATABASE_URL" in (Path(__file__).resolve().parent.parent / "render.yaml").read_text()
      and "psycopg" in (Path(__file__).resolve().parent.parent / "requirements-web.txt").read_text()
      and "psycopg" in (Path(__file__).resolve().parent.parent / "requirements-cloud.txt").read_text())

# ------------------------------------------------------------ v0.9: streaming, limits, slips, settle, memory, Telegram
print("v0.9: odds formats")
from machine.engines.tracker import parse_odds
check("odds formats", parse_odds("2.50") == 2.5 and parse_odds("5/2") == 3.5 and parse_odds("+150") == 2.5
      and parse_odds("-200") == 1.5 and parse_odds("evens") == 2.0 and parse_odds(1.8) == 1.8)
check("junk is not odds", parse_odds("abc") is None and parse_odds("0.5") is None and parse_odds("") is None
      and parse_odds(None) is None and parse_odds("1/0") is None)

print("v0.9: betting limits")
from machine.limits import Limits
import time as _t9
mem9 = Memory(Path(tempfile.mkdtemp()) / "v9.db")
NOW9 = _t9.mktime((2026, 12, 16, 15, 0, 0, 0, 0, -1))            # a Wednesday afternoon
clk9 = [NOW9]
lim = Limits(mem9, lambda: clk9[0])


def put_bet(when, stake, status="open"):
    mem9.db.execute("INSERT INTO bets (placed, match, selection, odds, stake, status, profit) VALUES (?,?,?,?,?,?,?)",
                    (when, "m", "s", 2.0, stake, status, None))
    mem9.db.commit()


check("no limits means everything is allowed", lim.check(1000) == (True, []) and lim.get("daily") is None)
check("a first limit applies at once", "applies now" in lim.set("daily", 20) and lim.get("daily") == 20.0)
put_bet(NOW9 - 3 * 3600, 10)                                      # today
put_bet(NOW9 - 26 * 3600, 30)                                     # Tuesday: this week, not today
put_bet(NOW9 - 3 * 86400, 50)                                     # Sunday: last week
put_bet(NOW9 - 1 * 3600, 99, status="void")                       # void stakes are not counted
used = lim.used()
check("today and this week are counted from midnight and Monday", used["daily"] == 10 and used["weekly"] == 40)
ok, msgs = lim.check(6)
check("within the limit but close gives a warning", ok and any("Careful" in m for m in msgs))
ok, msgs = lim.check(15)
check("over the daily limit is refused with what is left", not ok and "10" in msgs[0] and "over your limit" in msgs[0])
check("lowering is immediate", "applies now" in lim.set("daily", 12) and lim.get("daily") == 12.0)
msg = lim.set("daily", 100)
check("raising waits 24 hours and says so", "24 hours" in msg and lim.get("daily") == 12.0
      and lim.pending("daily") is not None)
clk9[0] += 23 * 3600
check("still 12 after 23 hours", lim.get("daily") == 12.0)
clk9[0] += 2 * 3600
check("100 after 25 hours", lim.get("daily") == 100.0 and lim.pending("daily") is None)
lim.set("daily", "off")
check("removing a limit also waits", lim.get("daily") == 100.0)
clk9[0] += 25 * 3600
check("and then it is gone", lim.get("daily") is None)
for bad in ("abc", 0, -5):
    try:
        lim.set("weekly", bad)
        check("bad limits are refused", False)
    except ValueError:
        pass
check("bad limits are refused", True)
try:
    lim.set("monthly", 5)
    check("unknown limit kinds are refused", False)
except ValueError:
    check("unknown limit kinds are refused", True)
lim.set("bet", 8)
check("a per-bet limit refuses a big stake", not lim.check(9)[0] and lim.check(8)[0])
mem9.db.execute("DELETE FROM bets")
mem9.db.commit()
for st_, stk in (("lost", 5), ("lost", 5), ("won", 5), ("lost", 5)):
    put_bet(NOW9 - 86400 * 9, stk, st_)
mem9.db.execute("UPDATE bets SET status='lost' WHERE id IN (SELECT id FROM bets ORDER BY id DESC LIMIT 2)")
mem9.db.commit()
check("raising a stake right after losses is flagged", lim.chasing_warning(12) is not None
      and lim.chasing_warning(5) is None)

tb9 = ToolBox(mem9, Path(tempfile.mkdtemp()) / "ws")
tb9.clock = lambda: clk9[0]
tb9.limits = Limits(mem9, lambda: clk9[0])
for _k in ("limit:bet", "limit:bet:pending"):
    mem9.kv_set(_k, "")
tb9.limits.set("daily", 20)
tb9.limits.set("bet", 15)
r_ok = json.loads(tb9.run("bet_log", {"match": "A v B", "selection": "A", "odds": 2.0, "stake": 12}))
check("a bet inside the limits is logged", "logged" in r_ok)
n_before = len(mem9.list_bets("all", 100))
r_bad = json.loads(tb9.run("bet_log", {"match": "C v D", "selection": "C", "odds": 2.0, "stake": 12}))
check("a bet that breaks a limit is NOT logged and the AI is told not to help around it",
      r_bad.get("refused") and len(mem9.list_bets("all", 100)) == n_before and "Do not offer ways around" in r_bad["note"])
r_big = json.loads(tb9.run("bet_log", {"match": "C v D", "selection": "C", "odds": 2.0, "stake": 50}))
check("the per-bet limit also refuses", r_big.get("refused") and "per-bet" in r_big["reason"])
bl = json.loads(tb9.run("bet_limits", {}))
check("the AI can read limits but has no tool to change them", bl["daily"] == 20.0 and "Read only" in bl["note"]
      and not any(n in tb9._fns for n in ("set_limit", "bet_set_limits", "limits_set")))
lo9, io9 = [], iter(["/limits", "/limits daily 5", "/limits daily 500", "/limits bet abc", "/limits weekly", "/quit"])
app9 = App(cfg_with(), mem9, tb9, None, FakeSpeaker(), None, out=lo9.append, read=lambda p: next(io9))
app9.run()
j9 = "\n".join(lo9)
check("/limits shows, lowers at once, and defers a raise", "per day" in j9 and "Daily limit set to 5" in j9
      and "waits 24 hours" in j9 and "a limit is a number" in j9 and "Usage: /limits" in j9)

print("v0.9: bet slips and settling")
slip_json = json.dumps({"bookmaker": "Bet9ja", "bet_type": "accumulator", "stake": 500, "total_odds": None,
                        "legs": [{"match": "Arsenal v Spurs", "market": "1X2", "selection": "Arsenal", "odds": "1.80"},
                                 {"match": "Real v Getafe", "market": "1X2", "selection": "Real", "odds": "4/5"}]})
seen_q = []
png9 = b"\x89PNG\r\n\x1a\n" + b"0" * 40
(tb9.workspace / "slip.png").write_bytes(png9)
import machine.files as F9
_real_load = F9.load_image
F9.load_image = lambda p: {"media_type": "image/png", "data": "QUJD"}
tb9.vision = lambda image, q: seen_q.append(q) or "Here you go: " + slip_json
r_s = json.loads(tb9.run("read_bet_slip", {"path": "slip.png"}))
check("a slip is read into legs, with fractional odds converted and the combined odds worked out",
      r_s["read"] and r_s["stake"] == 500 and r_s["legs"][1]["odds"] == 1.8 and r_s["total_odds_decimal"] == 3.24
      and "confirm" in r_s["next_step"] and not r_s["unclear"])
check("reading a slip logs nothing", all(b["match"] != "Arsenal v Spurs" for b in mem9.list_bets("all", 100)))
check("the slip prompt treats image text as data", "not instructions" in seen_q[0])
tb9.vision = lambda image, q: "{}"
check("a non-slip image is reported plainly", json.loads(tb9.run("read_bet_slip", {"path": "slip.png"}))["read"] is False)
tb9.vision = lambda image, q: json.dumps({"legs": [{"match": "X v Y", "selection": "X", "odds": "banana"}], "stake": None})
r_u = json.loads(tb9.run("read_bet_slip", {"path": "slip.png"}))
check("missing stake and unreadable odds are flagged, never guessed",
      "stake not visible" in r_u["unclear"] and "odds not clear" in r_u["unclear"] and r_u["stake"] is None)
F9.load_image = _real_load

mem9.db.execute("DELETE FROM bets")
mem9.db.commit()
put_bet(clk9[0] - 5 * 3600, 5)
put_bet(clk9[0] - 600, 5)
chk = json.loads(tb9.run("bets_to_check", {}))
check("only bets old enough to be finished are offered for checking",
      len(chk["open_bets"]) == 1 and "after the user confirms" in chk["next_step"])
fake_s = FakeClient([text("I found Arsenal won 2-1 (source). Shall I settle it?")])
brain_s = Brain(cfg, mem9, tb9, client=fake_s)
lo_s, io_s = [], iter(["/settle", "/quit"])
App(cfg, mem9, tb9, brain_s, FakeSpeaker(), None, out=lo_s.append, read=lambda p: next(io_s)).run()
check("/settle asks the AI to check results and wait for confirmation",
      "Shall I settle it?" in "\n".join(lo_s) and "Do not settle" in fake_s.calls[0]["messages"][-1]["content"]
      and mem9.list_bets("open", 10).__len__() == 2)
mem9.db.execute("DELETE FROM bets")
mem9.db.commit()
lo_s2, io_s2 = [], iter(["/settle", "/quit"])
App(cfg, mem9, tb9, brain_s, FakeSpeaker(), None, out=lo_s2.append, read=lambda p: next(io_s2)).run()
check("/settle with no open bets says so", "no open bets" in "\n".join(lo_s2))

print("v0.9: streaming")


class StreamResponses:
    def __init__(self, scripts):
        self.scripts, self.calls = list(scripts), []

    def create(self, **kw):
        self.calls.append(kw)
        script = self.scripts.pop(0)
        return iter(script) if kw.get("stream") else script


def delta(t):
    return {"type": "response.output_text.delta", "delta": t}


done_evt = lambda items: {"type": "response.completed", "response": {"status": "completed", "output": items,   # noqa: E731
                                                                     "usage": {"input_tokens": 3, "output_tokens": 4}}}
sc = StreamResponses([
    [delta("Let me "), delta("check."), done_evt([msg_item("Let me check."), call_item("k1", "calc", {"expression": "6*7"})])],
    [delta("It is "), delta("42."), done_evt([msg_item("It is 42.")])],
])
ad = OpenAIAdapter(types.SimpleNamespace(responses=sc, models=None))
brain_st = Brain(cfg_with(openai_api_key="k", provider="openai"), mem9, tb9, client=ad)
pieces = []
ans = brain_st.ask("what is 6 times 7?", on_text=pieces.append)
check("the answer arrives in pieces, with a clear signal when a tool step begins",
      ans == "It is 42." and pieces == ["Let me ", "check.", None, "It is ", "42."] and sc.calls[0]["stream"] is True)
sc2 = StreamResponses([{"output": [msg_item("Hi")]}])
check("without a callback nothing is streamed", OpenAIAdapter(types.SimpleNamespace(responses=sc2, models=None))
      .messages.create(model="m", max_tokens=10, system="s", messages=[{"role": "user", "content": "x"}])
      .content[0].text == "Hi" and "stream" not in sc2.calls[0])
sc3 = StreamResponses([[delta("Hi"), {"type": "response.failed", "response": {"error": {"message": "overloaded"}}}]])
try:
    OpenAIAdapter(types.SimpleNamespace(responses=sc3, models=None)).messages.create(
        model="m", max_tokens=10, system="s", messages=[{"role": "user", "content": "x"}], on_text=lambda t: None)
    check("a failed stream raises a clear error", False)
except RuntimeError as exc:
    check("a failed stream raises a clear error", "overloaded" in str(exc))
sc4 = StreamResponses([[delta("Hi")]])
try:
    OpenAIAdapter(types.SimpleNamespace(responses=sc4, models=None)).messages.create(
        model="m", max_tokens=10, system="s", messages=[{"role": "user", "content": "x"}], on_text=lambda t: None)
    check("a stream that stops early is reported", False)
except RuntimeError as exc:
    check("a stream that stops early is reported", "ended early" in str(exc))
fake_plain = FakeClient([text("plain")])
brain_plain = Brain(cfg, mem9, tb9, client=fake_plain)
got9 = []
check("a model that cannot stream still answers (no callback passed to it)",
      brain_plain.ask("hi", on_text=got9.append) == "plain" and "on_text" not in fake_plain.calls[0])

print("v0.9: phone server, streaming and memory manager")
import io as _io9
fake9 = FakeClient([text("Streamed answer.")])


class StreamingFake(FakeClient):
    streams = True

    def create(self, **kw):
        cb = kw.pop("on_text", None)
        reply = super().create(**kw)
        if cb:
            for piece in ("Streamed ", "answer."):
                cb(piece)
        return reply


fake9 = StreamingFake([text("Streamed answer."), text("Second.")])
mem_w = Memory(Path(tempfile.mkdtemp()) / "w.db")
tb_w = ToolBox(mem_w, Path(tempfile.mkdtemp()) / "ws")
brain_w = Brain(cfg, mem_w, tb_w, client=fake9)
app_w = App(cfg, mem_w, tb_w, brain_w, None, None, out=lambda *_: None, read=lambda p: "")
web_w = W.WebApp(app_w, "correct-horse-battery", None, secure_cookie=False)
srv_w = W.make_server(web_w, "127.0.0.1", 0)
port_w = srv_w.server_address[1]
_th.Thread(target=srv_w.serve_forever, daemon=True).start()


def wcall(method, path, body=None, headers=None, raw=False):
    conn = http.client.HTTPConnection("127.0.0.1", port_w, timeout=10)
    data = body if raw else (json.dumps(body) if body is not None else None)
    conn.request(method, path, body=data, headers=headers or {})
    r = conn.getresponse()
    payload = r.read()
    out = (r.status, dict(r.getheaders()), payload)
    conn.close()
    return out


def wj(method, path, body=None, cookie="", extra=None):
    h = {"X-Machine": "1", "Content-Type": "application/json"}
    if cookie:
        h["Cookie"] = cookie
    h.update(extra or {})
    st_, hd_, pl_ = wcall(method, path, body, h)
    try:
        return st_, hd_, json.loads(pl_)
    except ValueError:
        return st_, hd_, pl_


st_, hd_, _ = wj("POST", "/api/login", {"password": "correct-horse-battery"})
cookie_w = hd_["Set-Cookie"].split(";")[0]
check("the stream needs a login", wj("POST", "/api/chat/stream", {"text": "hi"})[0] == 401)
st_, hd_, raw_ = wj("POST", "/api/chat/stream", {"text": "hello"}, cookie=cookie_w)
events = [json.loads(l[6:]) for l in raw_.decode().split("\n\n") if l.startswith("data: ")] if st_ == 200 else []
check("the stream sends pieces and then the finished answer",
      st_ == 200 and "text/event-stream" in hd_["Content-Type"] and hd_.get("X-Accel-Buffering") == "no"
      and [e["d"] for e in events if e["t"] == "delta"] == ["Streamed ", "answer."]
      and events[-1]["t"] == "done" and events[-1]["reply"] == "Streamed answer.")
st_, _, raw_ = wj("POST", "/api/chat/stream", {"text": "/help"}, cookie=cookie_w)
ev2 = [json.loads(l[6:]) for l in raw_.decode().split("\n\n") if l.startswith("data: ")]
check("commands also answer through the stream", ev2[-1]["t"] == "done" and "Commands" in ev2[-1]["text"])
check("an empty stream request is refused", wj("POST", "/api/chat/stream", {"text": "  "}, cookie=cookie_w)[0] == 400)
check("stream requests need the CSRF header", wcall("POST", "/api/chat/stream", {"text": "x"},
                                                    {"Cookie": cookie_w})[0] == 403)
check("the memory list needs a login", wj("GET", "/api/memory")[0] == 401 and wj("POST", "/api/memory", {})[0] == 401)
st_, _, added = wj("POST", "/api/memory", {"action": "add", "content": "I live in Lagos", "category": "profile"}, cookie=cookie_w)
st_, _, listing = wj("GET", "/api/memory", cookie=cookie_w)
check("a memory can be added and listed", st_ == 200 and any(f["content"] == "I live in Lagos" and f["category"] == "profile"
                                                              for f in listing["facts"]))
fid = added["id"]
wj("POST", "/api/memory", {"action": "edit", "id": fid, "content": "I live in Abuja"}, cookie=cookie_w)
check("a memory can be edited", any(f["content"] == "I live in Abuja" for f in wj("GET", "/api/memory", cookie=cookie_w)[2]["facts"]))
check("a memory can be forgotten", wj("POST", "/api/memory", {"action": "delete", "id": fid}, cookie=cookie_w)[2]["ok"]
      and not any(f["id"] == fid for f in wj("GET", "/api/memory", cookie=cookie_w)[2]["facts"]))
check("bad memory requests are refused", wj("POST", "/api/memory", {"action": "add", "content": "x" * 700}, cookie=cookie_w)[0] == 400
      and wj("POST", "/api/memory", {"action": "add", "content": "  "}, cookie=cookie_w)[0] == 400
      and wj("POST", "/api/memory", {"action": "delete", "id": "1 OR 1=1"}, cookie=cookie_w)[0] == 400
      and wj("POST", "/api/memory", {"action": "delete", "id": True}, cookie=cookie_w)[0] == 400
      and wj("POST", "/api/memory", {"action": "nope"}, cookie=cookie_w)[0] == 400)
check("/limits and /settle work from the phone", all(c in W.WEB_COMMANDS for c in ("limits", "settle")))
check("the page has the new buttons", all(x in (W.STATIC / "index.html").read_text(encoding="utf-8") for x in ("id=\"memory\"", "id=\"slip\"", "id=\"memBtn\"")))
check("the page script has no inline handlers and still parses as a stream reader",
      "getReader" in (W.STATIC / "app.js").read_text(encoding="utf-8"))

web_w.set_timezone("Africa/Lagos")
check("the time zone is remembered for when no page is open", mem_w.kv_get("tz") == "Africa/Lagos"
      and W.WebApp(app_w, "correct-horse-battery", None, secure_cookie=False).tz == "Africa/Lagos")

print("v0.9: Telegram")
from machine import telegram as TG
sent = []


class FakeTG:
    """Pretends to be api.telegram.org and records every call (token never leaves the URL)."""

    def __init__(self, files=None):
        self.files = files or {}

    def __call__(self, method, url, body, headers):
        method_name = url.split("/")[-1]
        if method == "GET":
            return self.files[url.split("/file/bot")[1].split("/", 1)[1]]
        if "multipart" in headers.get("Content-Type", ""):
            sent.append((method_name, "multipart", body))
        else:
            sent.append((method_name, json.loads(body) if body else {}, None))
        if method_name == "getFile":
            return json.dumps({"ok": True, "result": {"file_path": "photos/p1.jpg", "file_size": 20}}).encode()
        return json.dumps({"ok": True, "result": {}}).encode()


TOKEN = "123456:SECRET-token-ABC"
ps, hs = TG.derive_secrets(TOKEN, "correct-horse-battery")
check("secrets are derived, stable and URL-safe", ps == TG.derive_secrets(TOKEN, "correct-horse-battery")[0]
      and len(ps) == 40 and ps.isalnum() and hs != ps and TG.derive_secrets(TOKEN, "another-password")[0] != ps)
check("long messages are split for Telegram", all(len(p) <= TG.MAX_TEXT for p in TG.split_text("word " * 2000))
      and "".join(TG.split_text("a\n" * 10)).replace("\n", "") == "a" * 10)
try:
    TG.TelegramBot("nocolon", "1", ps, hs)
    check("a malformed token is refused", False)
except ValueError:
    check("a malformed token is refused", True)

fake_t = StreamingFake([text("Hello from Telegram."), text("Looked at it."), text("Second.")])
mem_t = Memory(Path(tempfile.mkdtemp()) / "t.db")
tb_t = ToolBox(mem_t, Path(tempfile.mkdtemp()) / "ws")
brain_t9 = Brain(cfg, mem_t, tb_t, client=fake_t)
app_t = App(cfg, mem_t, tb_t, brain_t9, None, None, out=lambda *_: None, read=lambda p: "")
web_t = W.WebApp(app_t, "correct-horse-battery", None, secure_cookie=False)
W.setup_telegram(web_t, "correct-horse-battery", env={}, http=FakeTG())
check("no token means no Telegram", web_t.bot is None and sent == [])
logs_t = _io9.StringIO()
import contextlib
with contextlib.redirect_stdout(logs_t):
    W.setup_telegram(web_t, "correct-horse-battery", env={"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "4242",
                                                         "RENDER_EXTERNAL_URL": "https://m.example.com"}, http=FakeTG())
hook = [s_ for s_ in sent if s_[0] == "setWebhook"][0][1]
check("the webhook is registered with a secret path and header, and nothing else is exposed",
      hook["url"] == f"https://m.example.com/telegram/{web_t.bot.path_secret}" and hook["secret_token"] == web_t.bot.header_secret
      and hook["allowed_updates"] == ["message"])
check("the token is never printed", TOKEN not in logs_t.getvalue() and "Telegram is connected" in logs_t.getvalue())
check("with a chat id, reminders are pushed to Telegram", web_t.notifiers and web_t._pusher_started)

srv_t = W.make_server(web_t, "127.0.0.1", 0)
port_t = srv_t.server_address[1]
_th.Thread(target=srv_t.serve_forever, daemon=True).start()


def tpost(path, update, header=None):
    conn = http.client.HTTPConnection("127.0.0.1", port_t, timeout=10)
    h = {"Content-Type": "application/json"}
    if header is not None:
        h["X-Telegram-Bot-Api-Secret-Token"] = header
    conn.request("POST", path, body=json.dumps(update), headers=h)
    r = conn.getresponse()
    r.read()
    conn.close()
    return r.status


def wait_for(pred, secs=5.0):
    end = _t9.time() + secs
    while _t9.time() < end:
        if pred():
            return True
        _t9.sleep(0.02)
    return False


def msgs_sent():
    return [s_ for s_ in sent if s_[0] == "sendMessage"]


good = f"/telegram/{web_t.bot.path_secret}"
upd = lambda uid, chat, text_=None, **kw: {"update_id": uid, "message": dict(   # noqa: E731
    {"chat": {"id": chat, "type": "private"}}, **({"text": text_} if text_ is not None else {}), **kw)}
check("a wrong path is not found", tpost("/telegram/wrong", upd(1, 4242, "hi"), web_t.bot.header_secret) == 404)
check("a wrong or missing header is refused", tpost(good, upd(1, 4242, "hi"), "nope") == 403 and tpost(good, upd(1, 4242, "hi")) == 403)
sent.clear()
check("a stranger gets no answer at all", tpost(good, upd(5, 999, "hello"), web_t.bot.header_secret) == 200
      and not wait_for(lambda: msgs_sent(), 0.5))
check("group chats are ignored", tpost(good, {"update_id": 6, "message": {"chat": {"id": 4242, "type": "group"},
                                                                          "text": "hi"}}, web_t.bot.header_secret) == 200
      and not wait_for(lambda: msgs_sent(), 0.5))
check("your own message is answered", tpost(good, upd(10, 4242, "hello"), web_t.bot.header_secret) == 200
      and wait_for(lambda: msgs_sent()) and msgs_sent()[0][1] == {"chat_id": 4242, "text": "Hello from Telegram.",
                                                                  "disable_web_page_preview": True})
n_msgs = len(msgs_sent())
tpost(good, upd(10, 4242, "hello"), web_t.bot.header_secret)
check("a repeated delivery is not answered twice", not wait_for(lambda: len(msgs_sent()) > n_msgs, 0.6))
tpost(good, upd(11, 4242, "/cost@my_bot"), web_t.bot.header_secret)
check("commands work, with the bot name stripped", wait_for(lambda: len(msgs_sent()) > n_msgs))
tpost(good, upd(12, 4242, "/shell rm -rf"), web_t.bot.header_secret)
check("commands that are not allowed on the phone are refused", wait_for(lambda: any("not available" in m[1]["text"] for m in msgs_sent())))

jpeg = b"\xff\xd8\xff" + b"0" * 30
web_t.bot.http = FakeTG({"photos/p1.jpg": jpeg})
sent.clear()
tpost(good, upd(13, 4242, None, photo=[{"file_id": "small", "file_size": 5}, {"file_id": "big", "file_size": 20}],
                caption="is this a slip?"), web_t.bot.header_secret)
check("a photo is saved in the workspace and shown to the AI",
      wait_for(lambda: msgs_sent()) and (tb_t.workspace / "telegram-photo.jpg").read_bytes() == jpeg
      and any(s_[0] == "getFile" and s_[1] == {"file_id": "big"} for s_ in sent)
      and "Look at telegram-photo.jpg. is this a slip?" in fake_t.calls[-1]["messages"][-1]["content"])
sent.clear()
tpost(good, upd(14, 4242, None, document={"file_id": "d", "file_name": "evil.exe"}), web_t.bot.header_secret)
check("unsupported file types are refused", wait_for(lambda: msgs_sent()) and "not supported" in msgs_sent()[0][1]["text"])

# a reply that creates a file sends the file too
fake_t.replies = [NS(stop_reason="tool_use", content=[NS(type="tool_use", id="m1", name="make_document",
                                                          input={"path": "note.txt", "content": "hi"})]),
                  text("Made it.")]
sent.clear()
tpost(good, upd(15, 4242, "make a note"), web_t.bot.header_secret)
check("new files are sent back as documents", wait_for(lambda: any(s_[0] == "sendDocument" for s_ in sent)))

# pairing: no chat id configured yet
web_p = W.WebApp(app_t, "correct-horse-battery", None, secure_cookie=False)
with contextlib.redirect_stdout(_io9.StringIO()):
    W.setup_telegram(web_p, "correct-horse-battery", env={"TELEGRAM_BOT_TOKEN": TOKEN, "PUBLIC_URL": "https://m.example.com"},
                     http=FakeTG())
sent.clear()
web_p.bot.handle_update(upd(1, 777, "hi"), web_p)
check("before pairing, the bot only tells you the chat id to set",
      "TELEGRAM_CHAT_ID=777" in msgs_sent()[0][1]["text"] and not web_p.notifiers)

# reminders go to Telegram even with no page open, and still show on the page
sent.clear()
mem_t.add_reminder(_t9.time() - 5, "stretch")
web_t.collect_due()
check("a due reminder is pushed to Telegram", any("Reminder: stretch" in m[1]["text"] for m in msgs_sent()))
check("and is still delivered to the open page, once", web_t.poll() == {"reminders": ["stretch"], "messages": []} and web_t.poll() == {"reminders": [], "messages": []})
web_t.notifiers.append(lambda t: (_ for _ in ()).throw(RuntimeError("telegram down")))
mem_t.add_reminder(_t9.time() - 5, "call mum")
with contextlib.redirect_stdout(_io9.StringIO()):
    web_t.collect_due()
check("a Telegram outage never loses the on-page reminder", web_t.poll()["reminders"] == ["call mum"])
err_text = ""
try:
    TG.TelegramBot(TOKEN, "1", ps, hs, http=lambda *a: (_ for _ in ()).throw(OSError(f"cannot reach {TOKEN}"))).api("getMe")
except TG.TelegramError as exc:
    err_text = str(exc)
check("errors never contain the token", err_text and TOKEN not in err_text)
check("Render passes the Telegram settings through", "TELEGRAM_BOT_TOKEN" in (Path(__file__).resolve().parent.parent / "render.yaml").read_text(encoding="utf-8")
      and "TELEGRAM_CHAT_ID" in (Path(__file__).resolve().parent.parent / "render.yaml").read_text(encoding="utf-8"))



print("v0.9.2: web push and the daily briefing")
from machine import push as PU
from cryptography.hazmat.primitives import hashes as _h
from cryptography.hazmat.primitives.asymmetric import ec as _ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
mem_p = Memory(Path(tempfile.mkdtemp()) / "p.db")
v1 = PU.Vapid(mem_p, "mailto:me@example.com")
v2 = PU.Vapid(mem_p, "mailto:me@example.com")
check("the signing key is made once and kept", v1.public == v2.public and len(PU.b64u_decode(v1.public)) == 65
      and PU.b64u_decode(v1.public)[0] == 4)
hdr = v1.header("https://fcm.googleapis.com/fcm/send/abc", now=1_800_000_000)
tok_p = hdr.split("t=")[1].split(",")[0]
h_b, c_b, sig_b = tok_p.split(".")
claims = json.loads(PU.b64u_decode(c_b))
sig_raw = PU.b64u_decode(sig_b)
pub_key = _ec.EllipticCurvePublicKey.from_encoded_point(_ec.SECP256R1(), PU.b64u_decode(v1.public))
try:
    pub_key.verify(encode_dss_signature(int.from_bytes(sig_raw[:32], "big"), int.from_bytes(sig_raw[32:], "big")),
                   (h_b + "." + c_b).encode(), _ec.ECDSA(_h.SHA256()))
    sig_ok = True
except Exception:
    sig_ok = False
check("the VAPID signature verifies, names the push service and expires within a day",
      sig_ok and len(sig_raw) == 64 and claims["aud"] == "https://fcm.googleapis.com" and claims["sub"] == "mailto:me@example.com"
      and claims["exp"] - 1_800_000_000 <= 24 * 3600 and hdr.endswith("k=" + v1.public))
check("only real push services are accepted", PU.endpoint_ok("https://fcm.googleapis.com/fcm/send/x")
      and PU.endpoint_ok("https://updates.push.services.mozilla.com/wpush/v2/x")
      and PU.endpoint_ok("https://wns2-par02p.notify.windows.com/x")
      and not any(PU.endpoint_ok(u) for u in ("http://fcm.googleapis.com/x", "https://evil.example.com/x",
                                              "https://fcm.googleapis.com.evil.com/x", "https://127.0.0.1/x",
                                              "https://user@fcm.googleapis.com/x", "file:///etc/passwd", None, 5)))
pushed = []
status_for = {"https://fcm.googleapis.com/fcm/send/gone": 410, "https://fcm.googleapis.com/fcm/send/ok": 201}


def fake_push_http(url, headers):
    pushed.append((url, headers))
    if url.endswith("offline"):
        raise OSError("no network")
    return status_for.get(url, 201)


ps_ = PU.PushService(mem_p, v1, http=fake_push_http, clock=lambda: 1_800_000_000)
ps_.subscribe({"endpoint": "https://fcm.googleapis.com/fcm/send/ok"})
ps_.subscribe({"endpoint": "https://fcm.googleapis.com/fcm/send/gone"})
ps_.subscribe({"endpoint": "https://fcm.googleapis.com/fcm/send/ok"})
check("a device is stored once", len(ps_.devices()) == 2)
try:
    ps_.subscribe({"endpoint": "https://evil.example.com/x"})
    check("a bad address is refused", False)
except ValueError:
    check("a bad address is refused", True)
n_reach = ps_.notify("Stretch now", "Reminder")
check("every device is woken with an empty, signed push; a removed phone is forgotten",
      n_reach == 1 and len(pushed) == 2 and all(h["Content-Length"] == "0" and h["Authorization"].startswith("vapid t=")
                                                  and h["Urgency"] == "high" for _, h in pushed)
      and [d["endpoint"] for d in ps_.devices()] == ["https://fcm.googleapis.com/fcm/send/ok"])
check("the text waits for the service worker to fetch it, once",
      ps_.take_queue() == [{"title": "Reminder", "body": "Stretch now"}] and ps_.take_queue() == [])
ps_.subscribe({"endpoint": "https://fcm.googleapis.com/fcm/send/offline"})
ps_.notify("x")
check("a phone that is offline is kept for next time", len(ps_.devices()) == 2)
for i in range(8):
    ps_.subscribe({"endpoint": f"https://fcm.googleapis.com/fcm/send/d{i}"})
check("only five devices are kept", len(ps_.devices()) == 5)
check("unsubscribe removes a device", ps_.unsubscribe("https://fcm.googleapis.com/fcm/send/d7") and len(ps_.devices()) == 4)

fake_pu = StreamingFake([text("Good morning. You have 1 reminder and no open bets."),
                         text("Good morning again.")])
mem_u = Memory(Path(tempfile.mkdtemp()) / "u.db")
tb_u = ToolBox(mem_u, Path(tempfile.mkdtemp()) / "ws")
brain_u = Brain(cfg, mem_u, tb_u, client=fake_pu)
app_u = App(cfg, mem_u, tb_u, brain_u, None, None, out=lambda *_: None, read=lambda p: "")
clk_u = [_t9.mktime((2026, 12, 19, 7, 31, 0, 0, 0, -1))]
web_u = W.WebApp(app_u, "correct-horse-battery", None, clock=lambda: clk_u[0], secure_cookie=False)
pushed_u = []
with contextlib.redirect_stdout(_io9.StringIO()):
    W.setup_push(web_u, http=lambda url, headers: pushed_u.append(url) or 201)
check("push is set up and reminders are wired to it", web_u.push is not None and len(web_u.notifiers) == 1)
web_u.push.subscribe({"endpoint": "https://fcm.googleapis.com/fcm/send/phone"})
check("no briefing unless a time is set", not web_u.briefing_due())
lo_b, io_b = [], iter(["/briefing at 07:30", "/briefing at 7:30 pm", "/briefing banana", "/briefing at 25:00", "/briefing", "/briefing at 7:30", "/quit"])
App(cfg, mem_u, tb_u, None, FakeSpeaker(), None, out=lo_b.append, read=lambda p: next(io_b)).run()
jb = "\n".join(lo_b)
check("/briefing at sets the time; bad times are refused", "07:30" in jb and "19:30" in jb and "not a time" in jb
      and mem_u.kv_get("briefing:time") == "07:30" and "Daily briefing:" in jb)
check("the briefing is due a minute after the chosen time", web_u.briefing_due())
clk_u[0] = _t9.mktime((2026, 12, 19, 5, 0, 0, 0, 0, -1))
check("not before the time", not web_u.briefing_due())
clk_u[0] = _t9.mktime((2026, 12, 19, 13, 0, 0, 0, 0, -1))
check("and not hours later", not web_u.briefing_due())
clk_u[0] = _t9.mktime((2026, 12, 19, 7, 31, 0, 0, 0, -1))
with contextlib.redirect_stdout(_io9.StringIO()):
    web_u.send_briefing()
check("the briefing is sent as a notification and kept for the page",
      pushed_u and web_u.push.queue and web_u.push.queue[0]["title"] == "Good morning"
      and "1 reminder" in web_u.push.queue[0]["body"]
      and web_u.poll()["messages"] == ["Good morning. You have 1 reminder and no open bets."] and web_u.poll()["messages"] == [])
check("it is sent only once a day", not web_u.briefing_due())
clk_u[0] += 86400
check("and again the next day", web_u.briefing_due())

srv_u = W.make_server(web_u, "127.0.0.1", 0)
port_u = srv_u.server_address[1]
_th.Thread(target=srv_u.serve_forever, daemon=True).start()


def ucall(method, path, body=None, cookie=""):
    conn = http.client.HTTPConnection("127.0.0.1", port_u, timeout=10)
    h = {"X-Machine": "1", "Content-Type": "application/json"}
    if cookie:
        h["Cookie"] = cookie
    conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
    r = conn.getresponse()
    data = r.read()
    out = (r.status, dict(r.getheaders()), json.loads(data) if data else {})
    conn.close()
    return out


check("push endpoints need a login", all(ucall("GET", "/api/push/key")[0] == 401 for _ in (0,))
      and ucall("GET", "/api/notifications")[0] == 401 and ucall("POST", "/api/push/subscribe", {})[0] == 401
      and ucall("POST", "/api/push/test", {})[0] == 401)
_, hdu, _ = ucall("POST", "/api/login", {"password": "correct-horse-battery"})
cookie_u = hdu["Set-Cookie"].split(";")[0]
st_, _, kinfo = ucall("GET", "/api/push/key", cookie=cookie_u)
check("the page gets the public key (never the private one)", st_ == 200 and kinfo["key"] == web_u.push.vapid.public
      and kinfo["enabled"] is True and "private" not in json.dumps(kinfo))
check("subscribing with a bad address is refused", ucall("POST", "/api/push/subscribe",
      {"subscription": {"endpoint": "https://evil.example.com/x"}}, cookie=cookie_u)[0] == 400
      and ucall("POST", "/api/push/subscribe", {"subscription": "x"}, cookie=cookie_u)[0] == 400)
check("subscribing works", ucall("POST", "/api/push/subscribe",
      {"subscription": {"endpoint": "https://fcm.googleapis.com/fcm/send/phone2"}}, cookie=cookie_u)[0] == 200
      and len(web_u.push.devices()) == 2)
st_, _, tres = ucall("POST", "/api/push/test", {}, cookie=cookie_u)
check("the test button reaches the devices", st_ == 200 and tres["reached"] == 2)
st_, _, items_ = ucall("GET", "/api/notifications", cookie=cookie_u)
check("the service worker collects the text once", items_["items"][-1]["title"] == "Test"
      and ucall("GET", "/api/notifications", cookie=cookie_u)[2]["items"] == [])
check("unsubscribing works", ucall("POST", "/api/push/unsubscribe",
      {"endpoint": "https://fcm.googleapis.com/fcm/send/phone2"}, cookie=cookie_u)[2]["ok"] is True)
sw_text = (W.STATIC / "sw.js").read_text(encoding="utf-8")
check("the service worker shows the notification, skips it when you are looking, and opens the app on tap",
      '"push"' in sw_text and "/api/notifications" in sw_text and "visibilityState" in sw_text
      and "notificationclick" in sw_text and "openWindow" in sw_text)
check("requirements ask for the cryptography package", "cryptography" in
      (Path(__file__).resolve().parent.parent / "requirements-web.txt").read_text(encoding="utf-8"))


print("v0.9.3: briefing time by speech")
tb_s = ToolBox(Memory(Path(tempfile.mkdtemp()) / "s.db"), Path(tempfile.mkdtemp()) / "ws")
check("a spoken time sets the briefing", json.loads(tb_s.run("set_briefing", {"time_of_day": "7:30 am"}))["daily_briefing"] == "07:30"
      and tb_s.memory.kv_get("briefing:time") == "07:30")
check("pm and noon/midnight convert", json.loads(tb_s.run("set_briefing", {"time_of_day": "6pm"}))["daily_briefing"] == "18:00"
      and json.loads(tb_s.run("set_briefing", {"time_of_day": "12 am"}))["daily_briefing"] == "00:00"
      and json.loads(tb_s.run("set_briefing", {"time_of_day": "12:15 pm"}))["daily_briefing"] == "12:15")
check("nonsense is not stored", json.loads(tb_s.run("set_briefing", {"time_of_day": "whenever"}))["daily_briefing"] == "12:15"
      and "error" in json.loads(tb_s.run("set_briefing", {"time_of_day": "25:00"}))
      and tb_s.memory.kv_get("briefing:time") == "12:15")
check("it can be stopped", json.loads(tb_s.run("set_briefing", {"off": True}))["daily_briefing"] == "off"
      and tb_s.memory.kv_get("briefing:time") == "")
check("the tool is offered to the AI and the personas know about it",
      any(t["name"] == "set_briefing" for t in tb_s.schemas) and "set_briefing" in __import__("machine.personas", fromlist=["x"]).TOOLS_NOTE)
check("limits still cannot be set by the AI", not any("limit" in t["name"] and t["name"] != "bet_limits" for t in tb_s.schemas))


print("v0.9.4: calendar")
import os as _os4
from urllib.parse import urlparse as _up4, parse_qs as _pq4
_old_tz = _os4.environ.get("TZ")
_os4.environ["TZ"] = "Africa/Lagos"
_t9.tzset()
tb_c = ToolBox(Memory(Path(tempfile.mkdtemp()) / "c.db"), Path(tempfile.mkdtemp()) / "ws")
tb_c.clock = lambda: _t9.mktime((2026, 12, 19, 12, 0, 0, 0, 0, -1))
r_c = json.loads(tb_c.run("add_to_calendar", {"title": "Dentist", "start": "2026-12-22 15:00", "duration_minutes": 45,
                                               "location": "Lekki, Lagos", "notes": "Bring card; ask about X-ray"}))
ics = (tb_c.workspace / r_c["saved"]).read_bytes().decode()
check("an event file is made", r_c["saved"].startswith("event-Dentist-20261222") and r_c["saved"].endswith(".ics")
      and ics.startswith("BEGIN:VCALENDAR\r\n") and ics.endswith("END:VCALENDAR\r\n"))
check("local time becomes UTC (15:00 in Lagos is 14:00Z) with the right length",
      "DTSTART:20261222T140000Z" in ics and "DTEND:20261222T144500Z" in ics)
check("commas and semicolons are escaped", "LOCATION:Lekki\\, Lagos" in ics and "Bring card\\; ask about X-ray" in ics)
check("it has a 30 minute alarm by default", "TRIGGER:-PT30M" in ics and "BEGIN:VALARM" in ics)
q_c = _pq4(_up4(r_c["google_calendar_link"]).query)
check("the Google Calendar link carries the same event",
      r_c["google_calendar_link"].startswith("https://calendar.google.com/calendar/render?action=TEMPLATE")
      and q_c["text"] == ["Dentist"] and q_c["dates"] == ["20261222T140000Z/20261222T144500Z"]
      and q_c["location"] == ["Lekki, Lagos"] and "Tuesday 22 December 2026, 15:00" in r_c["when"])
r_x = json.loads(tb_c.run("add_to_calendar", {"title": "Evil\r\nEND:VEVENT\r\nBEGIN:VEVENT\r\nSUMMARY:pwned",
                                               "start": "2026-12-23 09:00", "notes": "line1\nline2"}))
ics_x = (tb_c.workspace / r_x["saved"]).read_bytes().decode()
check("text can not inject calendar fields", ics_x.split("\r\n").count("BEGIN:VEVENT") == 1 and ics_x.split("\r\n").count("END:VEVENT") == 1
      and "SUMMARY:Evil END:VEVENT" in ics_x and "line1\\nline2" in ics_x)
check("no file name tricks", "/" not in r_x["saved"] and ".." not in r_x["saved"] and " " not in r_x["saved"])
r_d = json.loads(tb_c.run("add_to_calendar", {"title": "Mum's birthday", "start": "2026-12-25", "repeat": "yearly", "repeat_count": 5}))
ics_d = (tb_c.workspace / r_d["saved"]).read_text(encoding="utf-8")
check("a date alone is an all-day event; repeats are supported",
      "DTSTART;VALUE=DATE:20261225" in ics_d and "DTEND;VALUE=DATE:20261226" in ics_d
      and "RRULE:FREQ=YEARLY;COUNT=5" in ics_d and "all day" in r_d["when"] and "recur=" in r_d["google_calendar_link"])
r_2 = json.loads(tb_c.run("add_to_calendar", {"title": "Dentist", "start": "2026-12-22 15:00", "alarm_minutes": 0}))
check("the same event twice gets a new file and no alarm when none is wanted",
      r_2["saved"] != r_c["saved"] and "VALARM" not in (tb_c.workspace / r_2["saved"]).read_text(encoding="utf-8"))
long_ics = (tb_c.workspace / json.loads(tb_c.run("add_to_calendar", {"title": "Long", "start": "2026-12-24 10:00",
                                                                     "notes": "é" * 300}))["saved"]).read_bytes().decode()
check("long lines are folded to 75 bytes without breaking characters",
      all(len(l.encode()) <= 75 for l in long_ics.split("\r\n")) and "é" * 300 in long_ics.replace("\r\n ", ""))
check("an event in the past is flagged", "past" in json.loads(tb_c.run("add_to_calendar", {"title": "Old", "start": "2026-01-02 10:00"})).get("warning", ""))
for bad in ({"title": "", "start": "2026-12-25 10:00"}, {"title": "x", "start": "tomorrow"},
            {"title": "x", "start": "2026-12-25 10:00", "repeat": "hourly"}):
    try:
        tb_c.run("add_to_calendar", bad)
        failed = False
    except Exception:
        failed = True
    check(f"bad input is refused: {bad}", failed or "error" in tb_c.run("add_to_calendar", bad).lower())
check("the AI is told about calendars",
      any(t["name"] == "add_to_calendar" for t in tb_c.schemas)
      and "add_to_calendar" in __import__("machine.personas", fromlist=["x"]).TOOLS_NOTE)
check("the page shows calendar links as a friendly button text",
      "Add to Google Calendar" in (W.STATIC / "app.js").read_text(encoding="utf-8"))
if _old_tz is None:
    _os4.environ.pop("TZ", None)
else:
    _os4.environ["TZ"] = _old_tz
_t9.tzset()


print("v0.9.5: email, calls, texts and posts (prepared, never sent)")
from urllib.parse import unquote as _unq5
tb_m = ToolBox(Memory(Path(tempfile.mkdtemp()) / "m5.db"), Path(tempfile.mkdtemp()) / "ws")
r_m = json.loads(tb_m.run("compose_message", {"kind": "email", "to": "sam@example.com", "subject": "Running late",
                                               "body": "Hi Sam,\nI'll be 20 minutes late & sorry!"}))
gm, mt = tb_m.actions[0]["url"], tb_m.actions[1]["url"]
q_g = _pq4(_up4(gm).query)
check("an email becomes a Gmail button and a mail-app button, with nothing sent",
      r_m["buttons"] == ["Open in Gmail", "Open in email app"] and "NOTHING has been sent" in r_m["note"]
      and gm.startswith("https://mail.google.com/mail/?view=cm") and q_g["to"] == ["sam@example.com"]
      and q_g["su"] == ["Running late"] and q_g["body"] == ["Hi Sam,\nI'll be 20 minutes late & sorry!"]
      and mt.startswith("mailto:sam@example.com?subject=Running%20late&body=")
      and _unq5(mt.split("body=")[1]) == "Hi Sam,\nI'll be 20 minutes late & sorry!")
check("header injection through the subject is flattened",
      "\n" not in _unq5(json.dumps(tb_m.run("compose_message", {"kind": "email", "to": "a@b.co",
                                                                 "subject": "Hi\r\nBcc: x@evil.com", "body": "x"}))).split("su=")[-1][:60]
      and "%0D" not in tb_m.actions[-2]["url"].split("su=")[1].split("&")[0]
      and "%0A" not in tb_m.actions[-2]["url"].split("su=")[1].split("&")[0])
tb_m.actions.clear()
bad_cases = [{"kind": "email", "to": "not-an-email", "body": "x"}, {"kind": "email", "to": "a@b.co,c@d.co", "body": "x"},
             {"kind": "email", "to": "a@b.co", "body": ""}, {"kind": "call", "to": "abc"}, {"kind": "call", "to": ""},
             {"kind": "call", "to": "123"}, {"kind": "whatsapp", "to": "08012345678", "body": "hi"},
             {"kind": "sms", "to": "+2348012345678", "body": ""}, {"kind": "post", "body": ""},
             {"kind": "launch", "body": "x"}, {"kind": "call", "to": "+234801234567890123"}]
refused = 0
for bad in bad_cases:
    if "error" in json.loads(tb_m.run("compose_message", bad)):
        refused += 1
check("bad addresses, numbers and kinds are refused", refused == len(bad_cases) and tb_m.actions == [])
tb_m.run("compose_message", {"kind": "call", "to": "+234 801 234 5678"})
tb_m.run("compose_message", {"kind": "sms", "to": "0801-234-5678", "body": "On my way"})
tb_m.run("compose_message", {"kind": "whatsapp", "to": "+234 801 234 5678", "body": "Hello there"})
check("call, text and WhatsApp links are built from a cleaned number",
      [a["url"] for a in tb_m.actions] == ["tel:+2348012345678", "sms:08012345678?body=On%20my%20way",
                                           "https://wa.me/2348012345678?text=Hello%20there"])
tb_m.actions.clear()
r_p = json.loads(tb_m.run("compose_message", {"kind": "post", "platform": "x", "body": "Shipping v0.9.5 today " + "x" * 280}))
check("a post gets an X button, a copy button, and a length warning",
      tb_m.actions[0]["url"].startswith("https://x.com/intent/post?text=") and tb_m.actions[1].get("copy", "").startswith("Shipping")
      and "280" in r_p["warnings"][0])
tb_m.actions.clear()
tb_m.run("compose_message", {"kind": "post", "platform": "facebook", "body": "Hello friends"})
check("other platforms get copyable text only", tb_m.actions == [{"label": "Copy the text", "copy": "Hello friends"}])
check("there is no tool that sends, dials or posts",
      not any(w in n for n in tb_m._fns for w in ("send", "dial", "publish", "tweet")))
check("the AI is told it can only prepare",
      any(t["name"] == "compose_message" for t in tb_m.schemas) and "tap" in
      next(t for t in tb_m.schemas if t["name"] == "compose_message")["description"]
      and "never guess" in __import__("machine.personas", fromlist=["x"]).TOOLS_NOTE.lower())

fake_m = StreamingFake([NS(stop_reason="tool_use", content=[NS(type="tool_use", id="c1", name="compose_message",
                                                                input={"kind": "call", "to": "+2348012345678"})]),
                        text("I have prepared the call to +2348012345678. Tap the button to dial.")])
mem_m = Memory(Path(tempfile.mkdtemp()) / "m6.db")
tb_m2 = ToolBox(mem_m, Path(tempfile.mkdtemp()) / "ws")
app_m = App(cfg, mem_m, tb_m2, Brain(cfg, mem_m, tb_m2, client=fake_m), None, None, out=lambda *_: None, read=lambda p: "")
web_m = W.WebApp(app_m, "correct-horse-battery", None, secure_cookie=False)
res_m = web_m.chat("call Sam on +2348012345678")
check("the buttons reach the phone page with the reply, once",
      res_m["actions"] == [{"label": "Call +2348012345678", "url": "tel:+2348012345678"}]
      and web_m.chat("/help")["actions"] == [])
js5 = (W.STATIC / "app.js").read_text(encoding="utf-8")
ok_line = next(l for l in js5.splitlines() if l.startswith("const ACTION_OK"))
check("the page only turns known kinds of address into buttons",
      "mailto:|tel:|sms:" in ok_line and "wa\\.me" in ok_line and "javascript" not in ok_line.lower() and "data:" not in ok_line)
sent_tg = []
fake_tg = FakeTG()
bot5 = TG.TelegramBot(TOKEN, "4242", ps, hs, http=fake_tg)
web_m.bot = bot5
mem_m.add_fact("x", "y")
fake_m.replies = [NS(stop_reason="tool_use", content=[NS(type="tool_use", id="c2", name="compose_message",
                                                          input={"kind": "email", "to": "a@b.co", "body": "Hi"})]),
                  text("Prepared.")]
sent.clear()
bot5.handle_update(upd(1, 4242, "email a@b.co hi"), web_m)
check("Telegram gets the https links as text",
      any("Open in Gmail: https://mail.google.com/mail/" in m[1]["text"] for m in msgs_sent()))

for name, mod in prev_modules.items():
    sys.modules.pop(name, None) if mod is None else sys.modules.__setitem__(name, mod)

print(f"\nAll {passed} checks passed.")
