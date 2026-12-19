"""Application shell: typed chat, voice chat and the slash commands."""
from __future__ import annotations

import json
import os
import re
import threading
import time

from .personas import PERSONAS
from .router import match_name_wake, parse_rename, route
from .engines import tracker
from .actions import parse_apps, when_text
from .providers import strip_sources
from .wakeword import persona_for
from .voice import (clean_for_speech, download_piper_voices, find_piper_module, list_piper_voices,
                    piper_voice_name)

HELP = """Talking
  Just type. Or say it in plain words: "let me talk to guardian", "switch to the machine",
  "I want the one who knows about God", "hey jarvis". The personality changes by itself.
  The AI can also switch on its own when the conversation turns to science/philosophy or a plan review.

Commands
  /wake                  stay quiet until you say hey jarvis, then listen (Ctrl+C to stop)
  /listen                always listening: wakes when a sentence starts with a name (Guardian, Saint ...)
  /voice                 talk with your microphone (say "stop listening" to leave, or press Ctrl+C)
  /speak on|off          have typed replies read aloud too
  /add <path>            copy a file (pdf, image, doc...) into the workspace so I can read it
  /workspace             open the workspace folder (where files I create appear)
  /pushmemory, /pullmemory  share memory with the phone app through the free cloud store
  /cost                  what this session, this month and all time have cost
  /bets                  your bet tracker: profit, ROI, open bets (tell me about bets in plain words to log them)
  /limits [daily|weekly|bet <amount>|off]  your own betting limits (lowering is instant; raising waits 24 h)
  /settle                check your open bets against real results (asks you before settling anything)
  /reminders             pending reminders and timers (just say: remind me at 5 pm to ...)
  /briefing              morning briefing: reminders, bets, weather, today's fixtures
  /briefing at 07:30     the phone app sends it as a notification every day at that time (/briefing off stops it)
  /screen [question]     I look at your screen (it is sent to the AI service)
  /name <persona> <name> give a personality a human name (or just say: "Guardian, your name is Saint Michael")
                         /name guardian clear removes it; /names lists them
  /voices                list the voices (natural Piper ones and Windows ones)
  /getvoices [list]      download the natural voices (needs: pip install -r requirements-piper.txt)
  /search [on|off]       live web search (OpenAI only); the AI uses it only when a question needs it
  /provider [name]       show or switch the AI: anthropic (Claude) or openai (ChatGPT API)
  /models [name]         list the OpenAI models your key can use, or switch to one for this session
  /reasoning [level]     OpenAI thinking effort: low (fast, cheap), medium, high, or default
  /personas              list personalities and their voices
  /persona <name>        switch personality (jarvis, tars, machine, guardian, sage, critic)
  /set humor 70          change a setting (humor, honesty), 0-100
  /memory                show what I have learned about you
  /forget <id>           delete one memory
  /reflect               learn from this session right now
  /tool <name> {json}    run a tool directly, no API needed
                         e.g. /tool blackjack_advice {"player":["10","6"],"dealer":"10"}
  /clear                 wipe saved conversation history (keeps memories)
  /help                  this list
  /quit                  exit (I reflect on the session first)
"""

EXIT_VOICE = re.compile(
    r"^\W*(?:(?:ok|okay|alright|all\s+right|well|hey)\W+)?(?:goodbye|good\s?bye|bye|stop\s+listening"
    r"|exit\s+voice(?:\s+mode)?"
    r"|voice\s+off|shut\s+down|go\s+to\s+sleep|that'?s\s+all)\b", re.I)
# "bye" or "goodbye" at the start of any sentence ("I can't do that. Okay, bye. I will do that after.")
EXIT_ANYWHERE = re.compile(
    r"(?:^|[.!?]\s+)\W*(?:(?:ok|okay|alright|all\s+right|well|hey)\W+)?(?:goodbye|good\s?bye|bye)\b", re.I)


def is_exit(text: str) -> bool:
    return bool(EXIT_VOICE.match(text) or EXIT_ANYWHERE.search(text))


class App:
    def __init__(self, cfg, memory, tools, brain=None, speaker=None, listener_factory=None,
                 out=print, read=input, wake_factory=None):
        self.cfg, self.memory, self.tools, self.brain = cfg, memory, tools, brain
        self.speaker = speaker
        self.listener_factory, self.listener = listener_factory, None
        self.out, self.read = out, read
        self.speak_replies = False
        self.on_text = None                  # set by the phone server to stream the answer as it is written
        self.last_reply = ""                 # the latest answer, without the status lines (the phone app speaks it)
        self.wake_factory, self.wake = wake_factory, None
        self._speak_lock = threading.Lock()
        self._stop_reminders = threading.Event()
        self._reminder_thread = None
        tools.notify = out
        tools.confirm = self._confirm
        tools.extra_apps = parse_apps(getattr(cfg, "apps", ""))

    # ---- helpers ------------------------------------------------------------------
    def _say(self, text: str, spoken_clean: bool = True) -> None:
        if self.speaker is not None and text:
            with self._speak_lock:
                self.speaker.speak(clean_for_speech(strip_sources(text)) if spoken_clean else text,
                                   self.brain.persona)

    def _announce_persona(self, name: str) -> None:
        custom = self.brain.names.get(name) if self.brain is not None else None
        self.out(f"[persona: {PERSONAS[name]['title']}" + (f", called {custom}" if custom else "") + "]")

    # ---- asking the user yes or no (before opening anything) -------------------------
    def _confirm(self, prompt: str) -> bool:
        yes = re.compile(r"\W*(?:yes|yeah|yep|yup|sure|ok|okay|do it|go ahead|please do|affirmative)\b", re.I)
        if self.brain is not None and self.brain.voice and self.listener is not None:
            self._say(prompt + " Say yes or no.", spoken_clean=False)
            try:
                heard = self.listener.listen() or ""
            except KeyboardInterrupt:
                raise
            except Exception:
                return False
            self.out(f"you (voice)> {heard}")
            return bool(yes.match(heard))
        try:
            return self.read(f"{prompt} (y/n) ").strip().lower() in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            return False

    # ---- reminders: a small timer thread checks every few seconds ----------------------
    def deliver_reminders(self) -> list:
        due = self.memory.take_due_reminders()
        for r in due:
            self.out(f"\n[REMINDER] {r['text']}")
            if self.speaker is not None and getattr(self.speaker, "available", False):
                with self._speak_lock:
                    self.speaker.speak(f"Reminder. {clean_for_speech(r['text'])}",
                                       self.brain.persona if self.brain is not None else "jarvis")
        return due

    def start_reminders(self, interval: float = 5.0) -> None:
        self.deliver_reminders()                      # anything that came due while the app was closed
        if self._reminder_thread is not None:
            return

        def loop():
            while not self._stop_reminders.wait(interval):
                try:
                    self.deliver_reminders()
                except Exception:
                    pass
        self._reminder_thread = threading.Thread(target=loop, daemon=True, name="reminders")
        self._reminder_thread.start()

    def stop_reminders(self) -> None:
        self._stop_reminders.set()

    @staticmethod
    def _api_error(exc: Exception, provider: str = "anthropic") -> str:
        text = str(exc)
        low = text.lower()
        status = getattr(exc, "status_code", None)
        head = f"Error talking to the API: {text}"
        kind = type(exc).__name__.lower()
        if "connection" in kind or "timeout" in kind:
            return head + "\nCould not reach the internet or the API. Check your connection and try again."
        if provider == "openai":
            if status == 401 or "incorrect api key" in low or "invalid_api_key" in low:
                return (head + "\nAuthentication failed: OpenAI rejected your key. Check OPENAI_API_KEY in .env "
                        "(no quotes or spaces, and restart the app after editing), and that it is an API key "
                        "from platform.openai.com/api-keys. A ChatGPT login or a ChatGPT Plus subscription "
                        "is not an API key.")
            if ("insufficient_quota" in low or "credit_balance_exhausted" in low
                    or (status in (402, 429) and "quota" in low)):
                return (head + "\nYour OpenAI credits or quota ran out. Check platform.openai.com/account/billing. "
                        "Prepaid credits expire one year after purchase, so credits bought a while ago may be gone.")
            if (status == 404 or "model_not_found" in low
                    or ("model" in low and ("does not exist" in low or "not found" in low))):
                return (head + "\nThat model is not available to this key. Run /models to see what is, then set "
                        "MACHINE_OPENAI_MODEL in .env (or type /models <name> to try one right now).")
            return head
        if status == 401 or text.startswith("401") or "authentication_error" in text:
            return (head + "\nAuthentication failed: the API rejected your key. Check ANTHROPIC_API_KEY in .env "
                    "(no quotes or spaces, and restart the app after editing), and that it is an API key "
                    "from platform.claude.com, not a claude.ai login or Claude Code token.")
        return head

    def _provider_name(self) -> str:
        return self.brain.provider if self.brain is not None else "anthropic"

    def _provider_command(self, rest: str) -> None:
        if self.brain is None:
            self.out("No AI is connected yet. Put a real key in .env and restart.")
            return
        have = [n for n, k in (("anthropic", self.cfg.api_key), ("openai", self.cfg.openai_api_key)) if k]
        if not rest:
            self.out(f"Provider: {self.brain.provider} ({self.brain.model}). Keys found for: "
                     f"{', '.join(have) or 'none'}.")
            self.out("Switch with /provider openai or /provider anthropic.")
            return
        try:
            self.brain.switch_provider(rest)
            self.out(f"Now using {self.brain.provider} ({self.brain.model}).")
        except ImportError:
            self.out("That provider's package is missing. Run:  pip install -r requirements.txt")
        except ValueError as exc:
            self.out(str(exc))

    REASONING_LEVELS = ("none", "low", "medium", "high", "xhigh", "max")

    def _reasoning_command(self, rest: str) -> None:
        client = getattr(self.brain, "client", None)
        if not hasattr(client, "reasoning"):
            self.out("Reasoning effort applies to the OpenAI provider. Use /provider openai first.")
            return
        level = rest.strip().lower()
        if not level:
            self.out(f"Reasoning effort: {client.reasoning or 'default (the model decides)'}.")
            self.out("Change it with /reasoning low, medium, high or default. "
                     "(none works on Terra and Luna only.) Put MACHINE_OPENAI_REASONING in .env to keep it.")
        elif level == "default":
            client.reasoning = None
            self.out("Reasoning effort: default (the model decides).")
        elif level in self.REASONING_LEVELS:
            client.reasoning = level
            self.out(f"Reasoning effort: {level}. Lower is faster and cheaper; higher thinks harder.")
        else:
            self.out("Usage: /reasoning low | medium | high | default")

    def _search_command(self, rest: str) -> None:
        client = getattr(self.brain, "client", None)
        if not hasattr(client, "web_search"):
            self.out("Live web search works with the OpenAI provider. Use /provider openai first.")
            return
        arg = rest.strip().lower()
        if arg in ("on", "off"):
            client.web_search = arg == "on"
        elif arg:
            self.out("Usage: /search on   or   /search off")
            return
        state = "on" if client.web_search else "off"
        self.out(f"Live search: {state}. The AI searches only when a question needs fresh facts "
                 f"(up to {client.max_searches} per question). Each search costs about 1 cent plus tokens.")

    def _getvoices_command(self, rest: str) -> None:
        module = find_piper_module()
        if module is None:
            self.out("The natural voices need Piper. Run:  pip install -r requirements-piper.txt  then /getvoices")
            return
        if rest.strip() == "list":
            try:
                self.out(list_piper_voices(module))
            except Exception as exc:
                self.out(f"Could not list voices: {exc}")
            return
        names = []
        for key, p in PERSONAS.items():
            n = piper_voice_name(key, {k: v["voice"] for k, v in PERSONAS.items()})
            if n and n not in names:
                names.append(n)
        voices_dir = self.cfg.data_dir / "voices"
        self.out(f"Downloading {len(names)} voices (about 60 MB each) to {voices_dir} ...")
        failed = 0
        for name, ok, msg in download_piper_voices(names, voices_dir, module):
            self.out(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({msg})" if msg else ""))
            failed += not ok
        if failed:
            self.out("Some voices failed. Type /getvoices list to see the exact names available, then set "
                     "MACHINE_PIPER_<PERSONA>=<name> in .env (for example MACHINE_PIPER_GUARDIAN) and retry.")
        else:
            self.out("Done. Restart the app to hear them.")

    def _add_command(self, rest: str) -> None:
        import shutil
        from pathlib import Path
        raw = rest.strip().strip('"').strip("'")
        if not raw:
            self.out('Usage: /add C:\\Users\\you\\Downloads\\file.pdf   (copies it into the workspace folder)')
            return
        src = Path(raw).expanduser()
        if not src.is_file():
            self.out(f"I can't find a file at {src}. Check the path (you can drag the file into this window).")
            return
        dest = self.tools.workspace / src.name
        n = 1
        while dest.exists():
            n += 1
            dest = self.tools.workspace / f"{src.stem}-{n}{src.suffix}"
        shutil.copy2(src, dest)
        self.out(f"Added {dest.name}. Now say, for example: read {dest.name}  or  look at {dest.name}.")

    def _workspace_command(self) -> None:
        path = self.tools.workspace
        self.out(f"Workspace folder: {path}")
        files = sorted(p.name for p in path.iterdir() if p.is_file())[:20]
        for name in files:
            self.out(f"  {name}")
        if not files:
            self.out("  (empty)")
        if os.name == "nt":
            try:
                os.startfile(path)          # noqa: S606  opens Explorer
            except OSError:
                pass

    def _sync_command(self, push: bool) -> None:
        from .sync import make_store, snapshot, write_snapshot
        try:
            store = make_store(self.cfg)
        except ValueError as exc:
            self.out(str(exc))
            return
        if store is None:
            self.out("Cloud memory is not set up. Add DATABASE_URL (your Neon connection string) to .env and run "
                     "pip install -r requirements-cloud.txt (see PHONE-SETUP.md, step 2).")
            return
        try:
            if push:
                store.save(snapshot(self.memory))
                self.out("Uploaded this PC's memory to the cloud. The phone app will use it the next time it starts.")
            else:
                data = store.load()
                if not data:
                    self.out("Nothing is saved in the cloud yet.")
                    return
                target = self.cfg.data_dir / "machine.db.pulled"
                write_snapshot(data, target)
                self.out("Downloaded the cloud memory. Restart the app to use it (this PC's current memory is "
                         "kept as machine.db.bak).")
        except Exception as exc:
            self.out(f"Cloud memory failed: {exc}")

    def _cost_command(self) -> None:
        if self.brain is None:
            self.out("Nothing has been spent: no AI is connected.")
            return
        self.out(self.brain.meter.summary())

    def _bets_command(self) -> None:
        bets = self.memory.list_bets("all", 100000)
        if not bets:
            self.out("No bets tracked yet. Tell me about a bet in plain words, e.g. "
                     "'I put 5 dollars on Arsenal to win at 1.8'.")
            return
        rep = tracker.report(bets)
        self.out(f"Settled: {rep['settled']}  won {rep['wins']}  lost {rep['losses']}  void {rep['void']}  "
                 f"open {rep['open']} (stake {rep['open_stake']})")
        if rep["settled"]:
            self.out(f"Staked {rep['staked']}  profit {rep['profit']}  ROI {rep['roi_pct']}%  "
                     f"hit rate {rep['hit_rate_pct']}%  average odds {rep['average_odds']}")
            self.out(f"Longest winning run {rep['longest_win_streak']}, longest losing run {rep['longest_losing_streak']}")
        if "expected_profit_from_estimates" in rep:
            self.out(f"My estimates predicted {rep['expected_wins']} wins and {rep['expected_profit_from_estimates']} "
                     f"profit on {rep['with_probability_estimates']} bets; you got {rep['actual_wins']} wins and "
                     f"{rep['actual_profit_same_bets']}.")
        self.out(rep["verdict"])
        for b in self.memory.list_bets("open", 10):
            self.out(f"  open #{b['id']}  {b['match']} - {b['selection']} @ {b['odds']}  stake {b['stake']}")

    def _briefing_command(self, rest: str) -> None:
        rest = rest.strip().lower()
        if not rest:
            self.converse("Good morning. Give me my briefing.")
            return
        if rest in ("off", "stop", "clear"):
            self.memory.kv_set("briefing:time", "")
            self.out("The daily briefing is off.")
            return
        m = re.fullmatch(r"(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", rest)
        if not m:
            at = self.memory.kv_get("briefing:time")
            self.out(f"Daily briefing: {at or 'off'}. Set it with /briefing at 07:30, stop it with /briefing off, "
                     "or just /briefing to hear it now.")
            return
        hour, minute, ampm = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        if ampm:
            hour = hour % 12 + (12 if ampm == "pm" else 0)
        if hour > 23 or minute > 59:
            self.out("That is not a time. Try /briefing at 07:30")
            return
        self.memory.kv_set("briefing:time", f"{hour:02d}:{minute:02d}")
        self.out(f"Done. The phone app will send your briefing every day at {hour:02d}:{minute:02d}, in the time zone "
                 "your phone reports. It needs notifications switched on in the phone app (Settings).")

    def _limits_command(self, rest: str) -> None:
        limits = self.tools.limits
        parts = rest.split()
        if not parts:
            self.out("Your betting limits (amounts in your own currency):")
            self.out(limits.summary())
            self.out("Set one:  /limits daily 20   /limits weekly 60   /limits bet 10   (add 'off' instead of a number "
                     "to remove it). Lowering applies now; raising or removing waits 24 hours.")
            return
        kind = parts[0].lower()
        kind = {"day": "daily", "week": "weekly", "stake": "bet", "perbet": "bet"}.get(kind, kind)
        if len(parts) < 2:
            self.out("Usage: /limits daily 20   (or weekly, bet)")
            return
        try:
            self.out(limits.set(kind, parts[1]))
        except ValueError as exc:
            self.out(str(exc))

    def _settle_command(self) -> None:
        if not self.memory.list_bets("open", 1):
            self.out("You have no open bets.")
            return
        self.converse("Check my open bets against the real final results. Use bets_to_check, search the web for each "
                      "match, tell me what you found with the source and propose won, lost or void. Do not settle "
                      "anything until I confirm.")

    def _reminders_command(self, rest: str) -> None:
        if rest.startswith("cancel") and rest.split()[-1].isdigit():
            self.out("Cancelled." if self.memory.cancel_reminder(int(rest.split()[-1])) else "No such reminder.")
            return
        pending = self.memory.pending_reminders()
        if not pending:
            self.out("No reminders. Say: remind me at 5 pm to call mum   or   set a timer for 10 minutes.")
        for r in pending:
            self.out(f"  #{r['id']}  {when_text(r['due'])}  {r['text']}")
        if pending:
            self.out("Cancel one with /reminders cancel <id>.")

    def _name_command(self, rest: str) -> None:
        if self.brain is None:
            self.out("Needs an AI connected.")
            return
        persona, _, name = rest.strip().partition(" ")
        if not persona:
            self.out("Usage: /name guardian Saint Michael     (or  /name guardian clear)")
            return
        persona = persona.lower()
        try:
            self.brain.set_name(persona, "" if name.strip().lower() in ("clear", "none", "reset") else name)
        except (KeyError, ValueError) as exc:
            self.out(str(exc))
            return
        now = self.brain.names.get(persona)
        self.out(f"{persona} is now called {now}. Say 'let me talk to {now}'. Restart voice mode so the "
                 "microphone learns the name." if now else f"{persona} has its original name back.")

    def _names_command(self) -> None:
        if self.brain is None:
            self.out("Needs an AI connected.")
            return
        for key in PERSONAS:
            self.out(f"  {key:9} {self.brain.names.get(key) or '(no custom name)'}")
        self.out("Change one with /name <persona> <name>.")

    def _models_command(self, rest: str) -> None:
        if self.brain is None or self.brain.provider != "openai":
            self.out("This works while the OpenAI provider is active. Use /provider openai first.")
            return
        if rest:
            self.brain.model = rest
            self.out(f"Model for this session: {rest}. Put MACHINE_OPENAI_MODEL={rest} in .env to keep it.")
            return
        try:
            ids = self.brain.client.list_models()
        except Exception as exc:
            self.out(self._api_error(exc, self.brain.provider))
            return
        self.out("Models your OpenAI key can use:" if ids else "No chat models found for this key.")
        for model_id in ids:
            self.out(f"  {model_id}{'   <- current' if model_id == self.brain.model else ''}")
        self.out("Switch now with /models <name>, or set MACHINE_OPENAI_MODEL in .env.")

    # ---- one conversational turn ----------------------------------------------------
    def converse(self, text: str, spoken: bool = False) -> None:
        if self.brain is None:
            self.out("I need an API key to think. Offline tools: /tool, /memory, /help.")
            return
        talk = spoken or self.speak_replies
        renamed = parse_rename(text, self.brain.names, self.brain.persona)
        if renamed:
            persona, name = renamed
            self.brain.set_name(persona, name)
            note = (f"Done: {persona} is now called {name}. Say 'let me talk to {name}' any time. "
                    f"(To undo: /name {persona} clear)")
            self.out(note)
            self.last_reply = note
            if talk:
                self._say(f"Understood. I'm {name} now." if persona == self.brain.persona else note,
                          spoken_clean=False)
            return
        r = route(text, self.brain.names)
        if r:
            self.brain.set_persona(r.persona)
            self._announce_persona(r.persona)
            greeting = self.brain.greeting(r.persona)
            self.out(f"{r.persona}> {greeting}")
            self.last_reply = greeting
            if talk:
                self._say(greeting, spoken_clean=False)
            if not r.forward:
                return
        before = self.brain.persona
        reply = self.brain.ask(text, on_text=self.on_text) if self.on_text else self.brain.ask(text)
        if self.brain.persona != before:
            self._announce_persona(self.brain.persona)
        self.out(f"\n{self.brain.persona}> {reply}")
        self.last_reply = reply
        warning = self.brain.meter.warning()
        if warning:
            self.out(f"[{warning}]")
        if talk:
            self._say(reply)

    # ---- voice ------------------------------------------------------------------------
    def _start_listener(self) -> bool:
        if self.brain is None:
            self.out("Voice needs an AI connected (an API key in .env).")
            return False
        if self.listener_factory is None:
            self.out("Voice is not set up.")
            return False
        if self.listener is None:
            try:
                self.listener = self.listener_factory()
                self.out("Loading the speech model (the first run downloads it, about 150 MB)...")
                self.listener.prepare()
            except ImportError as exc:
                self.listener = None
                self.out(f"Voice packages are missing ({exc}).")
                self.out("Run:  pip install -r requirements-voice.txt")
                return False
            except Exception as exc:
                self.listener = None
                self.out(f"Could not start voice: {exc}")
                return False
        return True

    def _start_wake(self) -> bool:
        if self.wake is None:
            if self.wake_factory is None:
                self.out("The wake word is not set up.")
                return False
            try:
                self.wake = self.wake_factory()
                self.out("Loading the wake word model (the first run downloads it)...")
                self.wake.prepare()
            except ImportError as exc:
                self.wake = None
                self.out(f"The wake word package is missing ({exc}).")
                self.out("Run:  pip install -r requirements-wake.txt")
                return False
            except Exception as exc:
                self.wake = None
                self.out(f"Could not start the wake word: {exc}")
                return False
        return True

    def _voice_conversation(self, wake: bool) -> str:
        """Listen and answer until you say goodbye. Returns 'exit', 'idle' (silence, wake mode) or 'quit'."""
        failures = 0
        while True:
            self.out("(listening...)")
            try:
                heard = self.listener.listen()
                failures = 0
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                failures += 1
                self.out(f"Microphone or speech error: {exc}")
                if failures >= 3:
                    self.out("Giving up on voice. Check your microphone, or try MACHINE_MIC in .env.")
                    return "quit"
                continue
            if not heard:
                if wake:
                    return "idle"
                continue
            self.out(f"you (voice)> {heard}")
            if is_exit(heard):
                self._say("Going quiet.", spoken_clean=False)
                return "exit"
            try:
                self.converse(heard, spoken=True)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                self.out(self._api_error(exc, self._provider_name()))

    def _name_listen(self) -> None:
        """Always listening: ignore everything until an utterance starts with a personality's name."""
        names = self.brain.names
        self.out("(listening for a name: " + ", ".join(sorted({*(PERSONAS), *names.values()})) +
                 ' - say for example "Guardian, what is the score?". Ctrl+C to stop)')
        failures = 0
        while True:
            try:
                heard = self.listener.listen()
                failures = 0
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                failures += 1
                self.out(f"Microphone or speech error: {exc}")
                if failures >= 3:
                    return
                continue
            if not heard:
                continue
            hit = match_name_wake(heard, self.brain.names)
            if hit is None:
                continue                                   # not for me
            persona, rest = hit
            self.brain.set_persona(persona)
            self.out(f"[heard {self.brain.display_name(persona)}: {PERSONAS[persona]['title']}]")
            if len([w for w in rest.split() if w]) >= 2:
                self.out(f"you (voice)> {rest}")
                if is_exit(rest):
                    continue
                try:
                    self.converse(rest, spoken=True)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    self.out(self._api_error(exc, self._provider_name()))
                if self._voice_conversation(True) == "quit":
                    return
            else:
                self._say("Yes?", spoken_clean=False)
                if self._voice_conversation(True) == "quit":
                    return

    def voice_loop(self, wake: bool = False, by_name: bool = False) -> None:
        if not self._start_listener():
            return
        if wake and not self._start_wake():
            return
        self.brain.voice = True
        try:
            if by_name:
                self._name_listen()
                return
            if not wake:
                self.out('Voice mode on. Talk to me. Say "stop listening" or press Ctrl+C to go back to typing.')
                greeting = self.brain.greeting(self.brain.persona)
                self.out(f"{self.brain.persona}> {greeting}")
                self._say(greeting, spoken_clean=False)
                self._voice_conversation(False)
                return
            names = ", ".join(n.replace("_", " ") for n in self.wake.names)
            while True:
                self.out(f'(waiting for "{names}"... press Ctrl+C to stop)')
                word = self.wake.wait()
                if word is None:
                    break
                persona = persona_for(word, self.brain.persona)
                self.brain.set_persona(persona)
                self.out(f"[wake: {word.replace('_', ' ')} -> {PERSONAS[persona]['title']}]")
                self._say("Yes?", spoken_clean=False)
                if self._voice_conversation(True) == "quit":
                    break
        except KeyboardInterrupt:
            self.out("\n(voice mode stopped)")
        finally:
            self.brain.voice = False

    # ---- slash commands ------------------------------------------------------------------
    def command(self, line: str) -> bool:
        """Run a /command. Returns False when the user wants to quit."""
        cmd, _, rest = line[1:].partition(" ")
        rest = rest.strip()
        if cmd in ("quit", "exit"):
            return False
        if cmd == "help":
            self.out(HELP)
        elif cmd == "personas":
            for key, p in PERSONAS.items():
                v = p["voice"]
                called = self.brain.names.get(key) if self.brain is not None else None
                self.out(f"  {key:9} {p['title']}   [{v['gender'].lower()}, {v['culture']}]"
                         + (f"   called {called}" if called else ""))
        elif cmd == "persona":
            if self.brain is None:
                self.out("Needs an API key.")
            else:
                try:
                    self.brain.set_persona(rest)
                    self.out(f"Persona: {PERSONAS[rest]['title']}")
                except KeyError as exc:
                    self.out(str(exc))
        elif cmd == "set":
            try:
                key, value = rest.split()
                self.brain.set_setting(key, int(value))
                self.out(f"Settings: {self.brain.settings}")
            except (ValueError, KeyError, AttributeError) as exc:
                self.out(f"Usage: /set humor 70  ({exc})")
        elif cmd == "memory":
            facts = self.memory.list_facts()
            if not facts:
                self.out("Nothing learned yet.")
            for f in facts:
                self.out(f"  [{f['id']}] ({f['category']}) {f['content']}")
        elif cmd == "forget":
            self.out("Forgotten." if rest.isdigit() and self.memory.forget(int(rest)) else "No such id.")
        elif cmd == "reflect":
            if self.brain is None:
                self.out("Needs an API key.")
            else:
                self.out(f"Saved {self.brain.reflect()} new memories.")
        elif cmd == "tool":
            name, _, raw = rest.partition(" ")
            if not name:
                self.out("Usage: /tool <name> {json}.  Tools: " + ", ".join(t["name"] for t in self.tools.schemas))
                return True
            try:
                args = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError as exc:
                self.out(f"Bad JSON: {exc}")
                return True
            self.out(json.dumps(json.loads(self.tools.run(name, args)), indent=2))
        elif cmd == "clear":
            self.memory.clear_turns()
            if self.brain:
                self.brain.history.clear()
            self.out("History cleared.")
        elif cmd == "provider":
            self._provider_command(rest)
        elif cmd == "models":
            self._models_command(rest)
        elif cmd == "reasoning":
            self._reasoning_command(rest)
        elif cmd == "pushmemory":
            self._sync_command(True)
        elif cmd == "pullmemory":
            self._sync_command(False)
        elif cmd == "cost":
            self._cost_command()
        elif cmd == "bets":
            self._bets_command()
        elif cmd == "limits":
            self._limits_command(rest)
        elif cmd == "settle":
            self._settle_command()
        elif cmd == "reminders":
            self._reminders_command(rest)
        elif cmd == "name":
            self._name_command(rest)
        elif cmd == "names":
            self._names_command()
        elif cmd == "briefing":
            self._briefing_command(rest)
        elif cmd == "screen":
            self.converse("Look at my screen. " + rest)
        elif cmd == "add":
            self._add_command(rest)
        elif cmd == "workspace":
            self._workspace_command()
        elif cmd == "search":
            self._search_command(rest)
        elif cmd == "getvoices":
            self._getvoices_command(rest)
        elif cmd == "voice":
            self.voice_loop()
        elif cmd == "wake":
            self.voice_loop(wake=True)
        elif cmd == "listen":
            self.voice_loop(by_name=True)
        elif cmd == "speak":
            if rest not in ("on", "off"):
                self.out("Usage: /speak on   or   /speak off")
            elif rest == "on" and not getattr(self.speaker, "available", False):
                self.out("No text-to-speech engine found on this system.")
            else:
                self.speak_replies = rest == "on"
                self.out(f"Spoken replies: {rest}")
        elif cmd == "voices":
            self.out(self.speaker.list_voices() if self.speaker else "No speech engine.")
        else:
            self.out("Unknown command. /help lists them.")
        return True

    # ---- main loops --------------------------------------------------------------------------
    def run(self, start_voice: bool = False, start_wake: bool = False, start_listen: bool = False) -> None:
        self.out("THE MACHINE online. Type /help for commands.")
        self.start_reminders()
        if start_listen:
            self.voice_loop(by_name=True)
        elif start_wake:
            self.voice_loop(wake=True)
        elif start_voice:
            self.voice_loop()
        while True:
            try:
                line = self.read("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.out("")
                break
            if not line:
                continue
            if line.startswith("/"):
                if not self.command(line):
                    break
                continue
            try:
                self.converse(line)
            except Exception as exc:  # network, auth, rate limit...
                self.out(self._api_error(exc, self._provider_name()))
        self.finish()

    def finish(self) -> None:
        self.stop_reminders()
        if self.brain is not None and len(self.brain.session_turns) >= 3:
            try:
                self.out("Learning from this session...")
                self.out(f"Saved {self.brain.reflect()} new memories.")
            except Exception as exc:
                self.out(f"(Could not reflect: {exc})")
        self.out("Offline.")


def build_app() -> App:
    from .config import Config, describe_key, describe_openai_key
    from .memory import Memory
    from .providers import resolve_provider
    from .tools import ToolBox
    from .voice import Listener, make_speaker, make_stt
    from .wakeword import WakeDetector, parse_words

    cfg = Config.load()
    from .sync import apply_pulled
    note = apply_pulled(cfg.data_dir / "machine.db")
    if note:
        print(note)
    memory = Memory(cfg.data_dir / "machine.db")
    tools = ToolBox(memory, cfg.workspace_dir)

    if cfg.api_key:
        summary, warnings = describe_key(cfg.api_key)
        print(f"Anthropic key loaded: {summary}")
        for w in warnings:
            print(f"  WARNING: {w}")
        for var in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
            if os.environ.get(var):
                print(f"  Note: ignoring {var} from your Windows environment (using {cfg.base_url}).")
    if cfg.openai_api_key:
        summary, warnings = describe_openai_key(cfg.openai_api_key)
        print(f"OpenAI key loaded: {summary}")
        for w in warnings:
            print(f"  WARNING: {w}")

    brain = None
    provider = resolve_provider(cfg)
    if provider is None:
        if cfg.provider == "openai":
            print("MACHINE_PROVIDER=openai, but OPENAI_API_KEY is empty. Put your key in .env and restart.")
        elif cfg.provider == "anthropic":
            print("MACHINE_PROVIDER=anthropic, but ANTHROPIC_API_KEY is empty. Put your key in .env and restart.")
        else:
            print("No API key found. Run  notepad .env  and replace a 'paste-your-...' placeholder with a real")
            print("ANTHROPIC_API_KEY or OPENAI_API_KEY, save the file, then start the app again.")
        print("(Offline tools still work: try /tool or /help.)")
    else:
        try:
            from .brain import Brain
            brain = Brain(cfg, memory, tools)
            print(f"Using {brain.provider}: {brain.model}")
        except ImportError:
            print(f"The '{provider}' package is missing. Run:  pip install -r requirements.txt")

    speaker = make_speaker(cfg.data_dir / "tts", {k: p["voice"] for k, p in PERSONAS.items()},
                           voices_dir=cfg.data_dir / "voices")
    hints = " ".join(brain.names.values()) if brain is not None else ""
    factory = lambda: Listener(make_stt(cfg.stt_backend, cfg.stt_model, hints), device=cfg.mic_device)  # noqa: E731
    wake = lambda: WakeDetector(parse_words(cfg.wake_words), cfg.wake_threshold, cfg.wake_model,   # noqa: E731
                                cfg.mic_device)
    return App(cfg, memory, tools, brain, speaker, factory, wake_factory=wake)
