# THE MACHINE  (v0.9.6)

A personal AI that runs from your laptop but thinks through the Anthropic API, so it needs almost no RAM.

- **Personas:** `jarvis`, `tars` (humor/honesty dials), `machine`, `guardian`, `sage` (science + philosophy), `critic` (cold-logic red team). Each has its own greeting and its own voice.
- **Two AI providers:** Claude (Anthropic) or the ChatGPT API (OpenAI). Use either, or both and switch with `/provider`.
- **Talk to it:** your microphone in, spoken replies out.
- **Automatic persona switching:** say or type "let me talk to guardian", "switch to the machine", "I want the one who knows about God", "give me the sarcastic one", "hey jarvis". The AI can also switch itself when the conversation turns deep (sage) or you ask it to tear a plan apart (critic).
- **Memory:** SQLite. It remembers facts about you, logs the conversation, and reflects at the end of each session to learn new facts.
- **Tools it can call:** calculator, workspace files, memory, persona switching, plus three engines:
  - `blackjack`: basic strategy, Hi-Lo counting, Monte Carlo simulator
  - `sports`: Poisson goal model, Elo, margin removal, edge, fractional Kelly
  - `aviator`: crash-game simulator, martingale tester, independence check

## New in v0.9: streaming, limits, slips, Telegram

- **Streaming replies** on the phone: the answer appears as it is written (OpenAI provider).
- **Betting limits**: `/limits daily 20`, `/limits weekly 60`, `/limits bet 10`. A bet that would break a limit is not
  logged, you get a warning near 80%, and a raised stake straight after losses is flagged. Lowering a limit is instant;
  **raising or removing one takes 24 hours**. Only you can change limits; the AI can read them, never set them.
- **Bet slip photo**: tap the 🎫 button on the phone, take a photo, check what was read, confirm, and it is logged.
- **`/settle`**: checks your open bets against real results (web search) and asks before settling anything.
- **Memory manager** on the phone: Settings, Memory. Add, edit or forget what it knows about you.
- **Phone notifications (web push)**: reminders and your morning briefing arrive as real notifications with the app
  closed. Settings, Notifications, Turn on. `/briefing at 07:30` (or just say "send me my briefing every morning at 7:30") sets the daily briefing; `/briefing off` stops it.
- **Calendar**: "add dentist next Tuesday at 3 pm to my calendar". You get a one-tap *Add to Google Calendar* link and a
  `.ics` file that opens in any calendar app. It can repeat events and sets an alarm (30 minutes before by default).
- **Email, calls, texts, WhatsApp and posts**: "email Sam that I'll be late". The AI writes it and gives you buttons
  (Open in email app, Call, Text, Post on X, Copy the text). **It can only prepare: you tap and send yourself.** It never
  guesses an address or number.
- **Telegram** (optional, off unless you set a token): chat from the Telegram app. See PHONE-SETUP.md.

## New in v0.8: the phone app, and names by speech

- **Phone app.** A chat page you install on Android from Chrome, hosted free on Render. Same brain, same
  personalities, files and photos (paperclip), bet tracker and search; voice through Chrome and your phone's
  voices. It is password protected (lockout after 5 wrong tries). Full guide: **PHONE-SETUP.md**.
  Run it on your own PC to try it: `set MACHINE_WEB_PASSWORD=something-long`, `set MACHINE_WEB_INSECURE=1`,
  `python server.py`, then open http://localhost:8000.
- **Cloud memory.** `/pushmemory` and `/pullmemory` move your PC's memory to and from the free Neon database the
  phone app uses.
- **Names in plain words.** Say or type "Guardian, your name is Saint Michael" (or "call the guardian Saint").
  Both the old and new names work. Fixed wake phrases cannot be renamed, but `python run.py --listen` (or
  `/listen`) listens all the time and wakes on any sentence that *starts* with a name: "Saint, what is the
  score?". It transcribes everything it hears, so it works best in a quiet room.

## New in v0.7

- **Bet tracker.** Just say it: "I put 5 dollars on Arsenal to win at 1.8" and it logs the bet (with its own win
  probability if it gave one). Later: "Arsenal won" settles it. `/bets` shows profit, ROI, hit rate, streaks and,
  most importantly, what its probability estimates *predicted* against what happened. Under about 30 bets the
  honest answer is always "too few to say". It will not encourage chasing losses.
- **Cost meter.** `/cost` shows session, month and all-time spend (tokens, searches, images). Put
  `MACHINE_BUDGET_USD=4.63` in `.env` (whatever you loaded) to get a warning at 80% and 100%. The OpenAI dashboard remains the exact figure.
- **Reminders and timers.** "Remind me at 5 pm to call mum", "set a timer for 10 minutes". Spoken and printed
  when due while the app is running (any mode, including `--wake`). Reminders that came due while it was closed
  appear at the next start. `/reminders` lists them; `/reminders cancel 3` cancels one.
- **Briefing.** `/briefing` or just say "good morning": reminders, open bets, results, spend, plus weather and
  today's fixtures from live search (it asks your city once and remembers).
- **Screen.** "Look at my screen" / `/screen what is this error?`. It takes a screenshot and sends it to the
  AI service; it only does this when you ask.
- **Open things.** "Open YouTube" style requests: web addresses, the workspace folder, Notepad, Calculator, Paint,
  File Explorer, Task Manager, Settings, and apps you list in `MACHINE_APPS`. It asks you to confirm each time
  (aloud in voice mode: say yes or no). It cannot run commands or open anything else.
- **Names.** `/name guardian Saint Michael` gives a personality a human name: it answers to it, greets with it,
  and "let me talk to Saint Michael" (or just "Michael") works. `/names` lists them, `/name guardian clear`
  removes one. Restart voice mode afterwards so the microphone learns the name.

## New in v0.6: wake word

**Wake word.** `pip install -r requirements-wake.txt`, then `python run.py --wake` (or `/wake`, or double-click
`start-machine-wake.bat`). It stays quiet and uses almost no CPU until it hears a phrase, says "Yes?", listens,
answers, and goes back to waiting when you stop talking or say "bye". Ctrl+C stops it. The first run downloads
the small wake word models. Only ready-made phrases exist (a custom name like "Machine" needs a model trained
separately; point `MACHINE_WAKE_MODEL` at that .onnx file if you ever get one). Each phrase calls a personality:

| Say | Personality |
|---|---|
| hey jarvis | Jarvis |
| hey mycroft | TARS |
| hey rhasspy | Guardian |
| alexa | Sage |

Only "hey jarvis" is on by default. Add more with `MACHINE_WAKE_WORDS=hey_jarvis,hey_mycroft,hey_rhasspy,alexa`.
If it triggers by accident raise `MACHINE_WAKE_THRESHOLD` (0.5 -> 0.7); if it misses you, lower it.

## New in v0.5: files and images

Everything happens in the `workspace` folder (type `/workspace` to open it).
- `/add C:\path\file.pdf` copies a file in (you can drag a file into the window to paste its path).
- **Read:** PDF, Word (.docx), Excel (.xlsx), CSV and text: "read report.pdf and summarise it".
  Scanned PDFs have no text; screenshot the pages and add those as images.
- **Look at images:** "look at slip.png and tell me the fixtures and odds". A few cents per image.
- **Create files:** "make a Word document of this plan", "put these bets in an Excel sheet", "make a PDF".
- **Create images:** "make an image of ..." (OpenAI only, costs money per image; `MACHINE_IMAGE_QUALITY=auto` lets the
  model choose, `low` is cheapest, `high` is sharpest; the model name is `MACHINE_IMAGE_MODEL`, which OpenAI changes often).
- New packages: run `pip install -r requirements.txt` after updating.

## New in v0.4

**Live info.** With OpenAI active, the AI can search the web by itself when a question needs fresh facts
(scores, news, prices). It does not search for everything. Sources are listed under the answer and never read
aloud. About 1 cent per search plus tokens. `/search off` turns it off; `MACHINE_WEB_SEARCH` and
`MACHINE_MAX_SEARCHES` in `.env` keep the setting. It cannot see SportyBet's live odds (they are not on the
open web): paste the odds and it will analyse them.

**Natural voices (Piper, free, offline).** Female voices for everyone, a male voice for Guardian.

    pip install -r requirements-piper.txt
    python run.py            then type   /getvoices     (downloads about 6 voices, one time)

If a voice cannot be downloaded or fails, the Windows voice is used instead. `/getvoices list` shows the
exact names available; set `MACHINE_PIPER_<PERSONA>=name` in `.env` to pick another. Piper is GPL-licensed
software; personal use is fine.

**Accumulator calculator.** Give it your own probabilities and odds per leg; it returns combined odds, the real
chance of winning, and whether there is any edge. Long accumulators almost always lose money long-term.

**Easier updating.** From the project folder: `.\update.ps1` (newest zip in Downloads). Double-click
`start-machine.bat` or `start-machine-voice.bat` to launch.

**Voice fixes.** "Bye" anywhere at the start of a sentence leaves voice mode; SportyBet is now in the
recogniser's vocabulary.



## Setup (Windows PowerShell)

```powershell
cd D:\machine-v2\the-machine        # wherever you extracted it
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
notepad .env                        # paste your real ANTHROPIC_API_KEY (console.anthropic.com)
python tests\selftest.py            # offline, should end with "checks passed."
python run.py
```

## Voice setup (one extra step)

```powershell
pip install -r requirements-voice.txt
python run.py --voice               # or start normally and type /voice
```

- The first voice run downloads a speech-recognition model (about 150 MB, once). After that, hearing you works offline. Only the AI itself needs internet.
- Windows must allow microphone access: Settings > Privacy & security > Microphone > allow desktop apps.
- It listens, waits until you stop talking, answers out loud, then listens again. It does not listen while it speaks.
- Say "stop listening" or press Ctrl+C to go back to typing. Ctrl+C also cuts off a reply that is being spoken.
- If it picks the wrong microphone: add `MACHINE_MIC=<number or name>` to `.env`.
- If recognition is slow on your laptop, set `MACHINE_STT_MODEL=tiny.en`. For better accuracy, `small.en`.
- If `faster-whisper` will not install on your Python version, run `pip install SpeechRecognition` and set `MACHINE_STT=google` in `.env` (free, but needs internet).

### The voices

Speech output uses the voices already built into Windows, so there is nothing to download. Each persona asks for a different voice (gender, accent, speed):

| persona | voice requested |
|---|---|
| jarvis | male, British, normal speed |
| tars | male, US, slightly slow |
| machine | female, US |
| guardian | male, US, slightly fast |
| sage | male, British, slow |
| critic | female, US, fast |

Type `/voices` to see what your PC has. Windows often ships only a few (for example David and Zira for US English). If a requested accent is missing, it falls back to the nearest voice, so two personas may sound alike. You can add more in Settings > Time & language > Speech, then pin one to a persona in `.env`, for example `MACHINE_VOICE_SAGE=Microsoft George`. These are standard synthetic voices. They will not sound like the movie AIs.

## Using OpenAI (the ChatGPT API) instead of Anthropic

1. Create an API key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys). This is not your
   ChatGPT login. As far as I know a ChatGPT Plus subscription is billed separately and does not include API use;
   the API needs its own prepaid credits (check the balance at platform.openai.com/account/billing).
   OpenAI's billing help says prepaid credits **expire one year after purchase**, so credits you bought long ago
   may be gone.
2. Open `.env` (`notepad .env`) and set these two lines, with no quotes or spaces:
   ```
   OPENAI_API_KEY=sk-...
   MACHINE_PROVIDER=openai
   ```
3. Install the new package and start:
   ```powershell
   pip install -r requirements.txt
   python run.py
   ```
   The first lines should say `OpenAI key loaded: ...` and `Using openai: gpt-6.1-terra`.

Good to know:

- `/provider` shows which AI is active; `/provider openai` or `/provider anthropic` switches (needs that key in `.env`).
- `/models` lists the exact model names your key can use. `/models <name>` switches for this session; set
  `MACHINE_OPENAI_MODEL=<name>` in `.env` to keep it. If a model name is rejected, this is the fix.
- Models listed on OpenAI's models page in December 2026: `gpt-6-luna` (cheapest, about $0.10 in / $0.50 out per
  million tokens), `gpt-6.1-terra` (the default, $1 / $5), `gpt-6.2-sol` ($2 / $10), `gpt-6.3-astra`
  (flagship, $8 / $40). Prices and names change, so check OpenAI's page.
- These models think before they answer, which is slow in voice mode. Add `MACHINE_OPENAI_REASONING=low` to `.env`
  for faster, cheaper replies (`none` also works on Terra and Luna). Change it while running with
  `/reasoning low`, `/reasoning medium`, `/reasoning high` or `/reasoning default`; `/reasoning` alone shows it.
  Low is fine for everyday chat and the betting engines (the numbers come from the tools, not from the model's
  thinking). Try medium or high for long arguments or hard plan reviews.
- The app talks to OpenAI's Responses API, which OpenAI says is required for tool calling on some of its newest models.
- Personas, memory, engines and voice work the same on both. Answers and personality will feel different between
  Claude and ChatGPT models, and each company's own usage rules apply.

## Using it

```
you> let me talk to guardian
you> /persona sage
you> what is God? don't quote anyone, argue it out with me
you> I want the one with the most knowledge of God        (switches to sage by itself)
you> I have 16 against a dealer 10, what do I do?
you> home xg 1.7, away 1.0, odds 1.95 / 3.6 / 4.4, bankroll 500. Any value?
you> simulate 500 aviator sessions at 2x with martingale
```

Commands: `/help`, `/provider`, `/models`, `/reasoning`, `/voice`, `/speak on|off`, `/voices`, `/personas`, `/persona <name>`, `/set humor 70`,
`/memory`, `/forget <id>`, `/reflect`, `/tool <name> {json}` (run an engine directly, no API call), `/clear`, `/quit`.

## Layout

```
run.py                 command-line entry (python run.py [--voice])
machine/app.py        typed + voice loops and slash commands
machine/voice.py      microphone, silence detection, speech-to-text, text-to-speech
machine/router.py     understands "let me talk to guardian" style requests
machine/brain.py      chat + tool loop + self-learning (reflect)
machine/providers.py  Anthropic and OpenAI backends behind one interface
machine/personas.py   personalities, greetings, voice profiles, system prompt
machine/memory.py     SQLite facts and history
machine/tools.py      tool schemas and dispatch
machine/engines/      blackjack.py, sports.py, aviator.py
tests/selftest.py     offline tests with fakes for the API, microphone and PowerShell
data/                 your memory database (created on first run)
workspace/            the only folder the machine can read and write
```

## Honest notes

- "Unrestricted" here means direct and candid: no filler, no lecturing. The model behind the API still
  keeps its own safety limits, and a persona prompt cannot remove them.
- "Self-learning" means long-term memory, not retraining. It gets better at you, not at being a model.
- Speech recognition makes mistakes, especially with names and numbers. The AI is told this and will
  ask when something is unclear. A headset helps a lot.
- Blackjack with basic strategy has a house edge of roughly 0.4-0.5% (the simulator confirms it).
  Counting can flip that only with good rules, a big spread and a real count.
- Sports: the model finds price gaps, not sure things. Quality depends on your xG inputs.
- Aviator: rounds are independent. Every cash-out target has the same expected loss (the house edge),
  and martingale just trades many small wins for a rare large loss. `aviator_independence` proves it.
  No tool here predicts the next round, because none can.

## Ideas for next versions

Wake word ("hey machine") for hands-free use, web search, a bankroll tracker that logs your real bets,
nicer neural voices, a small web UI, and importing your old `D:\The-Machine` notes into memory.
