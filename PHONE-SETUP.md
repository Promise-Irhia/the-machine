# Running THE MACHINE on your Android phone

You will put the app on a free web host (Render), keep its memory in a free database (Neon), and open it in
Chrome on your phone like an app. About 30 minutes, once. Nothing here costs money except the AI credit you
already use (the phone app spends the same OpenAI credit; `/cost` works there too).

## What to expect (the honest part)

- **It sleeps.** Render's free service goes to sleep after 15 minutes without use. The first message after that
  takes about a minute while it wakes up. Then it is quick again.
- **Memory needs Neon.** Render's free disk is wiped on every restart, so the app saves its memory (facts,
  bets, reminders, names) to Neon and loads it back on start. Skip step 2 and the phone app forgets
  everything each time it restarts.
- **Reminders only ring while the app is open** on your phone (it checks every 20 seconds). For alarms when the
  app is closed, use your phone's own clock app.
- **Voice** uses Chrome's own listening and your phone's voices, so it needs Chrome and internet. There is no
  "hey jarvis" on the phone; tap the microphone (or turn on Conversation mode in Settings). The voices are your
  phone's, not the Piper ones from the PC.
- **PC-only features are off on the phone**: screen look, opening apps, /add. Everything else
  works, including search, files (the paperclip sends photos and documents), the bet tracker and personalities.
- Render may ask you to add a payment method when you sign up. I could not confirm whether it does for the free
  plan. If it asks and you do not want to, stop there and tell me; there are other hosts.

## Step 1. Pick a password

Make up a long one (at least 8 characters; 3 or 4 random words is great). This is the only thing between the
internet and your AI credit. Write it down somewhere safe. Five wrong guesses lock an address out for 15 minutes.

## Step 2. Free cloud memory (Neon)

1. Go to neon.com and sign up.
2. Create a project (any name, the region closest to you). Neon gives you a Postgres database.
3. On the project's dashboard click **Connect** and copy the **connection string**. It starts with
   `postgresql://` and ends with `?sslmode=require`. This is `DATABASE_URL`. It contains your database
   password, so keep it private (never in GitHub or in chat).

Neon's free plan has 1 GB of storage and 100 compute-hours a month; the database pauses itself after 5 minutes
idle and wakes in a moment. The app only stores one small file there. I could not confirm whether Neon asks
for a card at sign-up.

## Step 3. Put the code on GitHub (private)

Render deploys from GitHub. Your keys do **not** go there: `.env` is excluded.

1. Sign up at github.com and create a **private** repository named `the-machine` (no README).
2. If you do not have Git, install it from git-scm.com. Then in PowerShell (replace YOURNAME):

```powershell
cd D:\machine-v2\the-machine
git init
git add .
git commit -m "The Machine"
git branch -M main
git remote add origin https://github.com/YOURNAME/the-machine.git
git push -u origin main
```

3. Open the repository on github.com and check that there is **no `.env` file** in it. (`.venv`, `data` and
   `workspace` should not be there either.) If `.env` is there, delete the repository and tell me.

## Step 4. Deploy on Render

1. Sign up at render.com with your GitHub account.
2. **New**, then **Blueprint**, pick the `the-machine` repository. Render reads `render.yaml` and asks for the
   secret values:
   - `OPENAI_API_KEY`: your OpenAI key
   - `MACHINE_WEB_PASSWORD`: the password from step 1
   - `DATABASE_URL`: the Neon connection string from step 2
   - `MACHINE_BUDGET_USD`: optional, for example `4.63`
3. Click **Apply**. The first build takes a few minutes. When it says **Live**, open the address at the top
   (it looks like `https://the-machine-xxxx.onrender.com`).

## Step 5. Install it on your phone

1. Open that address in **Chrome** on your Android phone and log in.
2. Chrome menu (three dots), then **Add to Home screen** (or **Install app**). It now opens full screen like an app.
3. Tap the microphone and allow microphone access. Say something. Try: "Guardian, your name is Saint Michael".
4. Settings (gear): choose voices. Pick a female voice for most personalities and a male one for Guardian.

## Step 6. Share memory between your PC and your phone (optional)

On your PC, add `DATABASE_URL=...` (the same Neon string) to `.env`, run `pip install -r requirements-cloud.txt`,
restart the app, then type:

```
/pushmemory
```

The phone app picks that memory up the next time it starts. In the other direction, `/pullmemory` brings the
phone's memory to the PC on the next restart. Use one at a time: whichever side saved last wins.

## Notifications (reminders and the morning briefing with the app closed)

1. Open the app on your phone, then Settings, then **Notifications**, then **Turn on**. Allow notifications when Chrome asks.
2. Press **Send test**, close the app and look at your notifications. Installing the page with "Add to Home screen" makes
   this more reliable.
3. Say `/briefing at 07:30` (any time you like) for a daily briefing. `/briefing off` stops it. It uses the time zone your
   phone reports.

The reminder text never goes through Google: the push is an empty wake-up signal, and the app fetches the text from your own
server.

**Keep the server awake.** The free Render service sleeps after 15 minutes without visits, and a sleeping service cannot send
anything. Make a free monitor at uptimerobot.com that opens `https://YOUR-APP.onrender.com/healthz` every 10 minutes
(13 is fine, anything under 15). Without it, notifications arrive late, as soon as the service wakes up.

## Telegram (optional): chat from Telegram, and reminders that arrive with the page closed

1. In Telegram, open **@BotFather**, send `/newbot`, pick a name, and copy the **token** it gives you.
   The token is a secret like a password: never paste it in a chat or on GitHub.
2. In Render, open your service, then **Environment**, and add `TELEGRAM_BOT_TOKEN` with that token. Save. Render redeploys.
3. Open your new bot in Telegram and send it any message. It replies with a line like
   `set TELEGRAM_CHAT_ID=123456789`. (It will not answer anyone until you do this.)
4. In Render, add `TELEGRAM_CHAT_ID` with that number. Save. Render redeploys.
5. Message the bot again. It answers like the phone app does. Send a photo of a betting slip or a PDF and it reads it.

Only your own Telegram chat is answered. A stranger who finds the bot gets no reply at all.

**Reminders need the server awake.** The free Render service sleeps after 15 minutes without visits, and a sleeping
service cannot send anything. To keep it awake, make a free monitor at uptimerobot.com (or cron-job.org) that opens
`https://YOUR-APP.onrender.com/healthz` every 10 minutes. One always-on free service uses about 744 of Render's 750
free hours a month. Without that, a reminder is sent late, as soon as the service wakes up.

## Updating the phone app later

When I send a new version, update your PC folder as usual, then:

```powershell
cd D:\machine-v2\the-machine
git add .
git commit -m "update"
git push
```

Render rebuilds by itself.

## Safety notes

- Never put a key in the repository or send one in chat. Keys live only in Render's dashboard and your `.env`.
- To change the password: Render, your service, Environment, edit `MACHINE_WEB_PASSWORD`. Everyone is logged out.
- To stop it completely: Render, your service, Suspend. To rotate an OpenAI key, make a new one on
  platform.openai.com/api-keys, update Render, and delete the old one.
- Anyone with the address still needs the password, but treat the address as private too.

## If something goes wrong

- **"Cannot start: MACHINE_WEB_PASSWORD must be set..."** in Render's logs: the password is missing or under
  8 characters.
- **Page will not load right after a break:** it is waking up. Wait a minute and refresh.
- **No microphone button:** use Chrome, not another browser or the in-app browser of another app.
- **Memory resets:** `DATABASE_URL` is missing or wrong. Render's logs say "Cloud memory is OFF" in that case.
- **Errors about the AI:** check the OpenAI key and credit; type `/cost` in the app.
