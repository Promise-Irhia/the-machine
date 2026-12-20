"use strict";
// THE MACHINE, phone page. Plain JavaScript, no libraries. Speech uses the phone's own recogniser and voices.
const $ = (s) => document.querySelector(s);
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode */ } },
};

const state = { persona: "jarvis", personas: [], busy: false, listening: false, rec: null };
const prefs = {
  speak: store.get("speak", true), convo: store.get("convo", false), rate: store.get("rate", 1.0),
};

function api(path, opts = {}) {
  const headers = Object.assign({ "X-Machine": "1" }, opts.json === undefined ? {} : { "Content-Type": "application/json" },
    opts.headers || {});
  return fetch(path, { method: opts.method || "GET", credentials: "same-origin", headers,
    body: opts.json !== undefined ? JSON.stringify(opts.json) : opts.body });
}

// ---------------------------------------------------------------- showing messages
const URL_RE = /(https?:\/\/[^\s<>)\]]+)/g;
function linkify(parent, text) {
  text.split(URL_RE).forEach((part, i) => {
    if (i % 2 === 1) {
      const a = document.createElement("a");
      a.href = part;
      a.textContent = part.startsWith("https://calendar.google.com/calendar/render?") ? "Add to Google Calendar" : part; a.target = "_blank"; a.rel = "noopener noreferrer";
      parent.appendChild(a);
    } else if (part) {
      parent.appendChild(document.createTextNode(part));
    }
  });
}

// Buttons the AI prepared (email, call, text, post ...). Only these kinds of address are ever turned into a link.
const ACTION_OK = /^(https:\/\/(mail\.google\.com\/mail\/|wa\.me\/|x\.com\/intent\/post)|mailto:|tel:|sms:)/;
function addActions(parent, actions) {
  const box = document.createElement("div");
  box.className = "actions";
  actions.forEach((act) => {
    if (typeof act.copy === "string") {
      const b = document.createElement("button");
      b.type = "button"; b.className = "act"; b.textContent = "📋 " + act.label;
      b.addEventListener("click", async () => {
        try { await navigator.clipboard.writeText(act.copy); b.textContent = "✓ Copied"; }
        catch (e) { b.textContent = "Press and hold the text to copy"; }
      });
      box.appendChild(b);
    } else if (typeof act.url === "string" && ACTION_OK.test(act.url)) {
      const a = document.createElement("a");
      a.className = "act"; a.href = act.url; a.textContent = "➜ " + act.label;
      if (act.url.startsWith("https:")) { a.target = "_blank"; a.rel = "noopener noreferrer"; }
      box.appendChild(a);
    }
  });
  if (box.childNodes.length) parent.appendChild(box);
}

function addMsg(kind, text, opts = {}) {
  const log = $("#log");
  const div = document.createElement("div");
  div.className = "msg " + kind;
  if (kind === "ai" && opts.tag) {
    const tag = document.createElement("span");
    tag.className = "who-tag"; tag.textContent = opts.tag.toUpperCase();
    div.appendChild(tag);
  }
  linkify(div, text);
  if (opts.actions && opts.actions.length) addActions(div, opts.actions);
  if (opts.files && opts.files.length) {
    const box = document.createElement("div");
    box.className = "files";
    opts.files.forEach((f) => {
      const a = document.createElement("a");
      a.href = "/api/files/" + encodeURIComponent(f.name);
      a.textContent = "📄 " + f.name;
      if (!/\.(png|jpe?g|webp|gif)$/i.test(f.name)) a.setAttribute("download", f.name);
      box.appendChild(a);
      if (/\.(png|jpe?g|webp|gif)$/i.test(f.name)) {
        const img = document.createElement("img");
        img.className = "pic"; img.alt = f.name; img.src = a.href;
        div.appendChild(img);
      }
    });
    div.appendChild(box);
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function personaLabel(key) {
  const p = state.personas.find((x) => x.key === key);
  if (!p) return key;
  return p.name || p.title.split(" - ")[0].toLowerCase().replace(/^./, (c) => c.toUpperCase());
}

function setPersona(key) {
  state.persona = key;
  document.body.dataset.persona = key;
  const sel = $("#persona");
  if (sel.value !== key) sel.value = key;
}

function fillPersonas() {
  const sel = $("#persona");
  sel.textContent = "";
  state.personas.forEach((p) => {
    const o = document.createElement("option");
    o.value = p.key;
    const label = p.title.split(" - ")[1] || "";
    o.textContent = (p.name ? p.name + " (" + p.key + ")" : p.key.toUpperCase()) + (label ? " - " + label : "");
    sel.appendChild(o);
  });
  sel.value = state.persona;
}

// ---------------------------------------------------------------- talking to the server
function showResult(wait, data) {
  if (wait) wait.remove();
  if (data.error) { addMsg("sys", data.error); return; }
  const notes = (data.text || "").split("\n").filter((l) => /^\[.*\]$/.test(l.trim()));
  notes.forEach((n) => addMsg("sys", n.trim()));
  if (data.reply) {
    addMsg("ai", data.reply, { tag: personaLabel(data.persona), files: data.files, actions: data.actions });
    speak(data.reply, data.persona);
  } else if (data.text) {
    addMsg("sys", data.text, { files: data.files, actions: data.actions });
  }
}

// Reads the answer as it is written (server-sent events over fetch). Returns the final result object.
async function streamChat(text, tz, bubble) {
  const r = await api("/api/chat/stream", { method: "POST", json: { text, tz } });
  if (r.status === 401) return { unauthorized: true };
  if (!r.ok || !r.body) {
    const err = await r.json().catch(() => ({}));
    return { error: err.error || "Could not reach the server." };
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "", shown = "", final = null;
  const paint = () => { bubble.classList.remove("typing"); bubble.textContent = ""; linkify(bubble, shown);
    $("#log").scrollTop = $("#log").scrollHeight; };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) !== -1) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      const line = block.split("\n").find((l) => l.startsWith("data: "));
      if (!line) continue;                       // a ": ping" keep-alive
      let ev; try { ev = JSON.parse(line.slice(6)); } catch (e) { continue; }
      if (ev.t === "delta") { shown += ev.d; paint(); }
      else if (ev.t === "reset") { shown = ""; bubble.textContent = ""; bubble.classList.add("typing"); }
      else if (ev.t === "done") final = ev;
      else if (ev.t === "error") final = { error: ev.error };
    }
  }
  return final || { error: "The connection dropped before the answer finished. Try again." };
}

async function send(text) {
  text = text.trim();
  if (!text || state.busy) return;
  state.busy = true;
  stopSpeaking();
  addMsg("me", text);
  const wait = addMsg("ai", "", { tag: personaLabel(state.persona) });
  wait.classList.add("typing");
  try {
    const tz = (Intl.DateTimeFormat().resolvedOptions().timeZone) || "";
    let data;
    try {
      data = await streamChat(text, tz, wait);
    } catch (e) {
      data = { error: "Could not reach the server. If it was asleep, wait a minute and try again." };
    }
    if (data.unauthorized) { wait.remove(); showLogin(); return; }
    await refreshState(false);
    if (data.persona) setPersona(data.persona);
    if (data.reply && wait.isConnected) wait.remove();        // replaced by the final, formatted message
    showResult(wait.isConnected ? wait : null, data);
  } finally {
    state.busy = false;
  }
}

async function refreshState(showGreeting) {
  const r = await api("/api/state");
  if (r.status === 401) return false;
  const s = await r.json();
  state.personas = s.personas;
  state.persona = s.persona;
  fillPersonas();
  setPersona(s.persona);
  if (showGreeting && !$("#log").children.length) {
    addMsg(s.connected ? "ai" : "sys", s.greeting, { tag: personaLabel(s.persona) });
  }
  return true;
}

// ---------------------------------------------------------------- login
function showLogin() {
  $("#chat").hidden = true; $("#login").hidden = false; $("#pw").focus();
}
function showChat() {
  $("#login").hidden = true; $("#chat").hidden = false;
}
$("#loginForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#loginError").textContent = "";
  const r = await api("/api/login", { method: "POST", json: { password: $("#pw").value } });
  const data = await r.json().catch(() => ({}));
  if (r.ok) { $("#pw").value = ""; await boot(); } else { $("#loginError").textContent = data.error || "Could not log in."; }
});
$("#logout").addEventListener("click", async () => {
  await api("/api/logout", { method: "POST", json: {} });
  $("#settings").close(); $("#log").textContent = ""; showLogin();
});

async function boot() {
  let ok = false;
  try { ok = await refreshState(true); } catch (e) { ok = false; }
  if (ok) showChat(); else showLogin();
}

// ---------------------------------------------------------------- speaking
function cleanForSpeech(text) {
  let t = text.split(/\n\nSources:\n/)[0];
  t = t.replace(/```[\s\S]*?```/g, " ").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/https?:\/\/\S+/g, " ");
  t = t.replace(/[`*_#>|~]/g, " ").replace(/^\s*[-•]\s+/gm, "").replace(/(\d)\s?%/g, "$1 percent").replace(/&/g, " and ");
  return t.replace(/\s+/g, " ").trim().slice(0, 1500);
}
const FEMALE = /female|samantha|zira|aria|jenny|libby|sonia|hazel|susan|karen|moira|tessa|victoria|serena|ava|allison|joanna|-tpf|-sfg|-iob|-iol|-gba|-gbc/i;
const MALE = /\bmale\b|david|mark|guy|ryan|daniel|george|alex|fred|james|thomas|brian|-tpd|-rjs|-gbb|-gbd/i;
function englishVoices() { return (window.speechSynthesis ? speechSynthesis.getVoices() : []).filter((v) => /^en/i.test(v.lang)); }
function pickVoice(persona) {
  const voices = englishVoices();
  const saved = store.get("voice-" + persona, "");
  const chosen = voices.find((v) => v.voiceURI === saved);
  if (chosen) return chosen;
  const wantMale = persona === "guardian";
  const pattern = wantMale ? MALE : FEMALE;
  const other = wantMale ? FEMALE : MALE;
  return voices.find((v) => pattern.test(v.name + " " + v.voiceURI) && !other.test(v.name + " " + v.voiceURI))
    || voices.find((v) => !other.test(v.name + " " + v.voiceURI)) || voices[0] || null;
}
function stopSpeaking() { if (window.speechSynthesis) speechSynthesis.cancel(); }
function speak(text, persona, force) {
  const clean = cleanForSpeech(text);
  if (!window.speechSynthesis || !clean || !(prefs.speak || force)) { afterSpeech(); return; }
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(clean);
  const v = pickVoice(persona);
  if (v) { u.voice = v; u.lang = v.lang; }
  u.rate = prefs.rate;
  u.pitch = persona === "guardian" && v && !MALE.test(v.name + v.voiceURI) ? 0.75 : 1;
  u.onend = afterSpeech; u.onerror = afterSpeech;
  speechSynthesis.speak(u);
}
function afterSpeech() { if (prefs.convo && !state.busy && !state.listening) startListening(); }
if (window.speechSynthesis) speechSynthesis.onvoiceschanged = () => fillVoicePicker();

// ---------------------------------------------------------------- listening (the phone's own recogniser)
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
function setMic(on) { state.listening = on; $("#micBtn").classList.toggle("on", on); }
function startListening() {
  if (!SR || state.listening) return;
  stopSpeaking();
  const rec = new SR();
  rec.lang = "en-US"; rec.interimResults = false; rec.maxAlternatives = 1; rec.continuous = false;
  let heard = "";
  rec.onresult = (e) => { heard = Array.from(e.results).map((r) => r[0].transcript).join(" "); };
  rec.onerror = (e) => {
    setMic(false);
    if (e.error === "not-allowed" || e.error === "service-not-allowed") {
      addMsg("sys", "Microphone permission is off. Allow it for this site in Chrome's settings.");
      prefs.convo = false; store.set("convo", false);
    }
  };
  rec.onend = () => {
    setMic(false);
    if (heard.trim()) send(heard);
    else if (prefs.convo) setTimeout(() => { if (!state.busy) startListening(); }, 600);
  };
  state.rec = rec;
  try { rec.start(); setMic(true); } catch (e) { setMic(false); }
}
function stopListening() { if (state.rec) { try { state.rec.stop(); } catch (e) { /* already stopped */ } } setMic(false); }
$("#micBtn").addEventListener("click", () => { if (!SR) { addMsg("sys", "This browser cannot listen. Use Chrome on Android."); return; }
  if (state.listening) stopListening(); else startListening(); });
if (!SR) $("#micBtn").hidden = true;

// ---------------------------------------------------------------- composer and files
const box = $("#text");
function autosize() { box.style.height = "auto"; box.style.height = Math.min(box.scrollHeight, 140) + "px"; }
box.addEventListener("input", autosize);
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !/Android|iPhone/i.test(navigator.userAgent)) { e.preventDefault(); $("#composer").requestSubmit(); }
});
$("#composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const t = box.value; box.value = ""; autosize(); send(t);
});
$("#persona").addEventListener("change", (e) => send("/persona " + e.target.value));
async function uploadPicked(e, isSlip) {
  const f = e.target.files[0]; e.target.value = "";
  if (!f) return;
  addMsg("sys", "Uploading " + f.name + " ...");
  const r = await api("/api/upload?name=" + encodeURIComponent(f.name), { method: "POST", body: f,
    headers: { "Content-Type": "application/octet-stream" } });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { addMsg("sys", data.error || "Upload failed."); return; }
  if (isSlip) { send("Read the bet slip " + data.name + " and show me what you found. Do not log it until I confirm."); return; }
  box.value = (/\.(png|jpe?g|webp|gif)$/i.test(data.name) ? "Look at " : "Read ") + data.name + " and ";
  autosize(); box.focus();
}
$("#file").addEventListener("change", (e) => uploadPicked(e, false));
$("#slip").addEventListener("change", (e) => uploadPicked(e, true));

// ---------------------------------------------------------------- memory manager
async function loadMemory() {
  const list = $("#memList");
  list.textContent = "Loading ...";
  try {
    const r = await api("/api/memory");
    if (r.status === 401) { $("#memory").close(); showLogin(); return; }
    const data = await r.json();
    list.textContent = "";
    if (!data.facts.length) { list.textContent = "Nothing remembered yet."; return; }
    data.facts.forEach((f) => {
      const row = document.createElement("div");
      row.className = "mem";
      const txt = document.createElement("span");
      txt.textContent = f.content;
      const cat = document.createElement("small");
      cat.textContent = f.category;
      const edit = document.createElement("button");
      edit.className = "mini"; edit.textContent = "Edit"; edit.type = "button";
      edit.addEventListener("click", async () => {
        const v = prompt("Change this memory:", f.content);
        if (v === null || !v.trim()) return;
        await memoryCall({ action: "edit", id: f.id, content: v });
      });
      const del = document.createElement("button");
      del.className = "mini danger"; del.textContent = "Forget"; del.type = "button";
      del.addEventListener("click", async () => {
        if (confirm("Forget this?")) await memoryCall({ action: "delete", id: f.id });
      });
      const top = document.createElement("div"); top.className = "memtop";
      top.appendChild(cat); top.appendChild(edit); top.appendChild(del);
      row.appendChild(txt); row.appendChild(top);
      list.appendChild(row);
    });
  } catch (e) { list.textContent = "Could not load memories."; }
}
async function memoryCall(json) {
  const r = await api("/api/memory", { method: "POST", json });
  if (!r.ok) { const d = await r.json().catch(() => ({})); alert(d.error || "That did not work."); }
  await loadMemory();
}
$("#memBtn").addEventListener("click", () => { $("#settings").close(); $("#memory").showModal(); loadMemory(); });
$("#closeMemory").addEventListener("click", () => $("#memory").close());
$("#memAddForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const v = $("#memNew").value.trim();
  if (!v) return;
  $("#memNew").value = "";
  await memoryCall({ action: "add", content: v, category: "general" });
});

// ---------------------------------------------------------------- settings
function fillVoicePicker() {
  const pick = $("#voicePick");
  if (!pick) return;
  pick.textContent = "";
  const auto = document.createElement("option");
  auto.value = ""; auto.textContent = "Automatic"; pick.appendChild(auto);
  englishVoices().forEach((v) => {
    const o = document.createElement("option");
    o.value = v.voiceURI; o.textContent = v.name + " (" + v.lang + ")"; pick.appendChild(o);
  });
  pick.value = store.get("voice-" + state.persona, "");
  $("#voiceFor").textContent = personaLabel(state.persona);
}
function syncButtons() { $("#speakBtn").classList.toggle("on", prefs.speak); }
$("#menuBtn").addEventListener("click", () => {
  $("#optSpeak").checked = prefs.speak; $("#optConvo").checked = prefs.convo; $("#optRate").value = prefs.rate;
  fillVoicePicker(); $("#settings").showModal(); pushInit();
});
$("#closeSettings").addEventListener("click", () => $("#settings").close());
$("#speakBtn").addEventListener("click", () => { prefs.speak = !prefs.speak; store.set("speak", prefs.speak); syncButtons();
  if (!prefs.speak) stopSpeaking(); });
$("#optSpeak").addEventListener("change", (e) => { prefs.speak = e.target.checked; store.set("speak", prefs.speak); syncButtons(); });
$("#optConvo").addEventListener("change", (e) => { prefs.convo = e.target.checked; store.set("convo", prefs.convo);
  if (prefs.convo) { prefs.speak = true; store.set("speak", true); syncButtons(); } });
$("#optRate").addEventListener("input", (e) => { prefs.rate = parseFloat(e.target.value); store.set("rate", prefs.rate); });
$("#voicePick").addEventListener("change", (e) => store.set("voice-" + state.persona, e.target.value));
$("#testVoice").addEventListener("click", () => speak("Hello. This is how I sound.", state.persona, true));

// ---------------------------------------------------------------- reminders (delivered while the app is open)
async function pollReminders() {
  if (document.hidden || $("#chat").hidden) return;
  try {
    const r = await api("/api/poll");
    if (!r.ok) return;
    const data = await r.json();
    data.reminders.forEach((t) => {
      addMsg("sys", "⏰ Reminder: " + t);
      speak("Reminder. " + t, state.persona, true);
    });
    (data.messages || []).forEach((t) => addMsg("ai", t, { tag: personaLabel(state.persona) }));
  } catch (e) { /* offline or asleep */ }
}
setInterval(pollReminders, 20000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) pollReminders(); });

syncButtons();
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});

// ---------------------------------------------------------------- phone notifications (web push)
const push = { reg: null, key: null, on: false };
function b64uToBytes(s) {
  const pad = "=".repeat((4 - (s.length % 4)) % 4);
  const raw = atob((s + pad).replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(raw, (c) => c.charCodeAt(0));
}
async function pushInit() {
  const st = $("#pushState"), tog = $("#pushToggle"), test = $("#pushTest");
  tog.hidden = test.hidden = true;
  if (!("serviceWorker" in navigator) || !("PushManager" in window) || !window.Notification) {
    st.textContent = "not supported by this browser"; return;
  }
  try {
    const r = await api("/api/push/key");
    const info = r.ok ? await r.json() : { enabled: false };
    if (!info.enabled) { st.textContent = "not available on this server"; return; }
    push.key = info.key;
    push.reg = await navigator.serviceWorker.ready;
    const sub = await push.reg.pushManager.getSubscription();
    push.on = !!sub && Notification.permission === "granted";
    st.textContent = Notification.permission === "denied" ? "blocked in Chrome settings" : (push.on ? "on" : "off");
    tog.hidden = Notification.permission === "denied";
    tog.textContent = push.on ? "Turn off" : "Turn on";
    test.hidden = !push.on;
  } catch (e) { st.textContent = "could not check"; }
}
async function pushToggle() {
  const st = $("#pushState");
  try {
    if (push.on) {
      const sub = await push.reg.pushManager.getSubscription();
      if (sub) { await api("/api/push/unsubscribe", { method: "POST", json: { endpoint: sub.endpoint } }); await sub.unsubscribe(); }
    } else {
      const perm = await Notification.requestPermission();
      if (perm !== "granted") { st.textContent = "permission was not given"; return; }
      const sub = await push.reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: b64uToBytes(push.key) });
      const r = await api("/api/push/subscribe", { method: "POST", json: { subscription: sub.toJSON() } });
      if (!r.ok) { const d = await r.json().catch(() => ({})); st.textContent = d.error || "could not turn on"; await sub.unsubscribe(); return; }
    }
  } catch (e) { st.textContent = "could not change this (" + (e.name || "error") + ")"; return; }
  pushInit();
}
$("#pushToggle").addEventListener("click", pushToggle);
$("#pushTest").addEventListener("click", async () => {
  const r = await api("/api/push/test", { method: "POST", json: {} });
  const d = await r.json().catch(() => ({}));
  $("#pushState").textContent = r.ok ? (d.reached ? "test sent: close the app and look at your notifications" : "no device reached") : (d.error || "failed");
});
boot();
