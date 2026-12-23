// The sentences read aloud: to compare speech-to-text engines (phrases.json)
// or, for the administrator, to build a synthetic voice (voix.json). The
// microphone and the calls to the server are in commun.js, loaded first.
"use strict";

const MAX_S = 14;          // a take never lasts longer
const SILENCE_S = 1.5;     // silence after the voice that ends a take
const SERIES = 10;
const FREE = { id: "libre", texte: "" };

let data = null;
let shown = "";        // the set the page currently displays
let set = new URLSearchParams(location.search).get("jeu") || "";
let current = null;
let busy = false;
let stopTake = false;      // « J'ai fini »
let stopSeries = false;

const condition = () => $("condition").value;

function done(id) {
  return data.prises.some((p) => p.phrase === id && p.condition === condition());
}

function next(after) {
  // The first sentence not yet recorded in this condition, from the current one on.
  const list = data.phrases;
  const start = after ? list.findIndex((p) => p.id === after.id) + 1 : 0;
  const order = [...list.slice(start), ...list.slice(0, start)];
  return order.find((p) => !done(p.id)) || order[0];
}

async function load() {
  data = await api("/api/phrases" + (set ? `?jeu=${encodeURIComponent(set)}` : ""));
  if (shown !== data.jeu) {
    shown = set = data.jeu;
    $("condition").replaceChildren(...data.conditions.map((c) => new Option(c.libelle, c.id)));
    current = null;
  }
  pick();
  render();
}

// Moves on once the current sentence is recorded; « Autre phrase » can still
// go back over them when all are done.
function pick() {
  if (!current || (current !== FREE && done(current.id))) current = next(current);
}

function render() {
  $("qui").textContent = data.moi.locuteur;
  document.title = $("titre").textContent = data.titre;
  $("note").textContent = data.note;
  $("question").textContent = data.question;
  $("consigne-jeu").textContent = data.consigne;
  const nav = $("jeux");
  nav.classList.toggle("cache", data.jeux.length < 2);
  nav.replaceChildren(...data.jeux.map((j) => {
    const b = button(j.titre, async () => { if (busy) return; history.replaceState(null, "", "?jeu=" + j.id); set = j.id; await load(); });
    b.setAttribute("aria-pressed", String(j.id === data.jeu));
    return b;
  }));
  $("phrase").textContent = current === FREE ? "Dites ce que vous voulez, dans vos mots" : current.texte;
  const n = data.phrases.filter((p) => done(p.id)).length;
  $("barre").style.width = (100 * n) / data.phrases.length + "%";
  $("progres").textContent = `${n} / ${data.phrases.length} phrases dans cette condition · ${data.prises.length} prises en tout`;
  const ul = $("liste");
  ul.innerHTML = "";
  if (!data.prises.length) ul.innerHTML = "<li class='note'>Aucune phrase pour l'instant.</li>";
  for (const p of data.prises) ul.append(row(p));
}

function button(text, action, second = true) {
  const b = document.createElement("button");
  if (second) b.className = "second";
  b.textContent = text;
  b.onclick = async () => { try { await action(b); } catch (e) { showError(e.message); } };
  return b;
}

function textField(value) {
  const i = document.createElement("input");
  i.value = value;
  i.maxLength = 300;
  i.setAttribute("aria-label", "Ce qui a été dit");
  return i;
}

const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function row(p) {
  const li = document.createElement("li");
  const what = document.createElement("span");
  what.className = "quoi note";
  const c = data.conditions.find((x) => x.id === p.condition);
  what.textContent = `${c ? c.libelle : p.condition} · ${(p.quand || "").slice(0, 16).replace("T", " ")} · ${p.duree} s`;
  const line = document.createElement("div");
  line.className = "dit";
  const field = textField(p.dit);
  const save = button("Corriger", async () => {
    Object.assign(p, await post("/api/phrases/corriger", { chemin: p.chemin, dit: field.value }));
    save.disabled = true;
  });
  save.disabled = true;
  field.oninput = () => { save.disabled = field.value.trim() === p.dit; };
  line.append(field, save);
  li.append(line, what,
    button("Écouter", async () => {
      const r = await fetch("/api/son?chemin=" + encodeURIComponent(p.chemin), { credentials: "same-origin" });
      if (!r.ok) throw new Error("prise introuvable");
      await new Audio(URL.createObjectURL(await r.blob())).play();
    }),
    button("Effacer", async () => { await post("/api/effacer", { chemin: p.chemin }); await load(); }));
  return li;
}

// --- One take, ended by a silence, the button, or MAX_S --------------------

async function take() {
  const element = $("etat");
  stopTake = false;
  element.classList.add("enreg");
  element.textContent = "Parlez !";
  $("stop").classList.remove("cache");
  const stop = capture($("vu"));
  const blocks = mic.target;
  const levels = [];                         // rms of each 100 ms tick
  let read = 0, lastVoice = -1, voiced = 0;
  const start = performance.now();
  while (!stopTake && performance.now() - start < MAX_S * 1000) {
    await sleep(100);
    let sum = 0, n = 0;
    for (; read < blocks.length; read++) { for (const x of blocks[read]) sum += x * x; n += blocks[read].length; }
    if (!n) continue;
    levels.push(Math.sqrt(sum / n));
    const floor = [...levels].sort((a, b) => a - b)[Math.floor(levels.length * 0.1)];
    if (levels.at(-1) > Math.max(0.006, floor * 3)) { voiced++; lastVoice = performance.now(); }
    if (voiced >= 3 && performance.now() - lastVoice > SILENCE_S * 1000) break;
  }
  const byHand = stopTake;
  const raw = stop();
  $("stop").classList.add("cache");
  element.classList.remove("enreg");
  element.textContent = "";
  // A set for speech synthesis keeps the microphone's own rate.
  const rate = data.natif ? mic.ctx.sampleRate : RATE;
  const sound = data.natif ? raw : await to16k(raw, mic.ctx.sampleRate);
  const q = quality(sound, rate);
  // Ended by hand right after the last word: normal here, not a cut.
  if (byHand) { q.problems = q.problems.filter((p) => !p.startsWith("la fin")); q.ok = !q.problems.length; }
  return { sound, q, rate };
}

function send(t, phrase, where, dit) {
  const q = new URLSearchParams({ jeu: data.jeu, phrase: phrase.id, condition: where, dit });
  return api("/api/phrases?" + q, { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav(t.sound, t.rate) });
}

function review(t, phrase, where) {
  return new Promise((resolve) => {
    const box = $("revue");
    box.innerHTML = "";
    const player = document.createElement("audio");
    player.controls = true;
    player.src = URL.createObjectURL(wav(t.sound, t.rate));
    const note = document.createElement("div");
    note.className = t.q.ok ? "bon" : "alerte";
    note.textContent = t.q.ok ? "bon niveau" : t.q.problems.join(" · ");
    const line = document.createElement("div");
    line.className = "dit";
    const field = textField(phrase.texte);
    field.placeholder = "écrivez ce que vous avez dit";
    line.append(field);
    const actions = document.createElement("div");
    actions.className = "rangee";
    const close = () => { box.innerHTML = ""; resolve(); };
    actions.append(
      button("Garder", async (b) => {
        if (!field.value.trim()) throw new Error("Écrivez ce que vous avez dit.");
        b.disabled = true;
        try { await send(t, phrase, where, field.value); } finally { b.disabled = false; }
        showError("");
        close();
      }, false),
      button("Recommencer", async () => close()));
    const first = document.createElement("div");
    first.className = "rangee";
    first.append(player, note);
    box.append(first, line, actions);
  });
}

async function run(action) {
  if (busy) return;
  busy = true;
  showError("");
  for (const id of ["go", "passer", "serie", "libre", "condition"]) $(id).disabled = true;
  try {
    await openMic();
    await action();
    await load();
  } catch (e) {
    showError(e.name === "NotAllowedError" ? "Le navigateur refuse le micro : autorisez-le pour cette page." : e.message);
  } finally {
    busy = false;
    for (const id of ["go", "passer", "serie", "libre", "condition"]) $(id).disabled = false;
  }
}

async function one() {
  const t = await take();
  await review(t, current, condition());
}

async function series() {
  const button = $("serie");
  const label = button.textContent;
  let sent = 0, missed = 0;
  let lock = null;
  stopSeries = false;
  button.disabled = false;
  button.textContent = "Arrêter la série";
  try { lock = await navigator.wakeLock?.request("screen"); } catch { lock = null; }
  try {
    if (current === FREE) current = next(null);
    const left = data.phrases.filter((p) => !done(p.id)).length || data.phrases.length;
    for (let i = 0; i < Math.min(SERIES, left) && !stopSeries; i++) {
      render();
      $("etat").textContent = `${i + 1} / ${Math.min(SERIES, left)}`;
      await sleep(2000);                     // time to read it
      if (stopSeries) break;
      beep();
      await sleep(300);
      const t = await take();
      if (stopSeries) break;
      const phrase = current;
      if (t.q.ok) {
        data.prises.unshift(await send(t, phrase, condition(), phrase.texte));
        sent++;
      } else {
        missed++;
      }
      current = next(phrase);
    }
  } finally {
    button.textContent = label;
    try { await lock?.release(); } catch { /* already released */ }
    $("etat").textContent = `${sent} envoyée(s)` + (missed ? `, ${missed} à refaire` : "");
  }
}

// --- Wiring ----------------------------------------------------------------

$("go").onclick = () => run(one);
$("stop").onclick = () => { stopTake = true; };
$("serie").onclick = () => {
  if (busy) { stopSeries = true; stopTake = true; } else run(series);
};
$("libre").onclick = () => { current = FREE; render(); run(one); };
$("passer").onclick = () => { current = next(current === FREE ? null : current); render(); };
$("condition").onchange = () => { current = null; pick(); render(); };
$("tout-effacer").onclick = async () => {
  if ($("confirmer").value.trim() !== "EFFACER") return showError("Tapez EFFACER pour confirmer.");
  try {
    const r = await post("/api/phrases/effacer", { jeu: data.jeu, confirmation: "EFFACER" });
    $("confirmer").value = "";
    await load();
    showError(`${r.efface} prise(s) effacée(s).`);
  } catch (e) { showError(e.message); }
};

if (!window.isSecureContext || !navigator.mediaDevices) {
  showError("Le micro exige une connexion sécurisée (https://eveil.tptpt.net/phrases).");
}
load().catch((e) => showError(e.message));
