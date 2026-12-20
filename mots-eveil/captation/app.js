// The wake-word recording page. No library: the mic goes through an
// AudioWorklet (capteur.js), the sound is brought down to 16 kHz by an
// OfflineAudioContext and sent as 16-bit PCM WAV, the format the training
// expects. The mic is requested RAW (no echo cancellation, no noise
// suppression, no automatic gain): the browser's processing would skew
// what the model learns.
"use strict";

const RATE = 16000;
const POS_WINDOW_S = 2.5;    // one take of the word
const NEG_WINDOW_S = 3.5;    // one close phrase
const AMB_CHUNK_S = 30;      // one chunk of ambience
const SERIES = 5;

const $ = (id) => document.getElementById(id);
let state = null;
let word = new URLSearchParams(location.search).get("mot") || "";
let currentNeg = "";

// --- The mic ---------------------------------------------------------------

const mic = { ctx: null, stream: null, node: null, target: null, meter: null };

async function openMic() {
  if (mic.ctx) {
    if (mic.ctx.state === "suspended") await mic.ctx.resume();
    return;
  }
  mic.stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  mic.ctx = new AudioContext();
  await mic.ctx.audioWorklet.addModule("/capteur.js");
  const source = mic.ctx.createMediaStreamSource(mic.stream);
  mic.node = new AudioWorkletNode(mic.ctx, "capteur");
  const mute = mic.ctx.createGain();
  mute.gain.value = 0;
  source.connect(mic.node);
  mic.node.connect(mute).connect(mic.ctx.destination);
  mic.node.port.onmessage = (e) => {
    const block = e.data;
    if (mic.target) mic.target.push(block);
    if (mic.meter) {
      let c = 0;
      for (let i = 0; i < block.length; i++) c = Math.max(c, Math.abs(block[i]));
      mic.meter.style.width = Math.min(100, Math.round(Math.sqrt(c) * 100)) + "%";
    }
  };
}

function capture(meter) {
  // Starts keeping the blocks; returns a function that stops and returns the sound.
  const blocks = [];
  mic.target = blocks;
  mic.meter = meter;
  return () => {
    mic.target = null;
    if (mic.meter) mic.meter.style.width = "0";
    mic.meter = null;
    return concat(blocks);
  };
}

function concat(blocks) {
  const n = blocks.reduce((s, b) => s + b.length, 0);
  const out = new Float32Array(n);
  let p = 0;
  for (const b of blocks) { out.set(b, p); p += b.length; }
  return out;
}

async function to16k(sound, rate) {
  if (rate === RATE) return sound;
  const n = Math.ceil(sound.length * RATE / rate);
  const octx = new OfflineAudioContext(1, n, RATE);
  const buffer = octx.createBuffer(1, sound.length, rate);
  buffer.copyToChannel(sound, 0);
  const src = octx.createBufferSource();
  src.buffer = buffer;
  src.connect(octx.destination);
  src.start();
  const rendered = await octx.startRendering();
  return rendered.getChannelData(0).slice(0);
}

function wav(sound) {
  const n = sound.length;
  const view = new DataView(new ArrayBuffer(44 + n * 2));
  const write = (p, s) => { for (let i = 0; i < s.length; i++) view.setUint8(p + i, s.charCodeAt(i)); };
  write(0, "RIFF"); view.setUint32(4, 36 + n * 2, true); write(8, "WAVE");
  write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true); view.setUint32(28, RATE * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  write(36, "data"); view.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const x = Math.max(-1, Math.min(1, sound[i]));
    view.setInt16(44 + i * 2, x < 0 ? x * 32768 : x * 32767, true);
  }
  return new Blob([view.buffer], { type: "audio/wav" });
}

function beep() {
  const o = mic.ctx.createOscillator();
  const g = mic.ctx.createGain();
  o.frequency.value = 880;
  g.gain.value = 0.15;
  o.connect(g).connect(mic.ctx.destination);
  o.start();
  o.stop(mic.ctx.currentTime + 0.15);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// --- Quality check, on the spot ----------------------------------------------

function quality(sound) {
  // 20 ms frames: peak, clipping, and where the voice is.
  const t = Math.round(RATE * 0.02);
  const rms = [];
  let peak = 0, clipped = 0;
  for (let i = 0; i < sound.length; i++) {
    const a = Math.abs(sound[i]);
    peak = Math.max(peak, a);
    if (a >= 0.999) clipped++;
  }
  for (let i = 0; i + t <= sound.length; i += t) {
    let s = 0;
    for (let j = i; j < i + t; j++) s += sound[j] * sound[j];
    rms.push(Math.sqrt(s / t));
  }
  const sorted = [...rms].sort((a, b) => a - b);
  const floor = sorted[Math.floor(sorted.length * 0.1)] || 0;
  const threshold = Math.max(0.006, floor * 4);
  const voice = rms.map((r) => r > threshold);
  const start = voice.indexOf(true), end = voice.lastIndexOf(true);
  const problems = [];
  if (peak < 0.02) problems.push("trop bas : rapprochez-vous ou parlez plus fort");
  if (clipped / sound.length > 0.001) problems.push("saturé : un peu moins fort ou plus loin");
  if (start < 0) problems.push("rien entendu");
  else if (end >= voice.length - 2) problems.push("la fin semble coupée : parlez un peu plus tôt");
  return { ok: problems.length === 0, problems, peak };
}

// --- The server ------------------------------------------------------------

async function api(path, options = {}) {
  const r = await fetch(path, { credentials: "same-origin", ...options });
  const body = r.headers.get("Content-Type")?.includes("json") ? await r.json() : null;
  if (!r.ok) throw new Error(body?.erreur || `erreur ${r.status}`);
  return body;
}

async function load() {
  state = await api("/api/etat" + (word ? `?mot=${encodeURIComponent(word)}` : ""));
  word = state.fiche.id;
  render();
}

function showError(message) {
  const e = $("erreur");
  e.textContent = message || "";
  e.classList.toggle("cache", !message);
}

async function upload(sound16, type, params) {
  const q = new URLSearchParams({ type, mot: word, ...params });
  return api("/api/prises?" + q, { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav(sound16) });
}

function verdictText(v) {
  if (!v) return "";
  const pct = Math.round(v.prob * 100), s = Math.round(v.seuil * 100);
  return v.entendu ? `modèle actuel : entendu (${pct} %, seuil ${s} %)` : `modèle actuel : PAS entendu (${pct} %, seuil ${s} %)`;
}

// --- Rendering -------------------------------------------------------------

function render() {
  const f = state.fiche, c = state.compte;
  $("qui").textContent = `${state.moi.locuteur}${state.moi.admin ? " · administrateur" : ""}`;
  $("onglet-nouveau").classList.toggle("cache", !state.moi.admin);
  $("onglet-reveils").classList.toggle("cache", !state.moi.admin);
  const sel = $("mot");
  sel.innerHTML = "";
  for (const m of state.mots) {
    const o = document.createElement("option");
    o.value = m.id; o.textContent = m.phrase; o.selected = m.id === word;
    sel.append(o);
  }
  $("phrase-pos").textContent = f.phrase;
  // The instruction this person has done least (on a tie, in list order).
  const pc = c.par_consigne || {};
  $("consigne").textContent = state.consignes.reduce((m, x) => ((pc[x] || 0) < (pc[m] || 0) ? x : m), state.consignes[0]);
  $("barre-pos").style.width = Math.min(100, (100 * c.positif) / f.positifs_vises) + "%";
  $("progres-pos").textContent = `${c.positif} / ${f.positifs_vises} prises` +
    (state.verdict && !state.modele ? " · pas encore de modèle pour ce mot : pas de verdict" : "");

  const negs = f.negatifs_proches || [];
  const target = negs.length * f.negatifs_par_phrase;
  const done = negs.reduce((s, p) => s + Math.min(c.negatif[p] || 0, f.negatifs_par_phrase), 0);
  if (!negs.includes(currentNeg) || (c.negatif[currentNeg] || 0) >= f.negatifs_par_phrase) {
    currentNeg = negs.find((p) => (c.negatif[p] || 0) < f.negatifs_par_phrase) || negs[0] || "";
  }
  $("phrase-neg").textContent = currentNeg ? `« ${currentNeg} »` : "aucune phrase proche";
  $("barre-neg").style.width = target ? Math.min(100, (100 * done) / target) + "%" : "0";
  $("progres-neg").textContent = `${done} / ${target} prises (${f.negatifs_par_phrase} par phrase)`;

  $("bloc-entrainer").classList.toggle("cache", !state.moi.admin);
  const d = state.dernier;
  $("etat-entrainement").textContent = state.demande
    ? `Entraînement demandé le ${state.demande.quand.slice(0, 16).replace("T", " ")} : il partira au prochain passage, quand une carte de bob sera libre.`
    : d?.echec ? `Dernier entraînement : ÉCHEC (${d.echec}).`
    : d?.version ? `Dernier entraînement : ${d.version}, seuil ${d.seuil}, ${d.fa_h == null ? "?" : d.fa_h.toFixed(2)} fausse(s) détection(s) par heure. Rapport sur le NAS.`
    : "";
  $("note-amb").textContent = `Votre ambiance enregistrée : ${Math.round(c.ambiance_s / 60)} min.`;
  renderList();
}

function renderList() {
  const ul = $("liste");
  ul.innerHTML = "";
  if (!state.prises.length) {
    ul.innerHTML = "<li class='note'>Aucune prise pour ce mot.</li>";
    return;
  }
  for (const p of state.prises) ul.append(takeRow(p));
}

function takeRow(p) {
  const li = document.createElement("li");
  const what = document.createElement("span");
  what.className = "quoi";
  const kind = { positif: "le mot", negatif: "phrase proche", ambiance: "ambiance" }[p.type];
  const detail = p.type === "positif" ? p.consigne : p.type === "negatif" ? `« ${p.phrase} »` : p.lieu;
  what.textContent = `${kind} · ${detail || ""} · ${(p.quand || "").slice(0, 16).replace("T", " ")} · ${p.duree} s`;
  li.append(what);
  const v = p.verdict || null;
  if (v) {
    const s = document.createElement("span");
    s.className = (p.type === "positif") === v.entendu ? "bon" : "alerte";
    s.textContent = verdictText(v);
    li.append(s);
  }
  if (p.type === "ambiance" && p.verdicts) {
    const falses = Object.entries(p.verdicts).filter(([, x]) => x.entendu).map(([m]) => m);
    if (falses.length) {
      const s = document.createElement("span");
      s.className = "alerte";
      s.textContent = `fausse détection : ${falses.join(", ")}`;
      li.append(s);
    }
  }
  const listen = document.createElement("button");
  listen.className = "second"; listen.textContent = "Écouter";
  listen.onclick = async () => {
    const r = await fetch("/api/son?chemin=" + encodeURIComponent(p.chemin), { credentials: "same-origin" });
    if (!r.ok) return showError("prise introuvable");
    new Audio(URL.createObjectURL(await r.blob())).play();
  };
  const del = document.createElement("button");
  del.className = "second"; del.textContent = "Effacer";
  del.onclick = async () => {
    try {
      await api("/api/effacer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ chemin: p.chemin }) });
      await load();
    } catch (e) { showError(e.message); }
  };
  li.append(listen, del);
  return li;
}

// A review: each take with its player, its problems, and a "keep" box
// ticked if it is good. Returns a promise of the kept takes.
function review(container, takes) {
  return new Promise((resolve) => {
    container.innerHTML = "";
    const ul = document.createElement("ul");
    ul.className = "prises revue";
    const boxes = takes.map((p, i) => {
      const li = document.createElement("li");
      const player = document.createElement("audio");
      player.controls = true;
      player.src = URL.createObjectURL(wav(p.sound));
      const label = document.createElement("label");
      label.style.fontWeight = "400"; label.style.margin = "0";
      const c = document.createElement("input");
      c.type = "checkbox"; c.checked = p.q.ok;
      label.append(c, ` garder${takes.length > 1 ? " la prise " + (i + 1) : ""}`);
      const n = document.createElement("span");
      n.className = p.q.ok ? "bon" : "alerte";
      n.textContent = p.q.ok ? "bon niveau" : p.q.problems.join(" · ");
      li.append(player, label, n);
      ul.append(li);
      return c;
    });
    const row = document.createElement("div");
    row.className = "rangee";
    const keep = document.createElement("button");
    keep.textContent = takes.length > 1 ? "Envoyer les prises cochées" : "Garder";
    const redo = document.createElement("button");
    redo.className = "second"; redo.textContent = "Recommencer";
    keep.onclick = () => { container.innerHTML = ""; resolve(takes.filter((_, i) => boxes[i].checked)); };
    redo.onclick = () => { container.innerHTML = ""; resolve([]); };
    row.append(keep, redo);
    container.append(ul, row);
  });
}

// --- Takes of the word and of the close phrases -------------------------------

async function countdown(element, seconds) {
  for (let s = seconds; s > 0; s--) {
    element.textContent = `${s}…`;
    await sleep(1000);
  }
}

async function oneTake(element, meter, windowS) {
  element.classList.add("enreg");
  element.textContent = "Parle !";
  const stop = capture(meter);
  await sleep(windowS * 1000);
  const raw = stop();
  element.classList.remove("enreg");
  element.textContent = "";
  const sound = await to16k(raw, mic.ctx.sampleRate);
  return { sound, q: quality(sound) };
}

async function record(type) {
  showError("");
  const pos = type === "positif";
  const button = $(pos ? "go-pos" : "go-neg");
  const element = $(pos ? "etat-pos" : "etat-neg");
  const meter = $(pos ? "vu-pos" : "vu-neg");
  const reviewEl = $(pos ? "revue-pos" : "revue-neg");
  button.disabled = true;
  try {
    await openMic();
    const instruction = $("consigne").textContent;
    const phrase = currentNeg;
    await countdown(element, Number($("delai").value));
    const takes = [];
    const n = pos && $("serie").checked ? SERIES : 1;
    for (let i = 0; i < n; i++) {
      if (n > 1) {
        element.textContent = `prise ${i + 1} / ${n}`;
        beep();
        await sleep(400);
      }
      takes.push(await oneTake(element, meter, pos ? POS_WINDOW_S : NEG_WINDOW_S));
      if (n > 1 && i < n - 1) await sleep(1500);
    }
    const kept = await review(reviewEl, takes);
    for (const p of kept) {
      const r = await upload(p.sound, type, pos ? { consigne: instruction } : { phrase });
      element.textContent = verdictText(r.verdict) || "envoyé";
    }
    await load();
  } catch (e) {
    showError(e.name === "NotAllowedError" ? "Le navigateur refuse le micro : autorisez-le pour cette page." : e.message);
  } finally {
    button.disabled = false;
  }
}

// --- The ambience ----------------------------------------------------------

const ambience = { active: false, lock: null, chunks: 0, duration: 0 };

async function toggleAmbience() {
  showError("");
  if (ambience.active) {
    ambience.active = false;
    return;
  }
  try {
    await openMic();
  } catch (e) {
    return showError(e.message);
  }
  ambience.active = true;
  $("go-amb").textContent = "Arrêter";
  try { ambience.lock = await navigator.wakeLock?.request("screen"); } catch { ambience.lock = null; }
  const element = $("etat-amb");
  const rate = mic.ctx.sampleRate;
  try {
    while (ambience.active) {
      const stop = capture($("vu-amb"));
      const start = Date.now();
      while (ambience.active && Date.now() - start < AMB_CHUNK_S * 1000) {
        element.textContent = `en cours · ${ambience.chunks} morceau(x) envoyé(s) · ${Math.round(ambience.duration / 60)} min`;
        await sleep(500);
      }
      const raw = stop();
      if (raw.length / rate < 5) break;
      const sound = await to16k(raw, rate);
      try {
        const r = await upload(sound, "ambiance", { lieu: $("lieu").value });
        ambience.chunks++;
        ambience.duration += r.duree;
        const falses = Object.entries(r.verdicts || {}).filter(([, x]) => x.entendu);
        if (falses.length) {
          r.type = "ambiance";
          $("detections-amb").prepend(takeRow(r));
        }
      } catch (e) {
        showError("morceau non envoyé : " + e.message);
      }
    }
  } finally {
    ambience.active = false;
    $("go-amb").textContent = "Démarrer";
    element.textContent = `arrêté · ${ambience.chunks} morceau(x) envoyé(s)`;
    try { await ambience.lock?.release(); } catch { /* already released */ }
    await load();
  }
}

// --- New word (administrator) ----------------------------------------------

async function suggest() {
  const r = await api("/api/suggestions?phrase=" + encodeURIComponent($("n-phrase").value));
  $("n-negatifs").value = r.negatifs_proches.join("\n");
}

async function createWord() {
  showError("");
  try {
    const f = await api("/api/mots", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        phrase: $("n-phrase").value,
        variantes: $("n-variantes").value.split(","),
        negatifs_proches: $("n-negatifs").value.split("\n"),
      }),
    });
    word = f.id;
    await load();
    show("positifs");
  } catch (e) { showError(e.message); }
}

// --- Wake-ups (administrator) ------------------------------------------------

async function loadWakes() {
  const ul = $("liste-reveils");
  try {
    const r = await api("/api/reveils");
    $("note-reveils").textContent = `Pas triés : effacés après ${r.jours} jours. ${r.reveils.length} à trier.`;
    ul.innerHTML = "";
    if (!r.reveils.length) ul.innerHTML = "<li class='note'>Aucun réveil à trier.</li>";
    for (const x of r.reveils) ul.append(wakeRow(x));
  } catch (e) { showError(e.message); }
}

function wakeRow(x) {
  const li = document.createElement("li");
  const what = document.createElement("span");
  what.className = "quoi";
  const score = x.score == null ? "?" : Math.round(x.score * 1000) / 1000;
  what.textContent = `${x.appareil} · ${(x.quand || "").slice(0, 16).replace("T", " ")} · score ${score}` +
    (x.seuil == null ? "" : ` (seuil ${x.seuil})`) + (x.tele ? ` · télé ${x.tele}` : "");
  li.append(what);
  if (x.verdict) {
    const s = document.createElement("span");
    s.className = "note";
    s.textContent = verdictText(x.verdict);
    li.append(s);
  }
  const listen = document.createElement("button");
  listen.className = "second"; listen.textContent = "Écouter";
  listen.onclick = async () => {
    const r = await fetch("/api/son?chemin=" + encodeURIComponent(x.chemin), { credentials: "same-origin" });
    if (!r.ok) return showError("réveil introuvable");
    new Audio(URL.createObjectURL(await r.blob())).play();
  };
  const sortAs = (comme) => async () => {
    try {
      await api("/api/reveils/trier", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ chemin: x.chemin, comme }) });
      await loadWakes();
    } catch (e) { showError(e.message); }
  };
  const falseWake = document.createElement("button");
  falseWake.textContent = "Faux réveil → négatif"; falseWake.onclick = sortAs("faux");
  const del = document.createElement("button");
  del.className = "second"; del.textContent = "Effacer"; del.onclick = sortAs("effacer");
  li.append(listen, falseWake, del);
  return li;
}

// --- Wiring ----------------------------------------------------------------

function show(tab) {
  for (const b of document.querySelectorAll("#onglets button")) b.setAttribute("aria-pressed", String(b.dataset.onglet === tab));
  for (const id of ["positifs", "negatifs", "ambiance", "mes", "nouveau", "reveils"]) $(id).classList.toggle("cache", id !== tab);
  if (tab === "reveils") loadWakes();
}

for (const b of document.querySelectorAll("#onglets button")) b.onclick = () => show(b.dataset.onglet);
$("mot").onchange = async (e) => { word = e.target.value; history.replaceState(null, "", "?mot=" + word); await load(); };
$("go-pos").onclick = () => record("positif");
$("go-neg").onclick = () => record("negatif");
$("autre-neg").onclick = () => {
  const negs = state.fiche.negatifs_proches || [];
  currentNeg = negs[(negs.indexOf(currentNeg) + 1) % negs.length] || "";
  $("phrase-neg").textContent = currentNeg ? `« ${currentNeg} »` : "";
};
$("go-amb").onclick = toggleAmbience;
$("entrainer").onclick = async () => {
  try {
    await api("/api/entrainer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mot: word }) });
    await load();
  } catch (e) { showError(e.message); }
};
$("n-suggerer").onclick = suggest;
$("n-creer").onclick = createWord;
$("tout-effacer").onclick = async () => {
  if ($("confirmer").value.trim() !== "EFFACER") return showError("Tapez EFFACER pour confirmer.");
  try {
    const r = await api("/api/effacer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tout: true, confirmation: "EFFACER" }) });
    $("confirmer").value = "";
    await load();
    showError(`${r.efface} prise(s) effacée(s).`);
  } catch (e) { showError(e.message); }
};
window.addEventListener("beforeunload", (e) => { if (ambience.active) e.preventDefault(); });

if (!window.isSecureContext || !navigator.mediaDevices) {
  showError("Le micro exige une connexion sécurisée (https://eveil.tptpt.net).");
}
load().catch((e) => showError(e.message));
