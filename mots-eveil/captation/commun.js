// The microphone and the calls to the server, shared by the two pages (page.html, phrases.html), loaded
// before their own script. No library: the mic goes through an
// AudioWorklet (capteur.js), the sound is brought down to 16 kHz by an
// OfflineAudioContext and sent as 16-bit PCM WAV, the format the training
// expects. The mic is requested RAW (no echo cancellation, no noise
// suppression, no automatic gain): the browser's processing would skew
// what the model learns.
"use strict";

const RATE = 16000;
const $ = (id) => document.getElementById(id);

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

function wav(sound, rate = RATE) {
  const n = sound.length;
  const view = new DataView(new ArrayBuffer(44 + n * 2));
  const write = (p, s) => { for (let i = 0; i < s.length; i++) view.setUint8(p + i, s.charCodeAt(i)); };
  write(0, "RIFF"); view.setUint32(4, 36 + n * 2, true); write(8, "WAVE");
  write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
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

function quality(sound, rate = RATE) {
  // 20 ms frames: peak, clipping, and where the voice is.
  const t = Math.round(rate * 0.02);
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

function showError(message) {
  const e = $("erreur");
  e.textContent = message || "";
  e.classList.toggle("cache", !message);
}
