#!/usr/bin/env python3
"""The sound of meals, from the dining-room Voice PE to the NAS.

With the consent of the people recorded: within set time slots (the schedule
is in HA), over a limited period; kept 60 days after the end, then
deleted. This audio is used as negatives (and to measure false detections) by
the trainer, which already reads ambiance/*/*/*.wav.

The Voice PE (ha-iac config/esphome/home-assistant-voice-0a482a.yaml, block
« Enregistrement des repas ») sends over UDP, when its « Diffusion repas »
switch is on and Bob is not listening, packets of:
    2 bytes: sequence number (little-endian, +1 on each packet)
    the rest: 16-bit mono PCM at 16 kHz (the wake-word channel, gain ×4)

Here:
  - only from EVEIL_REPAS_SOURCE, and only during the planned slots and
    days: the rest is dropped, even if the device sends it;
  - 30 s chunks in ambiance/salle-a-manger/<day>/ (wav + json);
  - a gap (a lost packet, or nothing for GAP_S) drops the chunk in
    progress AND the HOLDBACK_S seconds before it: when Bob wakes up, the
    Voice PE goes quiet, and the « Ok Bob » that woke it must not be
    learned as a « no »;
  - on day end + EVEIL_REPAS_GARDE_JOURS, the whole folder is deleted.
Nothing is written anywhere else; no listening beyond that.
"""
import datetime as dt
import json
import logging
import os
import secrets
import shutil
import socket
import struct
import time
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger("repas")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DATA = Path(os.environ.get("EVEIL_DONNEES", "/donnees"))
FOLDER = DATA / "ambiance" / os.environ.get("EVEIL_REPAS_LIEU", "salle-a-manger")
PORT = int(os.environ.get("EVEIL_REPAS_PORT", "7051"))
SOURCE = os.environ.get("EVEIL_REPAS_SOURCE", "192.168.50.100")
ZONE = ZoneInfo("America/Toronto")
START = dt.date.fromisoformat(os.environ.get("EVEIL_REPAS_DEBUT", "2026-11-05"))
DAYS = int(os.environ.get("EVEIL_REPAS_JOURS", "14"))
END = START + dt.timedelta(days=DAYS)  # first day WITHOUT recording
KEEP_DAYS = int(os.environ.get("EVEIL_REPAS_GARDE_JOURS", "60"))
SLOTS = [tuple(dt.time.fromisoformat(h) for h in c.split("-"))
         for c in os.environ.get("EVEIL_REPAS_CRENEAUX", "HH:00-HH:00,HH:00-HH:00").split(",")]
RATE = 16000
CHUNK_S = 30
HOLDBACK_S = 3.0
GAP_S = 0.5


def in_a_slot(t):
    return START <= t.date() < END and any(a <= t.time() < b for a, b in SLOTS)


def wav(pcm):
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, RATE, 2 * RATE, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm)


def write(pcm, start):
    day = FOLDER / start.strftime("%Y%m%d")
    day.mkdir(parents=True, exist_ok=True)
    ident = start.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    (day / f"{ident}.wav").write_bytes(wav(pcm))
    meta = {"id": ident, "duree": round(len(pcm) / 2 / RATE, 2), "lieu": "repas",
            "appareil": "voice-pe salle à manger (diffusion repas)", "quand": start.isoformat(timespec="seconds")}
    (day / f"{ident}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return ident


def purge(now):
    if now.date() >= END + dt.timedelta(days=KEEP_DAYS) and FOLDER.exists():
        n = sum(1 for _ in FOLDER.rglob("*.wav"))
        shutil.rmtree(FOLDER)
        log.info("retention over (%s + %d days): %d chunk(s) deleted", END, KEEP_DAYS, n)


def main():
    log.info("meals: %s → %s, from %s to %s (excluded), slots %s, kept %d days after the end, port %d",
             SOURCE, FOLDER, START, END, ", ".join(f"{a:%H:%M}-{b:%H:%M}" for a, b in SLOTS), KEEP_DAYS, PORT)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", PORT))
    s.settimeout(1.0)
    buffer, start, last_num, last_t = bytearray(), None, None, 0.0
    dropped, written, next_purge = 0, 0, 0.0
    while True:
        now = dt.datetime.now(ZONE)
        if time.monotonic() >= next_purge:
            purge(now)
            next_purge = time.monotonic() + 3600
        try:
            packet, (ip, _) = s.recvfrom(65535)
        except socket.timeout:
            packet, ip = None, None
        t = time.monotonic()
        gap = buffer and (t - last_t > GAP_S)
        if packet is not None and ip == SOURCE and len(packet) > 2 and in_a_slot(now):
            num = packet[0] | (packet[1] << 8)
            if last_num is not None and num != (last_num + 1) & 0xFFFF:
                gap = True
            if gap:
                dropped += 1
                log.info("gap (wake-up or loss): %.1f s dropped", len(buffer) / 2 / RATE)
                buffer, start = bytearray(), None
            if start is None:
                start = now
            buffer += packet[2:]
            last_num, last_t = num, t
            if len(buffer) >= 2 * RATE * (CHUNK_S + HOLDBACK_S):
                n = 2 * RATE * CHUNK_S
                ident = write(bytes(buffer[:n]), start)
                written += 1
                buffer = buffer[n:]
                start = start + dt.timedelta(seconds=CHUNK_S)
                log.info("chunk %s written (%d written, %d dropped since startup)", ident, written, dropped)
        elif gap:
            dropped += 1
            log.info("end of stream: %.1f s dropped", len(buffer) / 2 / RATE)
            buffer, start, last_num = bytearray(), None, None


if __name__ == "__main__":
    main()
