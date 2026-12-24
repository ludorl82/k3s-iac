"""The house's ears: Cohere Transcribe 2 over the Wyoming protocol.

Home Assistant sends one utterance (transcribe, audio-start, audio-chunk...,
audio-stop) and gets one transcript back. One card, one utterance at a time.

A silence filter (Silero) stands before the model: a speech model fed silence
or noise can invent a sentence, and Assist would act on it. Audio with no
speech answers an empty transcript, which Home Assistant turns into « nothing
heard » before the agent is called (history.md, Whisper without --vad-filter).
It does not judge speech that is there but too short to be understood.
"""
import asyncio
import logging
import os
import re
import time

LOG = logging.getLogger("stt")
MODEL = os.environ.get("STT_MODELE", "/cache/modele")
PORT = int(os.environ.get("STT_PORT", "10300"))
RATE = 16000
LANGUAGE = "fr"
# The model's languages (its card): anything else falls back to French.
LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
LONGEST_S = 60                 # a command is seconds long; what follows is dropped
SPEECH = 0.5                   # Silero's probability from which a frame is speech
# A lone « oui » is about 0.2 s of speech to Silero, noise and clicks stay
# under 0.1 (measured 2026-12-24): a confirmation must get through.
MIN_SPEECH_S = float(os.environ.get("STT_PAROLE_MIN", "0.1"))
MARGIN_S = 0.4                 # silence kept around the speech, so no word is cut


def speech_span(probabilities, frame_s, total_s):
    """(start, end) in seconds of what to transcribe, or None when there is not
    enough speech. `probabilities`: one per frame, in order."""
    voiced = [i for i, p in enumerate(probabilities) if p >= SPEECH]
    if len(voiced) * frame_s < MIN_SPEECH_S:
        return None
    return (max(0.0, voiced[0] * frame_s - MARGIN_S),
            min(total_s, (voiced[-1] + 1) * frame_s + MARGIN_S))


def language(name):
    """« fr-CA » -> « fr »."""
    short = (name or "").split("-")[0].split("_")[0].lower()
    return short if short in LANGUAGES else LANGUAGE


def clean(text):
    """The transcript, or nothing when it holds no word."""
    text = text.strip()
    return text if re.search(r"\w", text) else ""


class Engine:
    def __init__(self):
        import torch
        from pysilero_vad import SileroVoiceActivityDetector
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.torch = torch
        self.vad = SileroVoiceActivityDetector()
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.net = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
        # max_new_tokens rules (decode); without this, a warning at every request.
        self.net.generation_config.max_length = None

    def trim(self, pcm):
        """The part of 16 kHz, 16-bit mono sound that holds speech, or b""."""
        self.vad.reset()
        size = self.vad.chunk_bytes()
        probabilities = [self.vad.process_chunk(pcm[i:i + size]) for i in range(0, len(pcm) - size + 1, size)]
        span = speech_span(probabilities, size / 2 / RATE, len(pcm) / 2 / RATE)
        if span is None:
            return b""
        return pcm[int(span[0] * RATE) * 2:int(span[1] * RATE) * 2]

    def transcribe(self, pcm, lang):
        """What was said, or "" when the filter found no speech."""
        speech = self.trim(pcm)
        return self.decode(speech, lang) if speech else ""

    def decode(self, pcm, lang):
        """The model alone, on sound the filter has let through."""
        import numpy
        sound = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768
        with self.torch.inference_mode():
            inputs = self.processor.apply_transcription_request(sound, language=lang)
            inputs = inputs.to(self.net.device, dtype=self.net.dtype)
            # A few tokens a second is plenty: a model caught in a loop stops.
            out = self.net.generate(**inputs, max_new_tokens=32 + int(12 * len(sound) / RATE))
            return clean(self.processor.decode(out, skip_special_tokens=True,
                                               audio_chunk_index=inputs["audio_chunk_index"])[0])


def info():
    from wyoming.info import AsrModel, AsrProgram, Attribution, Info
    cohere = Attribution(name="Cohere Labs", url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0")
    return Info(asr=[AsrProgram(
        name="Oreilles du labo", description="Cohere Transcribe 2", attribution=cohere, installed=True, version="1",
        models=[AsrModel(name="cohere-transcribe-2", description="Cohere Transcribe 2", attribution=cohere,
                         installed=True, version="2.0", languages=["fr-CA", "fr-FR", "fr", "en-CA", "en-US", "en"])])])


class Caller:
    """One connection of Home Assistant."""

    def __init__(self, engine, card, reader, writer):
        self.engine, self.card, self.reader, self.writer = engine, card, reader, writer

    async def send(self, event):
        from wyoming.event import async_write_event
        await async_write_event(event, self.writer)

    async def answer(self, pcm, lang):
        from wyoming.asr import Transcript
        async with self.card:
            started = time.perf_counter()
            text = await asyncio.get_running_loop().run_in_executor(None, self.engine.transcribe, pcm, lang)
        # Never the text: these are the house's conversations.
        LOG.info("%.1f s of sound, %s in %.2f s", len(pcm) / 2 / RATE,
                 "heard" if text else "nothing", time.perf_counter() - started)
        await self.send(Transcript(text=text).event())

    async def run(self):
        from wyoming.asr import Transcribe
        from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStop
        from wyoming.error import Error
        from wyoming.event import async_read_event
        from wyoming.info import Describe
        from wyoming.ping import Ping, Pong
        convert = AudioChunkConverter(rate=RATE, width=2, channels=1)
        pcm, lang = bytearray(), LANGUAGE
        try:
            while event := await async_read_event(self.reader):
                if Describe.is_type(event.type):
                    await self.send(info().event())
                elif Ping.is_type(event.type):
                    await self.send(Pong(text=Ping.from_event(event).text).event())
                elif Transcribe.is_type(event.type):
                    pcm, lang = bytearray(), language(Transcribe.from_event(event).language)
                elif AudioChunk.is_type(event.type):
                    if len(pcm) < LONGEST_S * RATE * 2:
                        pcm += convert.convert(AudioChunk.from_event(event)).audio
                elif AudioStop.is_type(event.type):
                    await self.answer(bytes(pcm[:LONGEST_S * RATE * 2]), lang)
                    pcm, convert = bytearray(), AudioChunkConverter(rate=RATE, width=2, channels=1)
        except (ConnectionError, asyncio.IncompleteReadError):
            LOG.info("the caller hung up")
        except Exception as e:
            LOG.exception("failed")
            try:
                await self.send(Error(text=type(e).__name__, code="transcription").event())
            except ConnectionError:
                pass
            if "CUDA" in str(e) or type(e).__name__ == "OutOfMemoryError":
                # A card that failed once stays failed for this process.
                LOG.error("the card failed: restarting")
                os._exit(1)
        finally:
            self.writer.close()


async def main():
    import random
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = Engine()
    # The first request builds the graphs: done before the port opens, on noise
    # given to the model itself (the filter would stop it).
    started = time.perf_counter()
    engine.decode(bytes(random.getrandbits(8) if i % 2 == 0 else 0 for i in range(RATE * 4)), LANGUAGE)
    LOG.info("warm-up: %.1f s", time.perf_counter() - started)
    card = asyncio.Lock()
    server = await asyncio.start_server(lambda r, w: Caller(engine, card, r, w).run(), "0.0.0.0", PORT)
    LOG.info("ready on %d", PORT)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
