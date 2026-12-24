"""Bob's voice: Qwen3-TTS spoken as it is made, over the Wyoming protocol.

Home Assistant sends the answer while the model is still writing it
(synthesize-start, synthesize-chunk..., synthesize-stop). Each finished
sentence goes to the card at once, and its sound leaves by pieces of about
0.6 s. One card, one voice at a time: a second caller waits.

A voice is a folder: <name>/reference.wav (a clean clip of a few seconds) and
<name>/reference.txt (what is said in it). They are read again at each
« describe » and each answer, so adding one needs no restart.
"""
import asyncio
import logging
import os
import re
import threading
import time

LOG = logging.getLogger("voix")
MODEL = os.environ.get("VOIX_MODELE", "/cache/modele")
VOICES = os.environ.get("VOIX_DOSSIER", "/cache/voix")
DEFAULT = os.environ.get("VOIX_DEFAUT", "fr-ca-male")
PORT = int(os.environ.get("VOIX_PORT", "10200"))
RATE = 24000
PIECE = 8              # codec steps per piece of sound, 12.5 a second

END = re.compile(r"(?<=[.!?…])[»\")]*\s+|\n+")
# A dot that does not end a sentence: « M. Tremblay », « 3. », « J. ».
NOT_AN_END = re.compile(r"(?:\b(?:M|MM|Mme|Mlle|Dr|Dre|St|Ste|av|boul|no|env|ex|etc|[A-Z])|^\s*\d+)\.$")
SHORT = 12             # shorter than this, a sentence is said with the next one


class Sentences:
    """Cuts a text that arrives by pieces into sentences."""

    def __init__(self):
        self.rest = ""

    def add(self, text):
        self.rest += text
        out, start, search = [], 0, 0
        while m := END.search(self.rest, search):
            search = m.end()
            head = self.rest[start:m.start()]
            # At the very end of what came, « 3. » may still become « 3.5 »,
            # but END wants a space after the dot: nothing to wait for.
            if NOT_AN_END.search(head) or len(head.strip()) < SHORT:
                continue
            out.append(self.rest[start:m.end()])
            start = m.end()
        self.rest = self.rest[start:]
        return [s for s in map(clean, out) if s]

    def end(self):
        last, self.rest = clean(self.rest), ""
        return [last] if last else []


def clean(text):
    """What is said, without what is only for the eye."""
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)             # links
    text = re.sub(r"^\s*(?:[-*•]|#+)\s+", "", text, flags=re.M)       # bullets, titles
    text = re.sub(r"[*_`#]+", "", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"\w", text) else ""


def longest(text):
    """Codec steps after which the engine has lost its way: about three times
    what the sentence takes to say."""
    return min(2048, 75 + 3 * len(text))


def voices(folder=VOICES):
    """{name: (clip, what it says)}"""
    out = {}
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        clip, said = f"{folder}/{name}/reference.wav", f"{folder}/{name}/reference.txt"
        if os.path.exists(clip) and os.path.exists(said):
            with open(said, encoding="utf-8") as f:
                out[name] = (clip, f.read().strip())
    return out


def choose(name, known):
    if name in known:
        return name
    if name:
        LOG.warning("unknown voice %r, using %s", name, DEFAULT)
    return DEFAULT if DEFAULT in known else next(iter(known))


class Engine:
    def __init__(self):
        from faster_qwen3_tts import FasterQwen3TTS
        self.net = FasterQwen3TTS.from_pretrained(MODEL)

    def speak(self, text, voice):
        """Pieces of 16-bit sound."""
        import numpy
        import torch
        clip, said = voice
        with torch.inference_mode():
            for sound, rate, _ in self.net.generate_voice_clone_streaming(
                    text=text, language="French", ref_audio=clip, ref_text=said,
                    chunk_size=PIECE, max_new_tokens=longest(text)):
                if rate != RATE:
                    raise RuntimeError(f"unexpected rate {rate}")
                sound = numpy.asarray(sound, dtype=numpy.float32).reshape(-1)
                yield (numpy.clip(sound, -1, 1) * 32767).astype("<i2").tobytes()


async def pieces(engine, text, voice):
    """The engine's generator, run in a thread. Leaving the loop early (the
    caller hung up) stops it at its next piece, and waits for that."""
    loop, queue, stop = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()

    def run():
        try:
            for sound in engine.speak(text, voice):
                if stop.is_set():
                    break
                loop.call_soon_threadsafe(queue.put_nowait, sound)
            loop.call_soon_threadsafe(queue.put_nowait, None)
        except Exception as e:
            loop.call_soon_threadsafe(queue.put_nowait, e)

    work = loop.run_in_executor(None, run)
    try:
        while (item := await queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        await asyncio.shield(work)


def info(names, engine="Qwen3-TTS 0.6B"):
    from wyoming.info import Attribution, Info, TtsProgram, TtsVoice
    qwen = Attribution(name="Qwen", url="https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    return Info(tts=[TtsProgram(
        name="Voix du labo", description=engine, attribution=qwen, installed=True, version="1",
        supports_synthesize_streaming=True,
        voices=[TtsVoice(name=n, description=n, attribution=qwen, installed=True, version="1",
                         languages=["fr-CA", "fr"]) for n in names])])


class Caller:
    """One connection of Home Assistant."""

    def __init__(self, engine, card, reader, writer):
        self.engine, self.card, self.reader, self.writer = engine, card, reader, writer

    def describe(self):
        return info(voices())

    async def send(self, event):
        from wyoming.event import async_write_event
        await async_write_event(event, self.writer)

    async def say(self, texts, name):
        """Says the sentences of an async iterator, as one sound."""
        from wyoming.audio import AudioChunk, AudioStart, AudioStop
        known = voices()
        name = choose(name, known)
        started, first, sent, count = time.perf_counter(), None, 0, 0
        await self.send(AudioStart(rate=RATE, width=2, channels=1).event())
        async for text in texts:
            count += 1
            async with self.card:
                sounds = pieces(self.engine, text, known[name])
                try:
                    async for sound in sounds:
                        first = first or time.perf_counter() - started
                        sent += len(sound)
                        await self.send(AudioChunk(audio=sound, rate=RATE, width=2, channels=1).event())
                finally:
                    await sounds.aclose()
        await self.send(AudioStop().event())
        # Never the text: these are the house's conversations.
        LOG.info("%s: %d sentence(s), first sound %.2f s, %.1f s of speech in %.1f s",
                 name, count, first or 0, sent / 2 / RATE, time.perf_counter() - started)

    async def stream(self, name):
        """synthesize-chunk events up to synthesize-stop, as sentences."""
        from wyoming.event import async_read_event
        from wyoming.tts import SynthesizeChunk, SynthesizeStop
        queue = asyncio.Queue()

        async def read():
            cut = Sentences()
            try:
                while event := await async_read_event(self.reader):
                    if SynthesizeChunk.is_type(event.type):
                        for s in cut.add(SynthesizeChunk.from_event(event).text):
                            queue.put_nowait(s)
                    elif SynthesizeStop.is_type(event.type):
                        for s in cut.end():
                            queue.put_nowait(s)
                        return
                    # « synthesize » here repeats the whole text, for servers
                    # that cannot stream: ignored.
                raise ConnectionResetError("hung up before synthesize-stop")
            finally:
                queue.put_nowait(None)

        async def sentences():
            while (s := await queue.get()) is not None:
                yield s

        reading = asyncio.create_task(read())
        try:
            await self.say(sentences(), name)
            await reading
        finally:
            reading.cancel()

    async def run(self):
        from wyoming.error import Error
        from wyoming.event import async_read_event
        from wyoming.info import Describe
        from wyoming.ping import Ping, Pong
        from wyoming.tts import Synthesize, SynthesizeStart, SynthesizeStopped
        try:
            while event := await async_read_event(self.reader):
                if Describe.is_type(event.type):
                    await self.send(self.describe().event())
                elif Ping.is_type(event.type):
                    await self.send(Pong(text=Ping.from_event(event).text).event())
                elif SynthesizeStart.is_type(event.type):
                    voice = SynthesizeStart.from_event(event).voice
                    await self.stream(voice.name if voice else None)
                    await self.send(SynthesizeStopped().event())
                elif Synthesize.is_type(event.type):
                    ask, cut = Synthesize.from_event(event), Sentences()
                    parts = cut.add(ask.text) + cut.end()

                    async def whole():
                        for s in parts:
                            yield s
                    await self.say(whole(), ask.voice.name if ask.voice else None)
        except (ConnectionError, asyncio.IncompleteReadError):
            LOG.info("the caller hung up")
        except Exception as e:
            LOG.exception("failed")
            try:
                await self.send(Error(text=type(e).__name__, code="synthese").event())
            except ConnectionError:
                pass
            if "CUDA" in str(e) or type(e).__name__ == "OutOfMemoryError":
                # A card that failed once stays failed for this process.
                LOG.error("the card failed: restarting")
                os._exit(1)
        finally:
            self.writer.close()


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    known = voices()
    if not known:
        raise SystemExit(f"no voice in {VOICES}")
    engine = Engine()
    # The first sentence builds the graphs: said before the port opens.
    for name in (choose(None, known),) * 2:
        t = time.perf_counter()
        async for _ in pieces(engine, "Bonjour, ceci est un essai.", known[name]):
            pass
        LOG.info("warm-up: %.1f s", time.perf_counter() - t)
    card = asyncio.Lock()
    server = await asyncio.start_server(lambda r, w: Caller(engine, card, r, w).run(), "0.0.0.0", PORT)
    LOG.info("ready on %d, voices: %s", PORT, ", ".join(known))
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
