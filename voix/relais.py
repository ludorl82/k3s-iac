"""The relay: Bob keeps his voice when the one made in the house does not answer.

Home Assistant talks to this server only, over the Wyoming protocol, and an
Assist pipeline has no second voice engine. Each sentence is asked to the
house's voice (serveur.py, on vega); when it refuses, fails or stays silent,
Google Cloud says that sentence, from its beginning, and the rest of the
answer. The next answer goes back to the house as soon as it is there.

No card, no model: this runs where neither can take it down. Without a Google
key it still starts, and only passes the house's voice along.
"""
import asyncio
import logging
import os
import time

import serveur

LOG = logging.getLogger("relais")
HOST = os.environ.get("RELAIS_VOIX_HOTE", "voix")
HOST_PORT = int(os.environ.get("RELAIS_VOIX_PORT", "10200"))
PORT = int(os.environ.get("RELAIS_PORT", "10200"))
STATUS_PORT = int(os.environ.get("RELAIS_ETAT_PORT", "8080"))
KEY = os.environ.get("RELAIS_GOOGLE_CLE", "/google/key.json")
GOOGLE_VOICE = os.environ.get("RELAIS_GOOGLE_VOIX", "fr-CA-Chirp3-HD-Zubenelgenubi")

CONNECT = 1.0          # a machine that is off does not even refuse
SILENCE = 2.5          # the longest wait for the next piece of the house's voice
GOOGLE_SILENCE = 5.0
HOLD = 60              # after a failed sentence, how long the house is left alone
PROBE = 10             # between two questions to the house: « are you there? »
MISSES = 2             # unanswered in a row before it counts as absent
CHECK = 6 * 3600       # between two tries of Google, which nothing else exercises
CHECK_AGAIN = 600      # the same, after a failure


class Failed(Exception):
    """An engine did not say the sentence. Never carries the text."""


async def within(seconds, awaitable, what):
    try:
        async with asyncio.timeout(seconds):
            return await awaitable
    except TimeoutError:
        raise Failed(f"{what}: nothing after {seconds} s") from None


class House:
    """The voice made in the house, one sentence per connection."""
    name = "house"

    def __init__(self, host=HOST, port=HOST_PORT):
        self.host, self.port = host, port
        self.card = asyncio.Lock()  # one voice at a time: a wait here is no failure
        self.known = []             # voices, as the server last told them
        self.misses, self.held = MISSES, 0.0

    @property
    def ready(self):
        return self.misses < MISSES and time.monotonic() >= self.held

    def failed(self):
        self.held = time.monotonic() + HOLD

    async def connect(self):
        from wyoming.client import AsyncTcpClient
        client = AsyncTcpClient(self.host, self.port)
        try:
            await within(CONNECT, client.connect(), "connection")
        except OSError as e:
            raise Failed(f"connection: {type(e).__name__}") from None
        return client

    async def read(self, client, seconds):
        try:
            event = await within(seconds, client.read_event(), "answer")
        except (OSError, ValueError, asyncio.IncompleteReadError) as e:
            raise Failed(f"answer: {type(e).__name__}") from None
        if event is None:
            raise Failed("answer: hung up")
        return event

    async def ask(self, client, event):
        try:
            await within(CONNECT, client.write_event(event), "question")
        except OSError as e:
            raise Failed(f"question: {type(e).__name__}") from None

    @staticmethod
    async def close(client):
        try:
            await within(CONNECT, client.disconnect(), "closing")
        except (Failed, OSError):
            pass

    async def probe(self):
        from wyoming.info import Describe, Info
        before = self.misses < MISSES
        try:
            client = await self.connect()
            try:
                await self.ask(client, Describe().event())
                event = await self.read(client, SILENCE)
                if not Info.is_type(event.type):
                    raise Failed(f"answer: {event.type}")
                self.known = [v.name for p in Info.from_event(event).tts for v in p.voices]
                self.misses = 0
            finally:
                await self.close(client)
        except Failed as e:
            self.misses += 1
            if self.misses == MISSES:
                LOG.warning("the house's voice is absent (%s)", e)
        if self.misses == 0 and not before:
            LOG.info("the house's voice is there")

    async def speak(self, text, voice):
        from wyoming.audio import AudioChunk, AudioStart, AudioStop
        from wyoming.error import Error
        from wyoming.tts import Synthesize, SynthesizeVoice
        async with self.card:
            client = await self.connect()
            try:
                await self.ask(client, Synthesize(
                    text=text, voice=SynthesizeVoice(name=voice) if voice else None).event())
                heard = False
                while True:
                    event = await self.read(client, SILENCE)
                    if AudioChunk.is_type(event.type):
                        chunk = AudioChunk.from_event(event)
                        if (chunk.rate, chunk.width, chunk.channels) != (serveur.RATE, 2, 1):
                            raise Failed("answer: unexpected sound format")
                        heard = heard or bool(chunk.audio)
                        yield chunk.audio
                    elif AudioStop.is_type(event.type):
                        if not heard:
                            raise Failed("answer: no sound")
                        return
                    elif Error.is_type(event.type):
                        raise Failed("answer: error")
                    elif not AudioStart.is_type(event.type):
                        raise Failed(f"answer: {event.type}")
            finally:
                await self.close(client)


class Google:
    """Google Cloud, one streaming call per sentence."""
    name = "google"
    ready = True

    def __init__(self, client, voice=GOOGLE_VOICE):
        self.client, self.voice = client, voice
        self.works = None  # not tried yet

    @classmethod
    def from_key(cls, path=KEY):
        if not os.path.exists(path):
            return None
        try:
            from google.cloud import texttospeech
            return cls(texttospeech.TextToSpeechAsyncClient.from_service_account_file(path))
        except Exception as e:  # a bad relief must not silence the house's voice
            LOG.error("the key at %s cannot be used (%s)", path, type(e).__name__)
            return None

    def failed(self):
        pass

    async def speak(self, text, voice):
        from google.api_core.exceptions import GoogleAPIError
        from google.auth.exceptions import GoogleAuthError
        from google.cloud import texttospeech as g

        async def requests():
            yield g.StreamingSynthesizeRequest(streaming_config=g.StreamingSynthesizeConfig(
                voice=g.VoiceSelectionParams(language_code=self.voice[:5], name=self.voice),
                streaming_audio_config=g.StreamingAudioConfig(
                    audio_encoding=g.AudioEncoding.PCM, sample_rate_hertz=serveur.RATE)))
            yield g.StreamingSynthesizeRequest(input=g.StreamingSynthesisInput(text=text))

        heard, call = False, None
        try:
            call = await within(GOOGLE_SILENCE, self.client.streaming_synthesize(requests()), "call")
            answers = aiter(call)
            while (answer := await within(GOOGLE_SILENCE, anext(answers, None), "answer")) is not None:
                if answer.audio_content:
                    heard = True
                    yield answer.audio_content
        except (GoogleAPIError, GoogleAuthError) as e:
            # The type only: the message could quote the request.
            raise Failed(type(e).__name__) from None
        finally:
            if call is not None and hasattr(call, "cancel"):
                call.cancel()
        if not heard:
            raise Failed("answer: no sound")

    async def check(self):
        """Says one word to nobody: a relief that expired must not be found out
        on the day it is needed."""
        try:
            async for _ in self.speak("Bonjour.", None):
                pass
            if not self.works:
                LOG.info("google: tried, it works")
            self.works = True
        except Failed as e:
            LOG.error("google: tried, it fails (%s)", e)
            self.works = False


class Relay:
    def __init__(self, house, google=None):
        self.house, self.google = house, google

    def order(self, relieved):
        """Who to ask, in order. An answer that went to Google stays there: one
        change of voice, not one per sentence. The house stays the last resort."""
        if self.google is None:
            return [self.house]
        if self.house.ready and not relieved:
            return [self.house, self.google]
        return [self.google, self.house]

    async def sentence(self, text, voice, relieved):
        """(engine, piece of sound) of whoever says it in the end."""
        for engine in self.order(relieved):
            sounds = engine.speak(text, voice)
            try:
                async for sound in sounds:
                    yield engine, sound
                return
            except Failed as e:
                LOG.warning("%s did not say a sentence (%s)", engine.name, e)
                engine.failed()
            finally:
                await sounds.aclose()
        raise Failed("no voice left")

    def state(self):
        """(ok, a line for Kuma)"""
        google = {None: "not tried yet", True: "ok", False: "FAILS"}[self.google.works] if self.google else "NO KEY"
        ok = self.house.ready and self.google is not None and self.google.works is not False
        return ok, f"house: {'ok' if self.house.ready else 'ABSENT'}, google: {google}"


class Caller(serveur.Caller):
    """One connection of Home Assistant. Reading and cutting are serveur.py's."""

    def __init__(self, relay, reader, writer):
        super().__init__(None, None, reader, writer)
        self.relay = relay

    def describe(self):
        return serveur.info(self.relay.house.known or [serveur.DEFAULT], "Qwen3-TTS 0.6B, relieved by Google Cloud")

    async def say(self, texts, name):
        from wyoming.audio import AudioChunk, AudioStart, AudioStop
        sound = {"rate": serveur.RATE, "width": 2, "channels": 1}
        started, first, sent, count, relieved = time.perf_counter(), None, 0, 0, 0
        await self.send(AudioStart(**sound).event())
        async for text in texts:
            count += 1
            engine, pieces = None, self.relay.sentence(text, name, relieved > 0)
            try:
                async for engine, piece in pieces:
                    first = first or time.perf_counter() - started
                    sent += len(piece)
                    await self.send(AudioChunk(audio=piece, **sound).event())
            finally:
                await pieces.aclose()
            relieved += engine is self.relay.google
        await self.send(AudioStop().event())
        # Never the text: these are the house's conversations.
        LOG.info("%d sentence(s), %d by google, first sound %.2f s, %.1f s of speech in %.1f s",
                 count, relieved, first or 0, sent / 2 / serveur.RATE, time.perf_counter() - started)


async def status(relay, reader, writer):
    """200 when both voices are there, 503 otherwise, for Kuma."""
    try:
        async with asyncio.timeout(5):
            await reader.readline()
            ok, line = relay.state()
            body = f"{line}\n".encode()
            writer.write(b"HTTP/1.0 %s\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n\r\n%s"
                         % (b"200 OK" if ok else b"503 Service Unavailable", len(body), body))
            await writer.drain()
    except (OSError, ValueError, TimeoutError):
        pass
    finally:
        writer.close()


async def watch_house(house):
    while True:
        await asyncio.sleep(PROBE)
        await house.probe()


async def watch_google(google):
    while True:
        await google.check()
        await asyncio.sleep(CHECK if google.works else CHECK_AGAIN)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    relay = Relay(House(), Google.from_key())
    await relay.house.probe()  # its voices, before Home Assistant asks for them
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(watch_house(relay.house))
        if relay.google:
            tasks.create_task(watch_google(relay.google))
        else:
            LOG.warning("no usable key at %s: nobody relieves the house's voice", KEY)
        voice = await asyncio.start_server(lambda r, w: Caller(relay, r, w).run(), "0.0.0.0", PORT)
        state = await asyncio.start_server(lambda r, w: status(relay, r, w), "0.0.0.0", STATUS_PORT)
        LOG.info("ready on %d, %s", PORT, relay.state()[1])
        async with voice, state:
            await asyncio.gather(voice.serve_forever(), state.serve_forever())


if __name__ == "__main__":
    asyncio.run(main())
