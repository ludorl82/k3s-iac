"""The relay: Bob keeps his voice and his ears when those of the house are out.

Home Assistant talks to this server only, over the Wyoming protocol, and an
Assist pipeline has no second engine, neither to speak nor to listen.

The voice: each sentence is asked to the house's (serveur.py, on an arcade's card); when it
refuses, fails or stays silent, Google Cloud says that sentence, from its
beginning, and the rest of the answer.

The ears: what was said is kept in memory until it is written down, by the
house's (stt_serveur.py, on an arcade's card) or, when they fail, by Google Cloud.
Nobody has to say it twice.

The next request goes back to the house as soon as it is there. No card, no
model: this runs where neither can take it down. Without a Google key it still
starts, and only passes the house's engines along.
"""
import asyncio
import logging
import os
import time

import serveur
import stt_serveur

LOG = logging.getLogger("relais")
VOICE_HOST = os.environ.get("RELAIS_VOIX_HOTE", "voix")
EARS_HOST = os.environ.get("RELAIS_STT_HOTE", "stt")
STATUS_PORT = int(os.environ.get("RELAIS_ETAT_PORT", "8080"))
KEY = os.environ.get("RELAIS_GOOGLE_CLE", "/google/key.json")
GOOGLE_VOICE = os.environ.get("RELAIS_GOOGLE_VOIX", "fr-CA-Chirp3-HD-Zubenelgenubi")
GOOGLE_MODEL = os.environ.get("RELAIS_GOOGLE_STT", "latest_short")

CONNECT = 1.0          # a machine that is off does not even refuse
SILENCE = 2.5          # the longest wait for the next piece of the house's voice
EARS_SILENCE = 3.0     # the same for a transcript, plus a tenth of the sound's length
GOOGLE_SILENCE = 5.0
GOOGLE_LONGEST = 59    # seconds of sound: its limit in one call is a minute
HOLD = 60              # after a failed sentence, how long the house is left alone
PROBE = 10             # between two questions to the house: « are you there? »
MISSES = 2             # unanswered in a row before it counts as absent
CHECK = 6 * 3600       # between two tries of Google's voice, which nothing else exercises
EARS_CHECK = 24 * 3600 # the same for its ears: fewer free seconds
CHECK_AGAIN = 600      # the same, after a failure


class Failed(Exception):
    """An engine did not do its part. Never carries the text."""


async def within(seconds, awaitable, what):
    try:
        async with asyncio.timeout(seconds):
            return await awaitable
    except TimeoutError:
        raise Failed(f"{what}: nothing after {seconds} s") from None


class House:
    """An engine of the house, one connection per request."""
    name = "house"
    what = host = port = None

    def __init__(self, host=None, port=None):
        self.host, self.port = host or self.host, port or self.port
        self.card = asyncio.Lock()  # one request at a time: a wait here is no failure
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
                LOG.warning("the house's %s absent (%s)", self.what, e)
        if self.misses == 0 and not before:
            LOG.info("the house's %s there", self.what)


class HouseVoice(House):
    what, host, port = "voice is", VOICE_HOST, 10200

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


class HouseEars(House):
    what, host, port = "ears are", EARS_HOST, 10300

    async def transcribe(self, pcm, lang):
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioChunk, AudioStart, AudioStop
        from wyoming.error import Error
        sound = {"rate": stt_serveur.RATE, "width": 2, "channels": 1}
        async with self.card:
            client = await self.connect()
            try:
                await self.ask(client, Transcribe(language=lang).event())
                await self.ask(client, AudioStart(**sound).event())
                for i in range(0, len(pcm), 32000):
                    await self.ask(client, AudioChunk(audio=pcm[i:i + 32000], **sound).event())
                await self.ask(client, AudioStop().event())
                event = await self.read(client, EARS_SILENCE + len(pcm) / 2 / stt_serveur.RATE / 10)
                if Transcript.is_type(event.type):
                    return Transcript.from_event(event).text
                raise Failed("answer: error" if Error.is_type(event.type) else f"answer: {event.type}")
            finally:
                await self.close(client)


class Google:
    """Google Cloud, the relief."""
    name = "google"
    ready = True
    every = CHECK

    def __init__(self, client):
        self.client = client
        self.works = None  # not tried yet

    @classmethod
    def from_key(cls, path=KEY):
        if not os.path.exists(path):
            return None
        try:
            return cls(cls.library().from_service_account_file(path))
        except Exception as e:  # a bad relief must not silence the house
            LOG.error("the key at %s cannot be used (%s)", path, type(e).__name__)
            return None

    def failed(self):
        pass

    async def check(self):
        """A relief that expired must not be found out on the day it is needed."""
        try:
            await self.attempt()
            if not self.works:
                LOG.info("google's %s: tried, ok", self.what)
            self.works = True
        except Failed as e:
            LOG.error("google's %s: tried, FAILS (%s)", self.what, e)
            self.works = False


class GoogleVoice(Google):
    """One streaming call per sentence."""
    what, voice = "voice", GOOGLE_VOICE

    @staticmethod
    def library():
        from google.cloud import texttospeech
        return texttospeech.TextToSpeechAsyncClient

    async def attempt(self):
        """Says one word to nobody."""
        async for _ in self.speak("Bonjour.", None):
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


class GoogleEars(Google):
    what, every = "ears", EARS_CHECK

    @staticmethod
    def library():
        from google.cloud import speech_v1
        return speech_v1.SpeechAsyncClient

    async def attempt(self):
        """Listens to half a second of silence: proves the access, not the hearing."""
        await self.transcribe(bytes(stt_serveur.RATE), stt_serveur.LANGUAGE)

    async def transcribe(self, pcm, lang):
        from google.api_core.exceptions import GoogleAPIError
        from google.auth.exceptions import GoogleAuthError
        from google.cloud import speech_v1 as g
        try:
            answer = await within(GOOGLE_SILENCE, self.client.recognize(
                config=g.RecognitionConfig(
                    encoding=g.RecognitionConfig.AudioEncoding.LINEAR16,
                    sample_rate_hertz=stt_serveur.RATE, model=GOOGLE_MODEL,
                    language_code={"fr": "fr-CA", "en": "en-CA"}.get(lang, "fr-CA")),
                audio=g.RecognitionAudio(content=pcm[:GOOGLE_LONGEST * stt_serveur.RATE * 2]),
                retry=None), "answer")
        except (GoogleAPIError, GoogleAuthError) as e:
            raise Failed(type(e).__name__) from None
        # Nothing heard is an answer, and the right one for a noise.
        return " ".join(r.alternatives[0].transcript.strip() for r in answer.results if r.alternatives)


class Relay:
    """One of the house's engines and its relief."""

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

    async def transcribe(self, pcm, lang):
        """(engine, transcript) of whoever hears it in the end. An empty
        transcript is an answer, not a failure: the house found no speech, and
        asking Google too would send it every noise of the room."""
        for engine in self.order(False):
            try:
                return engine, await engine.transcribe(pcm, lang)
            except Failed as e:
                LOG.warning("%s did not transcribe (%s)", engine.name, e)
                engine.failed()
        raise Failed("no ears left")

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
        return ok, f"{self.house.what.split()[0]}: {'ok' if self.house.ready else 'ABSENT'}, google: {google}"


class Caller(serveur.Caller):
    """One connection to the voice. Reading and cutting are serveur.py's."""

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


class Listener(stt_serveur.Caller):
    """One connection to the ears. Reading the sound is stt_serveur.py's."""

    def __init__(self, relay, reader, writer):
        super().__init__(None, None, reader, writer)
        self.relay = relay

    async def answer(self, pcm, lang):
        from wyoming.asr import Transcript
        started = time.perf_counter()
        engine, text = await self.relay.transcribe(pcm, lang) if pcm else (self.relay.house, "")
        # Never the text: these are the house's conversations.
        LOG.info("%.1f s of sound, %s by %s in %.2f s", len(pcm) / 2 / stt_serveur.RATE,
                 "heard" if text else "nothing", engine.name, time.perf_counter() - started)
        await self.send(Transcript(text=text).event())


async def status(relays, reader, writer):
    """200 when every engine and its relief are there, 503 otherwise, for Kuma."""
    try:
        async with asyncio.timeout(5):
            await reader.readline()
            states = [relay.state() for relay in relays]
            ok = all(state[0] for state in states)
            body = "".join(f"{state[1]}\n" for state in states).encode()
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
        await asyncio.sleep(google.every if google.works else CHECK_AGAIN)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    voice = Relay(HouseVoice(), GoogleVoice.from_key())
    ears = Relay(HouseEars(), GoogleEars.from_key())
    relays = (voice, ears)
    # The voices, before Home Assistant asks for them.
    await asyncio.gather(*(relay.house.probe() for relay in relays))
    async with asyncio.TaskGroup() as tasks:
        for relay in relays:
            tasks.create_task(watch_house(relay.house))
            if relay.google:
                tasks.create_task(watch_google(relay.google))
            else:
                LOG.warning("no usable key at %s: nobody relieves the house's %s", KEY, relay.house.what.split()[0])
        for port, talk in ((voice.house.port, lambda r, w: Caller(voice, r, w).run()),
                           (ears.house.port, lambda r, w: Listener(ears, r, w).run()),
                           (STATUS_PORT, lambda r, w: status(relays, r, w))):
            server = await asyncio.start_server(talk, "0.0.0.0", port)
            tasks.create_task(server.serve_forever())
        LOG.info("ready, %s", "; ".join(relay.state()[1] for relay in relays))


if __name__ == "__main__":
    asyncio.run(main())
