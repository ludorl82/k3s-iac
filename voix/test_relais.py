"""Offline tests of the relay: every way the house's voice and ears can fail, on
real sockets, and Google's libraries against a local server."""
import asyncio
import contextlib
import tempfile
import unittest
from unittest import mock

import relais
import serveur
import stt_serveur

try:
    import wyoming  # noqa: F401
except ImportError:
    wyoming = None
try:
    import grpc
    from google.cloud import speech_v1, texttospeech
except ImportError:
    grpc = None

HOUSE, CLOUD = b"\1\0" * 10, b"\2\0" * 10


class FakeHouse:
    """serveur.py as seen from the relay. `mode` is how it fails."""

    def __init__(self, mode="ok"):
        self.mode, self.asked = mode, []

    async def run(self, reader, writer):
        from wyoming.audio import AudioChunk, AudioStart, AudioStop
        from wyoming.error import Error
        from wyoming.event import async_read_event, async_write_event
        from wyoming.info import Describe
        from wyoming.tts import Synthesize

        async def send(e):
            await async_write_event(e.event(), writer)
        sound = {"rate": serveur.RATE, "width": 2, "channels": 1}
        try:
            while event := await async_read_event(reader):
                if Describe.is_type(event.type):
                    if self.mode != "deaf":
                        await send(serveur.info(["fr-ca-male", "autre"]))
                    continue
                ask = Synthesize.from_event(event)
                self.asked.append((ask.text, ask.voice.name if ask.voice else None))
                mode = self.mode
                if mode == "second" and len(self.asked) == 2:
                    mode = "stall"
                if mode == "error":
                    await send(Error(text="RuntimeError"))
                    return
                await send(AudioStart(**sound))
                if mode in ("silent", "deaf"):
                    await asyncio.sleep(60)
                if mode != "empty":
                    await send(AudioChunk(audio=HOUSE, **sound))
                if mode == "hangup":
                    return
                if mode == "stall":
                    await asyncio.sleep(60)
                await send(AudioStop())
        except ConnectionError:
            pass
        finally:
            writer.close()


class FakeGoogle(relais.GoogleVoice):
    def __init__(self, broken=False):
        super().__init__(None)
        self.broken, self.asked = broken, []

    async def speak(self, text, voice):
        self.asked.append(text)
        if self.broken:
            raise relais.Failed("broken")
        yield CLOUD


A, B, C = "La porte est fermée.", "La lumière est éteinte.", "Il fait beau dehors."


@unittest.skipUnless(wyoming, "needs the wyoming package")
class Relief(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name, value in {"SILENCE": 0.2, "CONNECT": 0.2}.items():
            patch = mock.patch.object(relais, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    @contextlib.asynccontextmanager
    async def relay(self, mode="ok", google=True, broken=False):
        self.fake = FakeHouse(mode)
        house = await asyncio.start_server(self.fake.run, "127.0.0.1", 0)
        port = house.sockets[0].getsockname()[1]
        if mode == "off":
            house.close()
        self.google = FakeGoogle(broken) if google else None
        relay = relais.Relay(relais.HouseVoice("127.0.0.1", port), self.google)
        await relay.house.probe()
        self.front = await asyncio.start_server(
            lambda r, w: relais.Caller(relay, r, w).run(), "127.0.0.1", 0)
        try:
            yield relay
        finally:
            self.front.close()
            house.close()

    async def say(self, *texts, voice=None):
        """What Home Assistant hears: "h" and "g" per piece, "error"."""
        from wyoming.audio import AudioChunk
        from wyoming.client import AsyncTcpClient
        from wyoming.tts import SynthesizeChunk, SynthesizeStart, SynthesizeStop, SynthesizeVoice
        async with AsyncTcpClient(*self.front.sockets[0].getsockname()) as c:
            await c.write_event(SynthesizeStart(voice=SynthesizeVoice(name=voice) if voice else None).event())
            for t in texts:
                await c.write_event(SynthesizeChunk(text=t + " ").event())
            await c.write_event(SynthesizeStop().event())
            heard = ""
            while e := await asyncio.wait_for(c.read_event(), 5):
                if AudioChunk.is_type(e.type):
                    heard += {HOUSE: "h", CLOUD: "g"}[AudioChunk.from_event(e).audio]
                elif e.type in ("error", "synthesize-stopped"):
                    return heard + ("error" if e.type == "error" else "")

    async def test_the_house_speaks_when_it_can(self):
        async with self.relay():
            self.assertEqual(await self.say(A, B, voice="autre"), "hh")
            self.assertEqual(self.fake.asked, [(A, "autre"), (B, "autre")])
            self.assertEqual(self.google.asked, [])

    async def test_every_failure_goes_to_google(self):
        for mode in ("off", "error", "silent", "deaf", "empty"):
            with self.subTest(mode):
                async with self.relay(mode):
                    self.assertEqual(await self.say(A, B), "gg")
                    self.assertEqual(self.google.asked, [A, B])

    async def test_cut_in_the_middle_is_said_again(self):
        for mode in ("hangup", "stall"):
            with self.subTest(mode):
                async with self.relay(mode):
                    self.assertEqual(await self.say(A, B), "hgg")
                    self.assertEqual(self.google.asked, [A, B])

    async def test_google_takes_over_from_the_failed_sentence(self):
        async with self.relay("second"):
            self.assertEqual(await self.say(A, B, C), "hhgg")
            self.assertEqual(self.google.asked, [B, C])

    async def test_an_absent_house_is_not_asked(self):
        async with self.relay("deaf") as relay:
            await relay.house.probe()
            self.assertFalse(relay.house.ready)
            self.assertEqual(await self.say(A), "g")
            self.assertEqual(self.fake.asked, [])

    async def test_the_way_back(self):
        async with self.relay("error") as relay:
            self.assertEqual(await self.say(A), "g")
            self.fake.mode = "ok"
            self.assertEqual(await self.say(A), "g")  # left alone for a minute
            relay.house.held = 0
            self.assertEqual(await self.say(A), "h")

    async def test_one_missed_probe_is_not_an_absence(self):
        async with self.relay() as relay:
            self.fake.mode = "deaf"
            await relay.house.probe()
            self.assertTrue(relay.house.ready)
            await relay.house.probe()
            self.assertFalse(relay.house.ready)
            self.fake.mode = "ok"
            await relay.house.probe()
            self.assertTrue(relay.house.ready)

    async def test_the_house_is_the_last_resort(self):
        async with self.relay(broken=True) as relay:
            relay.house.failed()
            self.assertEqual(await self.say(A), "h")

    async def test_nobody_left_is_told(self):
        async with self.relay("error", broken=True):
            self.assertEqual(await self.say(A), "error")

    async def test_without_a_key(self):
        async with self.relay(google=False) as relay:
            self.assertEqual(await self.say(A), "h")
            self.assertFalse(relay.state()[0])
            self.fake.mode = "error"
            self.assertEqual(await self.say(A), "error")

    async def test_waiting_for_the_card_is_not_a_failure(self):
        async with self.relay() as relay:
            async with relay.house.card:
                asked = asyncio.create_task(self.say(A))
                await asyncio.sleep(3 * relais.SILENCE)
            self.assertEqual(await asked, "h")

    async def test_a_caller_who_hangs_up_frees_the_card(self):
        from wyoming.client import AsyncTcpClient
        from wyoming.tts import Synthesize
        async with self.relay("stall") as relay:
            async with AsyncTcpClient(*self.front.sockets[0].getsockname()) as c:
                await c.write_event(Synthesize(text=A).event())
                await c.read_event()
            await asyncio.sleep(3 * relais.SILENCE)
            self.assertFalse(relay.house.card.locked())

    async def test_a_bad_key_is_no_key(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            f.write("not a key")
            f.flush()
            for engine in (relais.GoogleVoice, relais.GoogleEars):
                self.assertIsNone(engine.from_key(f.name))
        self.assertIsNone(relais.GoogleVoice.from_key("/nowhere/key.json"))

    async def test_describe_with_the_house_off(self):
        from wyoming.client import AsyncTcpClient
        from wyoming.info import Describe, Info
        for mode, names in {"ok": ["fr-ca-male", "autre"], "off": [serveur.DEFAULT]}.items():
            async with self.relay(mode):
                async with AsyncTcpClient(*self.front.sockets[0].getsockname()) as c:
                    await c.write_event(Describe().event())
                    tts = Info.from_event(await c.read_event()).tts[0]
                self.assertEqual([v.name for v in tts.voices], names)
                self.assertTrue(tts.supports_synthesize_streaming)

    async def test_status(self):
        async def get(relay):
            server = await asyncio.start_server(lambda r, w: relais.status([relay], r, w), "127.0.0.1", 0)
            async with server:
                r, w = await asyncio.open_connection(*server.sockets[0].getsockname())
                w.write(b"GET / HTTP/1.1\r\n\r\n")
                answer = await r.read()
                w.close()
                return answer.split()[1]
        async with self.relay() as relay:
            self.assertEqual(await get(relay), b"200")
            self.google.broken = True
            await self.google.check()
            self.assertEqual(await get(relay), b"503")


class FakeEars(stt_serveur.Caller):
    """The real server's exchange, on a model that is not there."""
    mode, heard = "ok", None

    async def answer(self, pcm, lang):
        from wyoming.asr import Transcript
        type(self).heard.append((pcm, lang))
        if self.mode == "error":
            raise RuntimeError("broken")
        if self.mode == "silent":
            await asyncio.sleep(60)
        if self.mode == "hangup":
            raise ConnectionResetError
        await self.send(Transcript(text="" if self.mode == "noise" else "maison").event())


class FakeGoogleEars(relais.GoogleEars):
    def __init__(self, broken=False):
        super().__init__(None)
        self.broken, self.heard = broken, []

    async def transcribe(self, pcm, lang):
        self.heard.append((pcm, lang))
        if self.broken:
            raise relais.Failed("broken")
        return "google"


SAID = bytes(range(256)) * 375  # 3 s


@unittest.skipUnless(wyoming, "needs the wyoming package")
class ReliefOfTheEars(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name, value in {"EARS_SILENCE": 0.1, "SILENCE": 0.2, "CONNECT": 0.2}.items():
            patch = mock.patch.object(relais, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    async def hear(self, mode="ok", broken=False, google=True, said=SAID, times=1):
        """What Home Assistant gets, per utterance; None for an error."""
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioChunk, AudioStart, AudioStop
        from wyoming.client import AsyncTcpClient
        sound = {"rate": 16000, "width": 2, "channels": 1}
        FakeEars.mode, FakeEars.heard = mode, []
        card = asyncio.Lock()
        house = await asyncio.start_server(lambda r, w: FakeEars(None, card, r, w).run(), "127.0.0.1", 0)
        port = house.sockets[0].getsockname()[1]
        if mode == "off":
            house.close()
        self.google = FakeGoogleEars(broken) if google else None
        self.relay = relais.Relay(relais.HouseEars("127.0.0.1", port), self.google)
        await self.relay.house.probe()
        front = await asyncio.start_server(lambda r, w: relais.Listener(self.relay, r, w).run(), "127.0.0.1", 0)
        got = []
        try:
            for _ in range(times):
                async with AsyncTcpClient(*front.sockets[0].getsockname()) as c:
                    await c.write_event(Transcribe(language="fr-CA").event())
                    await c.write_event(AudioStart(**sound).event())
                    for i in range(0, len(said), 2048):
                        await c.write_event(AudioChunk(audio=said[i:i + 2048], **sound).event())
                    await c.write_event(AudioStop().event())
                    e = await asyncio.wait_for(c.read_event(), 5)
                    got.append(Transcript.from_event(e).text if Transcript.is_type(e.type) else None)
        finally:
            front.close()
            house.close()
        return got

    async def test_the_house_hears_when_it_can(self):
        self.assertEqual(await self.hear(), ["maison"])
        self.assertEqual(FakeEars.heard, [(SAID, "fr")])
        self.assertEqual(self.google.heard, [])

    async def test_every_failure_goes_to_google_with_the_same_sound(self):
        for mode in ("off", "error", "silent", "hangup"):
            with self.subTest(mode):
                self.assertEqual(await self.hear(mode), ["google"])
                self.assertEqual(self.google.heard, [(SAID, "fr")])

    async def test_a_failed_house_is_left_alone(self):
        self.assertEqual(await self.hear("silent", times=2), ["google", "google"])
        self.assertEqual(len(FakeEars.heard), 1)

    async def test_nothing_heard_is_an_answer(self):
        self.assertEqual(await self.hear("noise"), [""])
        self.assertEqual(self.google.heard, [])
        self.assertTrue(self.relay.house.ready)

    async def test_no_sound_asks_nobody(self):
        self.assertEqual(await self.hear(said=b""), [""])
        self.assertEqual((FakeEars.heard, self.google.heard), ([], []))

    async def test_nobody_left_is_told(self):
        self.assertEqual(await self.hear("error", broken=True), [None])
        self.assertEqual(await self.hear("error", google=False), [None])

    async def test_without_a_key(self):
        self.assertEqual(await self.hear(google=False), ["maison"])

    async def test_describe_is_the_house_s(self):
        self.assertEqual(relais.Listener.run, stt_serveur.Caller.run)


@unittest.skipUnless(grpc, "needs Google's libraries")
class GoogleLibrary(unittest.IsolatedAsyncioTestCase):
    """The real client, on the wire, against a server that is not Google."""

    async def speak(self, answer):
        g, asked = texttospeech, []

        async def handler(requests, context):
            async for r in requests:
                asked.append(r)
            async for a in answer(context):
                yield a
        server = grpc.aio.server()
        server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
            "google.cloud.texttospeech.v1.TextToSpeech",
            {"StreamingSynthesize": grpc.stream_stream_rpc_method_handler(
                handler, g.StreamingSynthesizeRequest.deserialize, g.StreamingSynthesizeResponse.serialize)}),))
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        transport = g.TextToSpeechAsyncClient.get_transport_class("grpc_asyncio")(
            channel=grpc.aio.insecure_channel(f"127.0.0.1:{port}"))
        google = relais.GoogleVoice(g.TextToSpeechAsyncClient(transport=transport))
        try:
            return [s async for s in google.speak(A, None)], asked
        finally:
            await transport.close()
            await server.stop(None)

    async def test_what_is_asked_and_heard(self):
        async def answer(context):
            yield texttospeech.StreamingSynthesizeResponse(audio_content=CLOUD)
            yield texttospeech.StreamingSynthesizeResponse(audio_content=CLOUD)
        sounds, asked = await self.speak(answer)
        self.assertEqual(sounds, [CLOUD, CLOUD])
        config = asked[0].streaming_config
        self.assertEqual((config.voice.language_code, config.voice.name), ("fr-CA", relais.GOOGLE_VOICE))
        self.assertEqual(config.streaming_audio_config.sample_rate_hertz, serveur.RATE)
        self.assertEqual([r.input.text for r in asked[1:]], [A])

    async def test_failures(self):
        async def refused(context):
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, "no")
            yield

        async def nothing(context):
            return
            yield

        async def stalled(context):
            await asyncio.sleep(60)
            yield
        with mock.patch.object(relais, "GOOGLE_SILENCE", 0.5):
            for answer in (refused, nothing, stalled):
                with self.subTest(answer.__name__), self.assertRaises(relais.Failed):
                    await self.speak(answer)


@unittest.skipUnless(grpc, "needs Google's libraries")
class GoogleEarsLibrary(unittest.IsolatedAsyncioTestCase):
    async def hear(self, answer, pcm=SAID, lang="fr"):
        g, asked = speech_v1, []

        async def handler(request, context):
            asked.append(request)
            return await answer(context)
        server = grpc.aio.server()
        server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
            "google.cloud.speech.v1.Speech",
            {"Recognize": grpc.unary_unary_rpc_method_handler(
                handler, g.RecognizeRequest.deserialize, g.RecognizeResponse.serialize)}),))
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        transport = g.SpeechAsyncClient.get_transport_class("grpc_asyncio")(
            channel=grpc.aio.insecure_channel(f"127.0.0.1:{port}"))
        google = relais.GoogleEars(g.SpeechAsyncClient(transport=transport))
        try:
            return await google.transcribe(pcm, lang), asked[0]
        finally:
            await transport.close()
            await server.stop(None)

    async def test_what_is_asked_and_understood(self):
        def result(text):
            return speech_v1.SpeechRecognitionResult(
                alternatives=[speech_v1.SpeechRecognitionAlternative(transcript=text)])

        async def answer(context):
            return speech_v1.RecognizeResponse(results=[result("ouvre la porte"), result(" s'il te plaît")])

        async def nothing(context):
            return speech_v1.RecognizeResponse()
        text, asked = await self.hear(answer)
        self.assertEqual(text, "ouvre la porte s'il te plaît")
        self.assertEqual((asked.config.language_code, asked.config.model, asked.config.sample_rate_hertz),
                         ("fr-CA", "latest_short", 16000))
        self.assertEqual(asked.audio.content, SAID)
        self.assertEqual((await self.hear(nothing))[0], "")

    async def test_no_more_than_google_takes(self):
        async def nothing(context):
            return speech_v1.RecognizeResponse()
        _, asked = await self.hear(nothing, bytes(61 * 32000), "en")
        self.assertEqual(len(asked.audio.content), relais.GOOGLE_LONGEST * 32000)
        self.assertEqual(asked.config.language_code, "en-CA")

    async def test_failures(self):
        async def refused(context):
            await context.abort(grpc.StatusCode.UNAVAILABLE, "no")

        async def stalled(context):
            await asyncio.sleep(60)
        with mock.patch.object(relais, "GOOGLE_SILENCE", 0.5):
            for answer in (refused, stalled):
                with self.subTest(answer.__name__), self.assertRaises(relais.Failed):
                    await self.hear(answer)


if __name__ == "__main__":
    unittest.main()
