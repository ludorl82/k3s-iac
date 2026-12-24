import asyncio
import os
import tempfile
import unittest

import serveur


class Cutting(unittest.TestCase):
    def cut(self, *parts):
        c = serveur.Sentences()
        out = [s for p in parts for s in c.add(p)]
        return out, c.end()

    def test_a_sentence_leaves_as_soon_as_it_is_done(self):
        self.assertEqual(self.cut("Il fait douze degr", "és dehors. Prends", " un manteau"),
                         (["Il fait douze degrés dehors."], ["Prends un manteau"]))

    def test_nothing_is_lost_or_said_twice(self):
        text = "Bonjour tout le monde! Il est 7 h 30. M. Roy arrive à 3.5 km d'ici. Oui. C'est fait? Parfait, merci."
        whole = self.cut(text)
        by_letter = self.cut(*text)
        self.assertEqual(whole, by_letter)
        self.assertEqual(" ".join(whole[0] + whole[1]), text)

    def test_a_title_or_a_short_word_does_not_end_a_sentence(self):
        self.assertEqual(self.cut("Le rendez-vous de M. Tremblay est annulé. Voilà.")[0],
                         ["Le rendez-vous de M. Tremblay est annulé."])
        self.assertEqual(self.cut("Oui. La porte est fermée. ")[0], ["Oui. La porte est fermée."])

    def test_only_what_is_said(self):
        self.assertEqual(serveur.clean("- **La porte** est [fermée](http://x) 🙂"), "La porte est fermée")
        self.assertEqual(serveur.clean(" ... 🙂 "), "")


class Voices(unittest.TestCase):
    def test_a_folder_without_its_text_is_not_a_voice(self):
        with tempfile.TemporaryDirectory() as d:
            for name, files in {"a": ["reference.wav"], "b": ["reference.wav", "reference.txt"]}.items():
                os.mkdir(f"{d}/{name}")
                for f in files:
                    with open(f"{d}/{name}/{f}", "w") as h:
                        h.write("texte\n")
            self.assertEqual(serveur.voices(d), {"b": (f"{d}/b/reference.wav", "texte")})

    def test_an_unknown_voice_falls_back(self):
        self.assertEqual(serveur.choose("absente", {"z": 1}), "z")
        self.assertEqual(serveur.choose(None, {"a": 1, serveur.DEFAULT: 1}), serveur.DEFAULT)


class Fake:
    def __init__(self):
        self.made = 0

    def speak(self, text, voice):
        if text.startswith("Panne"):
            raise RuntimeError("broken")
        for _ in range(50):
            self.made += 1
            yield b"\0\0" * 10


class Pieces(unittest.TestCase):
    def test_all_of_them_and_errors(self):
        async def go():
            self.assertEqual(len([x async for x in serveur.pieces(Fake(), "Bonjour", None)]), 50)
            with self.assertRaises(RuntimeError):
                async for _ in serveur.pieces(Fake(), "Panne", None):
                    pass
        asyncio.run(go())


try:
    import wyoming  # noqa: F401
except ImportError:
    wyoming = None


@unittest.skipUnless(wyoming, "needs the wyoming package")
class Protocol(unittest.TestCase):
    """The exchange Home Assistant has with a server that streams."""

    def talk(self, events, last):
        from wyoming.client import AsyncTcpClient

        async def go():
            card = asyncio.Lock()
            with tempfile.TemporaryDirectory() as d:
                os.mkdir(f"{d}/v")
                for f in ("reference.wav", "reference.txt"):
                    open(f"{d}/v/{f}", "w").close()
                real, serveur.voices = serveur.voices, lambda: real(d)
                try:
                    server = await asyncio.start_server(
                        lambda r, w: serveur.Caller(Fake(), card, r, w).run(), "127.0.0.1", 0)
                    async with server, AsyncTcpClient(*server.sockets[0].getsockname()) as c:
                        for e in events:
                            await c.write_event(e.event())
                        got = []
                        while e := await asyncio.wait_for(c.read_event(), 5):
                            got.append(e.type)
                            if e.type == last:
                                break
                        return got
                finally:
                    serveur.voices = real
        return asyncio.run(go())

    def test_streaming(self):
        from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop
        a, b = "La porte est fermée. ", "La lumière est éteinte."
        got = self.talk([SynthesizeStart(), SynthesizeChunk(text=a), SynthesizeChunk(text=b),
                         Synthesize(text=a + b), SynthesizeStop()], "synthesize-stopped")
        self.assertEqual(got, ["audio-start"] + ["audio-chunk"] * 100 + ["audio-stop", "synthesize-stopped"])

    def test_whole_text(self):
        from wyoming.tts import Synthesize
        got = self.talk([Synthesize(text="La porte est fermée.")], "audio-stop")
        self.assertEqual(got, ["audio-start"] + ["audio-chunk"] * 50 + ["audio-stop"])

    def test_a_failure_is_told(self):
        from wyoming.tts import Synthesize
        self.assertEqual(self.talk([Synthesize(text="Panne de courant.")], "error")[-1], "error")

    def test_describe(self):
        from wyoming.info import Describe
        self.assertEqual(self.talk([Describe()], "info"), ["info"])


if __name__ == "__main__":
    unittest.main()
