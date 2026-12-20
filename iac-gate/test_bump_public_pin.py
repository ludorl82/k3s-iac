"""Offline tests for bump_public_pin.py (stdlib only)."""
import importlib.util, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "bump_public_pin.py")
spec = importlib.util.spec_from_file_location("bump", SCRIPT)
bump = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bump)

A, B = "a" * 40, "b" * 40
KUST = "resources:\n- https://github.com/o/pub//app?ref=%s\n- https://github.com/o/other//x?ref=%s\n"
APP = ("kind: Application\nspec:\n  source:\n    repoURL: git@github.com:o/pub.git\n    targetRevision: %s\n"
       "---\nkind: Application\nspec:\n  source:\n    repoURL: git@github.com:o/priv.git\n    targetRevision: %s\n")


class Rewrite(unittest.TestCase):
    def test_base_moves_and_other_repo_does_not(self):
        out, n = bump.rewrite(KUST % (A, A), "o/pub", B)
        self.assertEqual(n, 1)
        self.assertIn("pub//app?ref=" + B, out)
        self.assertIn("other//x?ref=" + A, out)

    def test_application_of_the_public_repo_only(self):
        out, n = bump.rewrite(APP % (A, A), "o/pub", B)
        self.assertEqual(n, 1)
        first, second = out.split("---")
        self.assertIn(B, first)
        self.assertIn(A, second)

    def test_already_there(self):
        self.assertEqual(bump.rewrite(KUST % (B, A), "o/pub", B)[1], 0)

    def test_a_longer_repo_name_is_another_repo(self):
        text = "- https://github.com/o/pub-private//app?ref=%s\n" % A
        self.assertEqual(bump.rewrite(text, "o/pub", B), (text, 0))


class Run(unittest.TestCase):
    def run_it(self, render):
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "app"))
        k = os.path.join(d, "app", "kustomization.yaml")
        open(k, "w").write(KUST % (A, A))
        r = subprocess.run([sys.executable, SCRIPT, "--repo", d, "--public", "o/pub", "--to", B,
                            "--render", render], capture_output=True, text=True)
        return r, open(k).read()

    def test_moves_when_it_renders(self):
        r, text = self.run_it("true")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(B, text)

    def test_put_back_when_it_does_not_render(self):
        r, text = self.run_it("false")
        self.assertEqual(r.returncode, 1)
        self.assertIn("REFUSED", r.stderr)
        self.assertEqual(text, KUST % (A, A))

    def test_bad_sha_cannot_tell(self):
        r = subprocess.run([sys.executable, SCRIPT, "--public", "o/pub", "--to", "main"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)



class Pin(unittest.TestCase):
    """pin.py against two real local repos: a private one and a fake head."""

    def setUp(self):
        import pin
        self.pin = pin
        self.d = tempfile.mkdtemp()
        self.origin = os.path.join(self.d, "private.git")
        seed = os.path.join(self.d, "seed")
        os.makedirs(os.path.join(seed, "app"))
        open(os.path.join(seed, "app", "kustomization.yaml"), "w").write(KUST % (A, A))
        run = lambda *c, cwd=seed: subprocess.run(c, cwd=cwd, check=True, capture_output=True)
        run("git", "init", "-q", "-b", "main")
        run("git", "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
        run("git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "seed")
        run("git", "clone", "-q", "--bare", seed, self.origin, cwd=self.d)
        self.pages = []

    def go(self, head, render="true"):
        from unittest import mock
        gate = self.pin.gate
        with mock.patch.multiple(gate, REMOTE=self.origin, BRANCH="main", DRY_RUN=False,
                                 ntfy=lambda *a, **k: self.pages.append(a[0]), log=lambda *a, **k: None), \
             mock.patch.multiple(self.pin, WORK=os.path.join(self.d, "w"), RENDER=render,
                                 PUBLIC="https://github.com/o/pub.git"), \
             mock.patch.object(self.pin.bump, "head_of", lambda slug: head):
            return self.pin.main()

    def log(self, fmt="%s"):
        return subprocess.run(["git", "-C", self.origin, "log", "--format=" + fmt], capture_output=True, text=True).stdout

    def test_moves_commits_and_pushes(self):
        self.assertEqual(self.go(B), 0)
        self.assertIn("pin: o/pub at " + B[:8], self.log())
        show = subprocess.run(["git", "-C", self.origin, "show", "main:app/kustomization.yaml"], capture_output=True, text=True).stdout
        self.assertIn("pub//app?ref=" + B, show)
        n = len(self.log().splitlines())
        self.assertEqual(self.go(B), 0)                       # already there: no new commit
        self.assertEqual(len(self.log().splitlines()), n)

    def test_refused_once_then_quiet(self):
        self.assertEqual(self.go(B, render="false"), 1)
        self.assertEqual(self.pages, ["iac-gate: pin refused"])
        self.assertIn(B, self.log("%(trailers:key=Pin-Refused,valueonly)"))
        show = subprocess.run(["git", "-C", self.origin, "show", "main:app/kustomization.yaml"], capture_output=True, text=True).stdout
        self.assertIn("pub//app?ref=" + A, show)             # the pin did not move
        self.assertEqual(self.go(B, render="false"), 0)       # same head: quiet
        self.assertEqual(len(self.pages), 1)

    def test_no_head_no_change(self):
        n = len(self.log().splitlines())
        self.assertEqual(self.go(None), 0)
        self.assertEqual(len(self.log().splitlines()), n)


if __name__ == "__main__":
    unittest.main()
