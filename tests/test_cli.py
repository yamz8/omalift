"""omalift as a script uses it: the built binary, no display."""

import ctypes
import json
import math
import os
import random
import struct
import subprocess
import tempfile
import time
import unittest
import zlib

OMALIFT = os.environ.get("OMALIFT", "build/omalift")
# Whether the build has onnxruntime (CMake says), and whether it can run the
# model with it: onnxruntime is loaded at run time, and may not be installed.
BUILT = os.environ.get("OMALIFT_ONNX", "1") == "1"


def loads(library):
    try:
        ctypes.CDLL(library)
        return True
    except OSError:
        return False


ONNX = BUILT and loads("libonnxruntime.so.1")
# Libraries by onnxruntime's name that omalift must refuse, built with it.
FAKES = os.environ.get("OMALIFT_FAKES", "")
PNG = b"\x89PNG\r\n\x1a\n"


def run(*arguments, home, data=None, stdin=b"", cwd=None, libraries=None):
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in ("WAYLAND_DISPLAY", "DISPLAY", "QT_QPA_PLATFORM", "XDG_DATA_HOME", "XDG_DATA_DIRS")
    }
    # The model is looked for only where a test says, the temp home's own
    # folder otherwise.
    environment.update(HOME=home, XDG_DATA_HOME=os.path.join(home, "data"),
                       XDG_DATA_DIRS=data or os.path.join(home, "share"))
    if libraries:
        environment["LD_LIBRARY_PATH"] = libraries
    return subprocess.run([os.path.abspath(OMALIFT), *arguments], capture_output=True, input=stdin,
                          env=environment, cwd=cwd or home, timeout=120)


def installed_model():
    """The data directory the MobileSAM model is installed under, as omalift looks, or None."""
    home = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    roots = [home] + (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")
    for folder in ("omalift", "omaview"):
        for root in roots:
            models = os.path.join(root, folder, "models/mobilesam")
            if all(os.path.isfile(os.path.join(models, name))
                   for name in ("vision_encoder.onnx", "prompt_encoder_mask_decoder.onnx")):
                return root
    return None


def pixels(png):
    # An 8-bit PNG's rows, unfiltered, and its channels: enough for the
    # masks omalift writes.
    width, height, depth, kind = struct.unpack(">IIBB", png[16:26])
    assert depth == 8, depth
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[kind]
    data, at = b"", 8
    while at < len(png):
        length, name = struct.unpack(">I4s", png[at:at + 8])
        if name == b"IDAT":
            data += png[at + 8:at + 8 + length]
        at += 12 + length
    raw, stride, rows, previous = zlib.decompress(data), width * channels, [], bytes(width * channels)
    for y in range(height):
        kind, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            left = line[x - channels] if x >= channels else 0
            up, corner = previous[x], previous[x - channels] if x >= channels else 0
            if kind == 1:
                line[x] = (line[x] + left) & 255
            elif kind == 2:
                line[x] = (line[x] + up) & 255
            elif kind == 3:
                line[x] = (line[x] + (left + up) // 2) & 255
            elif kind == 4:
                estimate = left + up - corner
                near = min((abs(estimate - left), 0, left), (abs(estimate - up), 1, up), (abs(estimate - corner), 2, corner))
                line[x] = (line[x] + near[2]) & 255
        rows.append(bytes(line))
        previous = line
    return width, height, channels, rows


def picture(path, width, height, box=None, grain=0):
    """A PNG of grey, with a red box (x, y, w, h) on it if given, and grain as a photo has: written here, so the
    tests need nothing but Python."""
    noise = random.Random(1)
    rows = []
    for y in range(height):
        row = bytearray(b"\0")
        for x in range(width):
            inside = box and box[0] <= x < box[0] + box[2] and box[1] <= y < box[1] + box[3]
            # In brightness, as a sensor's: grain in each colour apart is a
            # speckle the model reads as texture.
            shift = noise.randint(-grain, grain) if grain else 0
            for value in ((255, 0, 0) if inside else (128, 128, 128)):
                row.append(min(255, max(0, value + shift)))
        rows.append(bytes(row))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    with open(path, "wb") as file:
        file.write(PNG + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))
    return path


def screenshot(path, width=960, height=600):
    """A page on a screen: flat, with a picture on it as a card with rounded corners (120,140, 360x260), a pale
    photo with grain, and in it a red thing (an oval round 300,270, 140x90)."""
    noise = random.Random(2)
    left, top, right, bottom, radius = 120, 140, 480, 400, 12
    rows = []
    for y in range(height):
        row = bytearray(b"\0")
        for x in range(width):
            across = max(0, left + radius - x - 0.5, x + 0.5 - (right - radius))
            down = max(0, top + radius - y - 0.5, y + 0.5 - (bottom - radius))
            card = left <= x < right and top <= y < bottom and math.hypot(across, down) <= radius
            if not card:
                value, shift = (32, 32, 36), 0
            else:
                thing = ((x - 300) / 70) ** 2 + ((y - 270) / 45) ** 2 < 1
                value, shift = (200, 30, 40) if thing else (190, 196, 205), noise.randint(-10, 10)
            row.extend(min(255, max(0, v + shift)) for v in value)
        rows.append(bytes(row))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    with open(path, "wb") as file:
        file.write(PNG + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))
    return path


class CommandLineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.home = cls.directory.name
        # A region taken round a red box on grey, as a screenshot of it is:
        # 600x500, the box from 150,100, 300x300. Grain, as a photo has: a
        # flat square on flat grey is a reading the model is unsure of.
        cls.region = picture(os.path.join(cls.home, "region.png"), 600, 500, (150, 100, 300, 300), grain=12)
        # The same turned a quarter, as a region dragged taller than wide.
        cls.upright = picture(os.path.join(cls.home, "upright.png"), 500, 600, (100, 150, 300, 300), grain=12)
        # Grey alone, as a region of a wall or sky.
        cls.plain = picture(os.path.join(cls.home, "plain.png"), 600, 500)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_help(self):
        result = run("--help", home=self.home)
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in (b"--box", b"--at", b"--exclude", b"--output", b"--json", b"--screen", b"Exit status"):
            self.assertIn(option, result.stdout)

    def test_usage_errors_exit_2(self):
        cases = [
            ((), b"Which picture?"),
            ((self.region, self.plain), b"One picture at a time"),
            ((self.region, "--bogus"), b"Unknown option"),
            ((self.region, "--box", "1,2,3"), b"Not a box"),
            ((self.region, "--box", "1,2,0,3"), b"Not a box"),
            ((self.region, "--at", "1;2"), b"Not a point"),
            ((self.region, "--candidate", "3"), b"Not a candidate"),
            ((self.region, "--exclude", "5,5"), b"needs --at or --box"),
            ((self.region, "-o", self.region), b"Won't write over the picture"),
            ((self.region, "-o", ""), b"Write where?"),
            # Off the picture is the command line's fault, model or none.
            ((self.region, "--box", "500,400,200,200"), b"isn't inside the picture, which is 600x500"),
            ((self.region, "--at", "700,10"), b"outside the picture"),
            # Saving a reading only reads: a prompt or an output is for --reading.
            ((self.region, "--save-reading", "r", "--at", "1,1"), b"--save-reading only reads the picture"),
            ((self.region, "--save-reading", "r", "--reading", "r"), b"--save-reading only reads the picture"),
            ((self.region, "--save-reading", "r", "--screen"), b"--save-reading only reads the picture"),
            ((self.region, "--save-reading", "-"), b"Save the reading where?"),
            ((self.region, "--reading", ""), b"Which reading?"),
            ((self.region, "--outline"), b"--outline is part of the JSON"),
            ((self.region, "--check"), b"--check takes nothing else"),
            ((self.region, "--all-candidates"), b"--all-candidates writes masks"),
            (("--check", "--json"), b"--check takes nothing else"),
        ]
        for arguments, message in cases:
            result = run(*arguments, home=self.home)
            self.assertEqual(result.returncode, 2, arguments)
            self.assertEqual(result.stdout, b"", arguments)
            self.assertIn(message, result.stderr, arguments)
            self.assertIn(b"Usage: omalift", result.stderr, arguments)

    def test_never_writes_over_the_picture_by_another_name(self):
        # A link to the picture, or the picture through a linked folder, is
        # the picture: refused before anything is read, model or none.
        link = os.path.join(self.home, "link.png")
        folder = os.path.join(self.home, "linked")
        for made in (link, folder):
            if os.path.lexists(made):
                os.remove(made)
        os.symlink(self.region, link)
        os.symlink(self.home, folder)
        with open(self.region, "rb") as before:
            original = before.read()
        for output in (link, os.path.join(folder, "region.png")):
            result = run(self.region, "-o", output, home=self.home, data=installed_model())
            self.assertEqual(result.returncode, 2, output)
            self.assertIn(b"Won't write over the picture", result.stderr)
        with open(self.region, "rb") as after:
            self.assertEqual(after.read(), original)

    def test_without_the_model_says_why(self):
        # The temp home has no model, and a build without onnxruntime can't
        # run one: one line says which, nothing on standard output, and no
        # picture is waited for. It couldn't run: 3, not "nothing found".
        for arguments in ((self.region,), ("-", "-o", "-")):
            result = run(*arguments, home=self.home, stdin=b"")
            self.assertEqual(result.returncode, 3, arguments)
            self.assertEqual(result.stdout, b"", arguments)
            self.assertIn(b"isn't installed" if ONNX else b"can't be loaded" if BUILT else b"built without onnxruntime",
                          result.stderr)
            self.assertEqual(result.stderr.count(b"\n"), 1, result.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.home, "region-cutout.png")))

    def test_check_says_what_a_run_would(self):
        # No model here: --check fails as a run would, with the same line.
        check = run("--check", home=self.home)
        lift = run(self.region, home=self.home)
        self.assertEqual(check.returncode, 3)
        self.assertEqual(check.stdout, b"")
        self.assertEqual(check.stderr, lift.stderr)
        if not ONNX:
            return
        # Files by the model's names that can't be it: damaged, and a run
        # says so too, before reading any picture.
        stubs = os.path.join(self.home, "stubs")
        models = os.path.join(stubs, "omalift", "models", "mobilesam")
        os.makedirs(models, exist_ok=True)
        for name in ("vision_encoder.onnx", "prompt_encoder_mask_decoder.onnx"):
            with open(os.path.join(models, name), "wb") as file:
                file.write(b"<html>Not found</html>")
        check = run("--check", home=self.home, data=stubs)
        lift = run(self.region, home=self.home, data=stubs)
        self.assertEqual((check.returncode, lift.returncode), (3, 3))
        self.assertIn(b"damaged", check.stderr)
        self.assertEqual(check.stderr, lift.stderr)
        self.assertEqual(check.stderr.count(b"\n"), 1, check.stderr)
        if installed_model():
            check = run("--check", home=self.home, data=installed_model())
            self.assertEqual((check.returncode, check.stdout, check.stderr), (0, b"", b""))

    @unittest.skipUnless(BUILT and os.path.isdir(FAKES), "built without onnxruntime")
    def test_onnxruntime_that_cannot_be_loaded_says_why(self):
        # onnxruntime is loaded when needed, not linked, so a library by its
        # name that can't be loaded, isn't it, or is older than the headers
        # omalift was built with can't stop omalift starting: --check and a
        # lift say why in one line and exit 3, the model or not.
        broken = os.path.join(self.home, "broken")
        os.makedirs(broken, exist_ok=True)
        with open(os.path.join(broken, "libonnxruntime.so.1"), "wb") as file:
            file.write(b"not a library")
        for libraries, why in ((broken, b"libonnxruntime.so.1"),
                               (os.path.join(FAKES, "no-api-base"), b"it has no OrtGetApiBase"),
                               (os.path.join(FAKES, "old"), b"it is 1.20.0, older than")):
            check = run("--check", home=self.home, data=installed_model(), libraries=libraries)
            lift = run(self.region, home=self.home, data=installed_model(), libraries=libraries)
            for result in (check, lift):
                self.assertEqual(result.returncode, 3, (libraries, result.stderr))
                self.assertEqual(result.stdout, b"")
                self.assertIn(b"onnxruntime can't be loaded", result.stderr)
                self.assertIn(why, result.stderr)
                self.assertEqual(result.stderr.count(b"\n"), 1, result.stderr)
            self.assertEqual(check.stderr, lift.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.home, "region-cutout.png")))

    @unittest.skipUnless(ONNX and installed_model(),
                         "built without onnxruntime, or MobileSAM isn't installed under the XDG data directories")
    def test_unreadable_input(self):
        for given, message in ((b"", b"nothing came in"), (b"not a picture", b"Could not read a picture")):
            result = run("-", "-o", "-", home=self.home, data=installed_model(), stdin=given)
            self.assertEqual(result.returncode, 3)
            self.assertEqual(result.stdout, b"")
            self.assertIn(message, result.stderr)
            self.assertEqual(result.stderr.count(b"\n"), 1, result.stderr)
        missing = run(os.path.join(self.home, "missing.png"), home=self.home, data=installed_model())
        self.assertEqual(missing.returncode, 3)
        self.assertIn(b"No such file", missing.stderr)

    @unittest.skipUnless(ONNX and installed_model(),
                         "built without onnxruntime, or MobileSAM isn't installed under the XDG data directories")
    def test_outputs(self):
        # An output it can't write is said before the model's two seconds.
        started = time.monotonic()
        nowhere = run(self.region, "-o", os.path.join(self.home, "no", "such", "cut.png"), home=self.home,
                      data=installed_model())
        self.assertEqual(nowhere.returncode, 3)
        self.assertIn(b"there's no folder", nowhere.stderr)
        self.assertLess(time.monotonic() - started, 1.0)
        # A device is written straight to: /dev/null takes the PNG.
        devnull = run(self.region, "-o", "/dev/null", home=self.home, data=installed_model())
        self.assertEqual(devnull.returncode, 0, devnull.stderr)
        # A reader that goes away before the PNG is written: one line, 3.
        environment = dict(os.environ, HOME=self.home, XDG_DATA_DIRS=installed_model(),
                           XDG_DATA_HOME=os.path.join(self.home, "data"))
        with open(self.region, "rb") as region:
            process = subprocess.Popen([os.path.abspath(OMALIFT), "-", "-o", "-"], stdin=region,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment)
            process.stdout.close()
            error = process.stderr.read()
            self.assertEqual(process.wait(timeout=120), 3)
        self.assertIn(b"Could not write the PNG to standard output", error)
        self.assertEqual(error.count(b"\n"), 1, error)

    # The model isn't packaged anywhere yet, so these run where someone has
    # installed it, CI included, and say they were skipped elsewhere.
    @unittest.skipUnless(ONNX and installed_model(),
                         "built without onnxruntime, or MobileSAM isn't installed under the XDG data directories")
    def test_the_whole_region_is_the_box(self):
        # As omarchy-capture-subject uses it: the region piped in, no box,
        # the PNG piped out, what was lifted on standard error.
        with open(self.region, "rb") as region:
            result = run("-", "-o", "-", "--json", home=self.home, data=installed_model(), stdin=region.read())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout[:8], PNG)
        answer = json.loads(result.stderr)
        self.assertTrue(answer["lifted"])
        # The red box, give or take the feathered edge, and the PNG cropped
        # to it, with alpha.
        for key, expected in (("x", 150), ("y", 100), ("width", 300), ("height", 300)):
            self.assertAlmostEqual(answer["subject"][key], expected, delta=8, msg=key)
        self.assertEqual(int.from_bytes(result.stdout[16:20], "big"), answer["width"])
        self.assertEqual(result.stdout[25], 6)
        # A file in, the default name out, in the working directory.
        os.makedirs(os.path.join(self.home, "work"), exist_ok=True)
        named = run(self.region, home=self.home, data=installed_model(), cwd=os.path.join(self.home, "work"))
        self.assertEqual(named.returncode, 0, named.stderr)
        with open(os.path.join(self.home, "work", "region-cutout.png"), "rb") as written:
            self.assertEqual(written.read(8), PNG)
        # Turned a quarter, as a region dragged taller than wide. Its frame,
        # a twentieth in, reads to the model as the thing; a tenth in, the box
        # (as the region itself here: README.md has the regions).
        turned = run(self.upright, "-o", "-", "--json", home=self.home, data=installed_model())
        self.assertEqual(turned.returncode, 0, turned.stderr)
        answer = json.loads(turned.stderr)
        for key, expected in (("x", 100), ("y", 150), ("width", 300), ("height", 300)):
            self.assertAlmostEqual(answer["subject"][key], expected, delta=8, msg=key)

    @unittest.skipUnless(ONNX and installed_model(),
                         "built without onnxruntime, or MobileSAM isn't installed under the XDG data directories")
    def test_background_alone_lifts_nothing(self):
        with open(self.plain, "rb") as plain:
            given = plain.read()
        result = run("-", "-o", "-", home=self.home, data=installed_model(), stdin=given)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")
        # Named by the rule that refused it: background fills the rim.
        self.assertIn(b"Nothing to lift in the picture: it fills", result.stderr)
        self.assertIn(b"of the rim just inside the box", result.stderr)
        self.assertEqual(result.stderr.count(b"\n"), 1, result.stderr)
        # Said as JSON too, on standard output with a file to write.
        answer = json.loads(run(self.plain, "--json", home=self.home, data=installed_model()).stdout)
        self.assertFalse(answer["lifted"])
        self.assertIn("rim", answer["reason"])
        # Asking for a reading doesn't get past the gate: only points do.
        for arguments in (("--candidate", "1"), ("--candidate", "2", "--box", "50,50,500,400")):
            asked = run(self.plain, *arguments, home=self.home, data=installed_model())
            self.assertEqual(asked.returncode, 1, arguments)
        forced = run("-", "-o", "-", "--force", home=self.home, data=installed_model(), stdin=given)
        self.assertEqual(forced.returncode, 0, forced.stderr)
        self.assertEqual(forced.stdout[:8], PNG)

    @unittest.skipUnless(ONNX and installed_model(),
                         "built without onnxruntime, or MobileSAM isn't installed under the XDG data directories")
    def test_a_screenshot(self):
        # A press on the thing in a picture on a page reads as the thing, the
        # picture and the page round it: as a whole over a part, the picture
        # is lifted, unless omalift is told the picture is a screen's.
        shot = screenshot(os.path.join(self.home, "screen.png"))
        boxes = {}
        for arguments in ((), ("--screen",)):
            result = run(shot, "--at", "300,270", "--mask", "--json", "-o", os.path.join(self.home, "s.png"),
                         *arguments, home=self.home, data=installed_model())
            self.assertEqual(result.returncode, 0, result.stderr)
            answer = json.loads(result.stdout)
            boxes[arguments] = answer["subject"]
            # The picture fills its box, rounded corners and all; the oval doesn't.
            filled = [candidate["filled"] for candidate in answer["candidates"]]
            self.assertGreater(max(filled), 0.9, filled)
            self.assertLess(min(filled), 0.85, filled)
        for key, expected in (("x", 120), ("y", 140), ("width", 360), ("height", 260)):
            self.assertAlmostEqual(boxes[()][key], expected, delta=8, msg=key)
        for key, expected in (("x", 230), ("y", 225), ("width", 140), ("height", 90)):
            self.assertAlmostEqual(boxes[("--screen",)][key], expected, delta=8, msg=key)

    @unittest.skipUnless(ONNX and installed_model(),
                         "built without onnxruntime, or MobileSAM isn't installed under the XDG data directories")
    def test_a_box_and_points(self):
        out = os.path.join(self.home, "boxed.png")
        boxed = run(self.region, "--box", "100,50,400,400", "-o", out, "--json", home=self.home,
                    data=installed_model())
        self.assertEqual(boxed.returncode, 0, boxed.stderr)
        self.assertAlmostEqual(json.loads(boxed.stdout)["subject"]["x"], 150, delta=8)
        pointed = run(self.region, "--at", "300,250", "-o", out, home=self.home, data=installed_model())
        self.assertEqual(pointed.returncode, 0, pointed.stderr)
        self.assertIn(b"Wrote " + out.encode(), pointed.stdout)

    @unittest.skipUnless(ONNX and installed_model(),
                         "built without onnxruntime, or MobileSAM isn't installed under the XDG data directories")
    def test_a_saved_reading(self):
        # Read once, lift from it with the decoder alone: the same answer,
        # byte for byte, as reading the picture again.
        reading = os.path.join(self.home, "region.reading")
        saved = run(self.region, "--save-reading", reading, home=self.home, data=installed_model())
        self.assertEqual(saved.returncode, 0, saved.stderr)
        self.assertTrue(os.path.isfile(reading))
        for arguments in (("--at", "300,250", "--json"), ("--json",), ("--box", "100,50,400,400", "--mask", "--json")):
            fresh = run(self.region, "-o", "-", *arguments, home=self.home, data=installed_model())
            again = run(self.region, "-o", "-", *arguments, "--reading", reading, home=self.home,
                        data=installed_model())
            self.assertEqual(fresh.returncode, 0, fresh.stderr)
            self.assertEqual((fresh.returncode, fresh.stdout, fresh.stderr),
                             (again.returncode, again.stdout, again.stderr), arguments)
        # The outline: the subject's edge, round the red box it found.
        edged = json.loads(run(self.region, "-o", "-", "--at", "300,250", "--json", "--outline", "--reading", reading,
                               home=self.home, data=installed_model()).stderr)
        self.assertGreaterEqual(len(edged["outline"]), 1)
        subject = edged["subject"]
        for loop in edged["outline"]:
            self.assertEqual(len(loop) % 2, 0)
            for x, y in zip(loop[::2], loop[1::2]):
                self.assertTrue(subject["x"] - 2 <= x <= subject["x"] + subject["width"] + 2, x)
                self.assertTrue(subject["y"] - 2 <= y <= subject["y"] + subject["height"] + 2, y)
        # All three readings in one run: the chosen one's mask, edge and box
        # are the single mask's, as the red, green or blue it names.
        single = run(self.region, "-o", "-", "--at", "300,250", "--mask", "--no-crop", "--json", "--outline",
                     "--reading", reading, home=self.home, data=installed_model())
        every = run(self.region, "-o", "-", "--at", "300,250", "--mask", "--all-candidates", "--no-crop", "--json",
                    "--outline", "--reading", reading, home=self.home, data=installed_model())
        self.assertEqual(every.returncode, 0, every.stderr)
        one, three = json.loads(single.stderr), json.loads(every.stderr)
        chosen = three["candidate"]
        self.assertEqual(chosen, one["candidate"])
        self.assertEqual([cut["candidate"] for cut in three["cuts"]], [0, 1, 2])
        self.assertEqual(three["cuts"][chosen]["subject"], one["subject"])
        self.assertEqual(three["cuts"][chosen]["outline"], one["outline"])
        width, height, channels, rows = pixels(every.stdout)
        self.assertEqual((width, height, channels), (600, 500, 3))
        self.assertEqual([row[chosen::3] for row in rows], pixels(single.stdout)[3])
        cropped = json.loads(run(self.region, "-o", "-", "--at", "300,250", "--mask", "--all-candidates", "--json",
                                 "--reading", reading, home=self.home, data=installed_model()).stderr)
        for cut in cropped["cuts"]:
            if cut["subject"]:
                box, crop = cut["subject"], cropped["crop"]
                self.assertTrue(crop["x"] <= box["x"] and box["x"] + box["width"] <= crop["x"] + crop["width"])
                self.assertTrue(crop["y"] <= box["y"] and box["y"] + box["height"] <= crop["y"] + crop["height"])
        # The mask: 8-bit grey, the subject's size.
        mask = run(self.region, "-o", "-", "--at", "300,250", "--mask", "--json", "--reading", reading,
                   home=self.home, data=installed_model())
        self.assertEqual(mask.stdout[24:26], bytes([8, 0]))
        self.assertEqual(int.from_bytes(mask.stdout[16:20], "big"), json.loads(mask.stderr)["subject"]["width"])
        # A reading that isn't this picture's, or is cut short, or isn't one:
        # it couldn't run (3), and says why in a line; never a lift.
        with open(reading, "rb") as file:
            whole = file.read()
        short = os.path.join(self.home, "short.reading")
        with open(short, "wb") as file:
            file.write(whole[:-100])
        for picture, given, message in ((self.upright, reading, b"it is of another picture"),
                                        (self.region, short, b"it is cut short"),
                                        (self.region, self.plain, b"it isn't an omalift reading")):
            result = run(picture, "-o", "-", "--at", "300,250", "--reading", given, home=self.home,
                         data=installed_model())
            self.assertEqual(result.returncode, 3, message)
            self.assertEqual(result.stdout, b"")
            self.assertIn(message, result.stderr)
            self.assertEqual(result.stderr.count(b"\n"), 1, result.stderr)
        # Nor a reading made by another model: the same files, installed again.
        other = os.path.join(self.home, "other")
        models = os.path.join(other, "omalift", "models", "mobilesam")
        os.makedirs(models, exist_ok=True)
        for root in (os.path.join(installed_model(), folder, "models", "mobilesam") for folder in ("omalift", "omaview")):
            if os.path.isdir(root) and not os.listdir(models):
                for name in os.listdir(root):
                    with open(os.path.join(root, name), "rb") as source, open(os.path.join(models, name), "wb") as copy:
                        copy.write(source.read())
        result = run(self.region, "-o", "-", "--at", "300,250", "--reading", reading, home=self.home, data=other)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn(b"another model", result.stderr)

    @unittest.skipUnless(ONNX and installed_model(),
                         "built without onnxruntime, or MobileSAM isn't installed under the XDG data directories")
    def test_a_reading_stopped_leaves_nothing(self):
        # Killed while it reads, as a viewer does when the picture changes:
        # no reading, and nothing half-written beside it.
        folder = os.path.join(self.home, "stopped")
        os.makedirs(folder, exist_ok=True)
        environment = dict(os.environ, HOME=self.home, XDG_DATA_DIRS=installed_model(),
                           XDG_DATA_HOME=os.path.join(self.home, "data"))
        process = subprocess.Popen([os.path.abspath(OMALIFT), self.region, "--save-reading",
                                    os.path.join(folder, "r.reading")], env=environment,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.5)
        process.kill()
        process.wait(timeout=10)
        self.assertEqual(os.listdir(folder), [])


if __name__ == "__main__":
    unittest.main()
