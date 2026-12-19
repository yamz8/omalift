# omalift

Lifts the subject out of a picture onto transparency, as a PNG cropped to it: the person, the animal or the thing the picture was taken of, without its background. It is a command, not an app, made for scripts such as Omarchy's Capture > Subject, which runs it on a screenshot of a region it has saved and puts the result on the clipboard.

```bash
omalift photo.jpg                                  # photo-cutout.png here
grim -g "$(slurp)" - | omalift - -o - | wl-copy --type image/png
omalift photo.jpg --box 1200,300,1400,2200 -o person.png
omalift photo.jpg --at 1820,2420 --exclude 2890,1030 -o cat.png --json
```

With no box and no point, the picture itself is taken as drawn round the subject, as a region dragged round something on screen is. A picture of background alone (grass, sky, a wall) lifts nothing.

## Usage

```text
omalift <file|-> [-o <file|->] [--box x,y,w,h] [--at x,y]... [--exclude x,y]...
        [--candidate n] [--no-crop] [--mask [--all-candidates]] [--screen] [--force] [--json [--outline]]
        [--reading <file>]
omalift <file|-> --save-reading <file>
omalift --check
```

- `<file>` is the picture; `-` reads it from standard input. It is read upright, by its EXIF orientation.
- `-o` is the PNG to write: `<name>-cutout.png` in the working directory by default (`cutout.png` for standard input), or `-` for standard output. A file is written whole or not at all (a new file beside it, renamed over it), and never over the picture, by any name: a link to it or a path through a linked folder is refused. That it can be written is checked before the model runs. Something that exists and isn't a file, such as `/dev/null` or a FIFO, is written to directly. The PNG is 8 bits a channel: a 16-bit picture's cutout is brought down to 8.
- `--box x,y,w,h` is a box round the subject, in the picture's pixels from the top left; drawn with some room round the subject is best. What's lifted must lie mostly inside it.
- `--at x,y` is a point on the subject, `--exclude x,y` one on what isn't part of it; repeat either. They can go with a box.
- `--candidate n` takes another of the model's three readings (0 a part, 1 the thing, 2 the thing and more) instead of the one picked. Without `--at` it is still held to the gate below.
- `--no-crop` keeps the picture's whole size, transparent round the subject.
- `--mask` writes the subject's mask instead of the cutout: an 8-bit grey PNG, white where the subject is, cropped the same way. It is much quicker to make and write than a large picture's cutout, for a program that has the picture already.
- `--screen` says the picture is a screenshot, so a picture on a page is no subject itself: a reading that is only a filled rectangle (a picture, a card, a window) is passed over for a smaller subject inside it. See How it decides.
- `--force` lifts what the model found even when it isn't sure it's a subject.
- `--json` says what was lifted: `lifted` (true), `output`, the PNG's `width` and `height`, `subject` (its box in the picture), `box` (the box used, if any), the `candidate`, its `score`, all three `scores`, and each candidate's measures (`score`, `area`, `border`, `sides`, `stability`, `whole`, `filled`, `rim`, `held`, `inside`, `confident`; `filled` is how much of its bounding box it fills, 1 for a rectangle, and `rim` how much of that box's edge it lies along). When nothing is found it says so the same way: `lifted` false, the `reason`, the `box`, the `scores` and the `candidates`. With `-o -` it goes to standard error, so standard output carries the PNG alone.
- `--all-candidates`, with `--mask`, writes all three of the model's readings in one PNG, 8-bit RGB: candidate 0's mask is the red, 1's the green, 2's the blue, cropped to what they cover together (or the whole picture with `--no-crop`). The pick, the gate and the exit status are the chosen one's, as without it. With `--json` it adds `crop` (the PNG's box in the picture) and `cuts`, one per candidate in that order, each with its `subject` box (null when it holds nothing) and, with `--outline`, its own `outline`: a program can show another reading without running again. It costs more than one mask, as every reading is cut at the picture's size and the PNG is larger: on the laptop in Speed, from a reading, 542 ms instead of 425 for a 1500×1500 picture, and 1.33 s instead of 452 ms for a 3223×4000 one whose third reading is the whole picture. So a program lifting on a press is quicker asking for the one, and for all three when another is wanted.
- `--outline`, with `--json`, adds the subject's edge as `outline`: closed loops, each a flat list of x, y in the picture's pixels, outer edges clockwise and holes the other way, for a program that draws round what was lifted.
- `--check` only says whether lifting can work here, for a program deciding whether to offer it: exit 0 when this omalift was built with onnxruntime, onnxruntime loads, and the model's two files are installed and look like it (their size and first byte; the model isn't loaded, so it takes under 20 ms), otherwise 3 with the same line a lift would give. It takes no picture.
- `--save-reading <file>` only reads the picture, the slow part (about a second and a half on a laptop), and saves that reading to the file; `--reading <file>` then lifts from it without reading the picture again, so a program that reads a picture ahead of a press lifts in under half a second (see Speed). Everything else is the same with a reading as without, byte for byte, a run with no box and no point included: `omalift photo.jpg --reading photo.reading --mask --json -o -` lifts whatever the picture is framed round, held to the same rules, as a program offering "lift the subject" without a press does (checked: the same mask and outline as without the reading). `--save-reading` writes the file whole or not at all: stopped partway, it leaves nothing. To read at low priority, run it so: `chrt --idle 0 omalift photo.jpg --save-reading photo.reading`.

A reading is 8 MB: an 8-byte `OMALIFTR`, a version, the picture's upright width and height, a BLAKE2b-256 hash of the picture's bytes, the installed encoder file's size and modification time, then the encoder's two 256×64×64 arrays of floats, little-endian. One that is of another picture, from another model or version, or cut short is refused (exit 3, saying which), never used.

Exit status:

| Code | Meaning |
|---|---|
| 0 | It lifted something; with `--save-reading`, read the picture; with `--check`, it can lift. |
| 1 | Nothing found: the picture, or the box, holds only background (or what the model reads there isn't a subject it's sure of). One line on standard error says which rule refused it. |
| 2 | The command line can't be used: an unknown option, a malformed point or box, `-o ""`, a point or box outside the picture (checked from the file's header before anything else, so a missing model doesn't hide it), an output that is the picture itself, or `--save-reading` with a prompt or an output. The usage follows. |
| 3 | It couldn't run: the model isn't installed, the build has no onnxruntime or onnxruntime can't be loaded, the picture can't be read, the output can't be written, a reading isn't of this picture or model, or the model failed. One line on standard error says which. |

A script shows "no subject" only on 1; on 3 the problem is omalift's or the system's, not the picture's.

## How it decides

MobileSAM reads the picture once (its encoder) and turns a box or points into three readings of what's there (its decoder). Which reading is the subject, and whether there is a subject at all, follow these rules (`src/segment.{h,cpp}`):

- A reading can be the subject only if the model is near sure of it (a score of 0.75 or more), it is in one piece, it holds every point, and with a box it lies at least nine tenths inside the box. Of those, the one the model scores highest wins, and a larger one holding it and scoring nearly as well wins over it: the person over their jacket.
- It lifts only if a rim just inside the box (a twentieth of its width and height deep) is less than 35% filled by the subject: background runs into the rim all round, a subject with room round it hardly touches it. The reading the model itself scores highest must pass too, so background it reads first beside a clean scrap is still background.
- Points on the subject (`--at`) are the caller's own say. One point alone, with no box, is held to the rules above as a press is; several, or one with `--candidate`, are taken as given. Without `--at` (the whole picture, or a box, even with `--candidate` or `--exclude`), the rules always apply; only `--force` lifts what they refuse.
- With `--screen`, a reading that fills 0.9 or more of its bounding box is taken for a rectangle, and passed over when a smaller one inside it is a subject and no rectangle (below). When every reading that could be the subject is a rectangle, the pick is as without it. And a reading over a twentieth of the screen that lies along half or more of its own bounding box's edge is what lies round a thing in a picture, the snow round a cat, and is refused as background is in the photo itself.
- With no box and no point, the box is the picture inset by a twentieth on every side, and if that finds no subject, by a tenth. A box on the picture's own edge would put the rim on the frame, where a region dragged with room round its subject has background all round, and SAM reads the whole region as the thing; inset, the rim falls on that room instead. And since a region dragged tight may cut the subject off along one side (feet, a tail), the fullest side of the rim doesn't count, only the other three.

Regions cut as a screen shows them (each picture fitted to 1920×1080), round 13 subjects with 2%, 10% and 25% of their size to spare, and of background alone:

| Inset | Subjects lifted (of 39) | Background refused (of 5) |
|---|---|---|
| none | 8 passed the gate | 5 |
| a twentieth, fullest side left out | 38 (a salmon in spray, loosely framed, refused) | 5 (road, sky, grass, snow, water) |
| a twelfth, fullest side left out | 38 (a tabby cat framed tight refused) | 5, but grass and road with their own readings passing the rim |
| a twentieth, then a tenth when that finds nothing (now) | 39 | 5 |

The second try is for a region whose frame, a twentieth in, the model reads as the thing itself. A box that close to a picture's edge is ambiguous to SAM: on a red square on grey turned a quarter (500×600), all three readings at a twentieth in were the grey round the square or everything, while a tenth in found the square; the salmon framed loosely and the Girl with a Pearl Earring, whose highest-scored reading a twentieth in is the dark backdrop, lift the same way. Only the decoder runs again, a tenth of a second.

Some pictures are refused with no prompt, rightly by these rules: in Earthrise the Earth is about 3% of the picture, and boxed round the whole frame the model reads the Moon's surface (which runs off the bottom and out of the box) or the black sky (score 0.74), never the Earth. A box or a point round the thing meant is what that picture needs.
Loosely framed, SAM can take in what stands beside the subject: a Beatle with the car behind him, or with a stretch of the crossing; a teddy with scraps of the kitten beside it. That is the model's reading; the pick doesn't second-guess it.

### Screenshots

On a screen a subject often sits in a picture that sits in a window, and a press on it reads as the three: the thing, the picture's rectangle, and the window. The picture holds the thing and scores about as well, so the whole-over-part rule takes the picture: on a screenshot of three windows (a page of image search results, a terminal showing a picture, a picture viewer), a press on a sneaker lifted its whole thumbnail card and a press on a cat its whole picture. `--screen` tells omalift the picture is a screen's. On that screenshot, measured on the decoder's grid, the pictures fill 0.97 to 0.99 of their bounding boxes (the thumbnail cards' rounded corners take little off), the windows 0.93 to 0.95, and the things in the pictures 0.57 to 0.89. Of every reading of the 39 subjects in photos in the table above, none fills more than 0.75 of its box, and of the 5 of background none more than 0.91; hence 0.9. With it, the sneaker and the cat come out alone, and a press on an astronaut in a picture viewer, whose reading isn't a rectangle, lifts the same as without it.

What it costs: a thing that is itself a rectangle face on, a phone, a book or a painting, fills its box as a picture does, and with `--screen` a smaller subject inside it wins over it. On a made-up photo of a book face on (a blue cover with a red emblem, on a table), a press on the emblem lifts the book without `--screen` and the emblem with it; a press on the plain cover lifts the book either way, as nothing smaller there is a subject. A laptop seen at an angle, as in most photos of one, is no rectangle to it (0.37 to 0.45). Pictures are what a screen shows most, so a caller lifting from screenshots asks for it; without it nothing changes.

A press on the ground of a picture on a screen, the snow round a cat, reads as the picture with the cat cut out of it: no rectangle, for the hole, and nowhere near the screen's own edge, so it lifted as a subject. What sets it apart is that it lies along its bounding box's edge as a rectangle does: on a screenshot of a photo of a cat on snow in a browser beside a video editor and a slide, the snow lay along 0.58 to 0.99 of its box's edge, by where it was pressed, and the cat, a car and a statue 0.06 to 0.28. Fourteen photos shown in that window, pressed at the middle, all lifted, their readings along 0.30 at most; pressed near the two top corners, 14 of 28 were refused. The rest still lift a piece of the ground: a patch of it that stops short of the picture's sides is a shape of its own to the model. Readings under a twentieth of the screen are left alone, since a few cells of the grid are mostly edge.

## The model

omalift needs onnxruntime (1.32 or later when built with 1.32's headers), and MobileSAM's two ONNX files, `vision_encoder.onnx` (fp32) and `prompt_encoder_mask_decoder.onnx`, made from MobileSAM's official checkpoint as described below. It looks for them in `omalift/models/mobilesam/` under `$XDG_DATA_HOME` (`~/.local/share`), then under each of `$XDG_DATA_DIRS` (`/usr/local/share`, `/usr/share`); failing those, in Omaview's `omaview/models/mobilesam/` in the same order, so one copy serves both. It never downloads them. Without them it exits 3 and says where they belong.

Both files, made this way, are attached to the [releases](https://github.com/yamz8/omalift/releases) with their SHA-256 sums; put them in `~/.local/share/omalift/models/mobilesam/`. The recipes in `packaging/`, for Omarchy's package repository, make two packages: `omalift`, and `omalift-mobilesam`, which installs both files in `/usr/share/omalift/models/mobilesam/` with MobileSAM's licence and a notice of the conversion.

### Making the model files

`tools/export-mobilesam.py` makes both files from MobileSAM's official checkpoint, `weights/mobile_sam.pt` in [ChaoningZhang/MobileSAM](https://github.com/ChaoningZhang/MobileSAM) (Apache-2.0), with that repository's own model code. In a virtual environment with PyTorch (the CPU build is enough), torchvision, timm, onnx and onnxruntime:

```bash
git clone https://github.com/ChaoningZhang/MobileSAM
python -I tools/export-mobilesam.py --mobilesam MobileSAM --output ~/.local/share/omalift/models/mobilesam
```

The checkpoint is read as weights only (`torch.load(weights_only=True)`), so nothing in it can run code; if that fails, the export stops. The files have the interface `src/segment.cpp` uses: the encoder takes the picture already scaled to 1024 on its longer side, normalised with ImageNet's mean and spread and zero-padded at the right and bottom, and gives the embedding and its positional encoding; the decoder takes points as `[1,1,N,2]` with labels 1 include, 0 exclude, 2 and 3 a box's corners, appends SAM's padding point itself, and gives the three multimask readings as 256×256 logits with their scores. The script checks both files against PyTorch in onnxruntime and prints their sha256.

Made from commit `f706ad9` of MobileSAM (checkpoint sha256 `6dbb9052…37d6c2f`) with PyTorch 2.15 at opset 17, the files give the same scores and masks as an earlier third-party conversion, [`HRusby/mobilesam-onnx`](https://huggingface.co/HRusby/mobilesam-onnx), that omalift was first developed against: the decoder's outputs are identical, the encoder's within 1e-6, and on 44 screen-sized regions (39 round subjects, 5 of background) they lifted and refused the same ones, every cutout pixel for pixel the same.

## Speed

On a 2015 laptop (Intel i5-6200U, two cores), from the command starting to the PNG written, five runs each:

| Region | Wall time | Picture read | Encoder opened | Encoder run | Decoder opened (alongside) | Decode, cut, write |
|---|---|---|---|---|---|---|
| 600×500 | 1.92–1.95 s | 11 ms | 280 ms | 1.44 s | 205 ms | 170 ms |
| 1600×1200 | 2.12–2.16 s | 60 ms | 280 ms | 1.44 s | 210 ms | 320 ms |

The encoder's run is most of it, and doesn't depend on the region's size: the model always sees a 1024 pixel square. The decoder opens on a second thread while the encoder runs, which took about 90 ms off. Everything is read and opened afresh each run: there's no daemon.

From a reading saved beforehand (`--save-reading`, about 1.7 s for these pictures), a lift skips the encoder. On the same laptop, a point on the subject, the PNG to a pipe, the median of five runs:

| Picture | Cutout, cropped | Cutout, `--no-crop` | Mask, cropped | Mask, `--no-crop` |
|---|---|---|---|---|
| 1500×1500 (2.3 MP) | 458 ms | 717 ms | 422 ms | 446 ms |
| 3223×4000 (12.9 MP) | 720 ms | 2.35 s | 449 ms | 579 ms |

Of a cropped mask's 422–449 ms, opening the decoder takes about 200 ms, its run 105 ms, the cut 70–80 ms, and loading and checking the reading 15–35 ms (it opens alongside); starting and ending the process are about 35 ms. A cutout needs the picture's own pixels as well (200 ms to decode the larger JPEG) and a PNG of them, which is what makes a large `--no-crop` cutout slow; the mask needs neither, unless a press is to be checked for a scrap of text.

Run from a script that freezes the screen while a region is chosen (`hyprpicker -z`), unfreeze it before omalift starts: the frozen overlay redraws continuously and takes enough of a two-core machine to double omalift's time.

## Building

Qt 6 Core and Gui (`qt6-base`), onnxruntime's headers (`onnxruntime-cpu`, or any of Arch's onnxruntime builds), `cmake`, and `python` for the tests, which make their own pictures. `bin/build` builds into `build/`; `bin/test` builds and runs the tests: the pick and gate rules, the core count, and the command as a script uses it. The tests that run the model itself run only where it and onnxruntime are installed, and show as skipped elsewhere: without the model, 8 of the 14 command tests are skipped. CI installs the release's two model files (checked by their SHA-256 sums, and cached) under `/usr/local/share`, runs `omalift --check` so a missing model fails the run rather than skipping those tests, and so runs all of them, lifting included.

onnxruntime isn't linked: omalift loads `libonnxruntime.so.1` the first time it's needed and looks up `OrtGetApiBase` alone. Arch names onnxruntime's symbols after its release (`VERS_1.32.0`), so a binary linked to one release won't start with the next; loaded this way, omalift keeps working across onnxruntime's upgrades without a rebuild, and any release from the headers' on serves. A library that's missing, isn't onnxruntime or is older than the headers is said in one line, exit 3, as a missing model is.

The CMake option `OMALIFT_ONNX` is `AUTO` (use onnxruntime when its headers are found), `ON` (fail without them; `ONNXRUNTIME_INCLUDE_DIR` points at them elsewhere) or `OFF`; built without it, omalift says it can't lift and why. Only the headers are needed to build, so it can be built with onnxruntime where onnxruntime isn't packaged (ARM, for now), from the headers in Microsoft's release archive, and it lifts once a `libonnxruntime.so.1` is installed. `cmake --install build --prefix ~/.local` installs it for one user.

omalift has no window and needs no display: it runs as a `QCoreApplication`.
