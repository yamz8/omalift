#include "cli.h"

#include <QBuffer>
#include <QCommandLineParser>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLoggingCategory>
#include <QSaveFile>
#include <QScopeGuard>
#include <algorithm>
#include <array>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <optional>
#include <thread>

#include "reading.h"
#include "segment.h"

namespace cli {

namespace {

Q_STATIC_LOGGING_CATEGORY(timing, "omalift", QtInfoMsg)

constexpr const char *usageLine =
    "Usage: omalift <file|-> [-o <file|->] [--box x,y,w,h] [--at x,y]... [--exclude x,y]... "
    "[--candidate n] [--no-crop] [--mask [--all-candidates]] [--screen] [--force] [--json [--outline]] "
    "[--reading <file>]\n"
    "       omalift <file|-> --save-reading <file>\n"
    "       omalift --check";

// A cutout is a picture's worth of pixels at most: zlib's default effort
// takes seconds over a large one for about a tenth smaller a file.
constexpr int pngQuality = 80;

void print(FILE *stream, const QString &text) { fprintf(stream, "%s\n", qPrintable(text)); }
void print(FILE *stream, const QJsonObject &object) {
    fprintf(stream, "%s", QJsonDocument(object).toJson().constData());
}

int fail(const QString &message) {
    print(stderr, message);
    return failed;
}

// Qt's error strings are one line, but a message quoted from elsewhere (a
// codec's, onnxruntime's) may not be: a script reads one.
QString oneLine(QString text) { return text.replace('\n', ' ').trimmed(); }

int wrong(const QString &message) {
    print(stderr, message);
    print(stderr, usageLine);
    return usage;
}

// "120,45" as a point, or nothing when it isn't one.
std::optional<QPointF> parsePoint(const QString &text) {
    const QStringList parts = text.split(',');
    if (parts.size() != 2)
        return std::nullopt;
    bool okX = false, okY = false;
    const double x = parts[0].trimmed().toDouble(&okX);
    const double y = parts[1].trimmed().toDouble(&okY);
    if (!okX || !okY || !std::isfinite(x) || !std::isfinite(y))
        return std::nullopt;
    return QPointF(x, y);
}

// "x,y,w,h" as a box, or nothing when it isn't one or is empty.
std::optional<QRectF> parseBox(const QString &text) {
    const QStringList parts = text.split(',');
    if (parts.size() != 4)
        return std::nullopt;
    double values[4];
    for (int i = 0; i < 4; ++i) {
        bool ok = false;
        values[i] = parts[i].trimmed().toDouble(&ok);
        if (!ok || !std::isfinite(values[i]))
            return std::nullopt;
    }
    const QRectF box(values[0], values[1], values[2], values[3]);
    if (box.width() <= 0 || box.height() <= 0)
        return std::nullopt;
    return box;
}

// The picture upright, as it's shown, whether from a file or a pipe.
QImage read(QIODevice *device, QString *error) {
    QImageReader reader(device);
    reader.setAutoTransform(true);
    // Large photos are fine: the model sees a 1024 pixel copy, and the
    // cutout is the picture's own pixels.
    reader.setAllocationLimit(1024);
    QImage image = reader.read();
    if (image.isNull())
        *error = reader.errorString();
    return image;
}

// The size the picture will be read at, upright, from its header alone; or
// invalid when the header doesn't say.
QSize uprightSize(QImageReader &reader) {
    reader.setAutoTransform(true);
    QSize size = reader.size();
    if (size.isValid() && (reader.transformation() & QImageIOHandler::TransformationRotate90))
        size.transpose();
    return size;
}

QSize uprightSize(const QString &path) {
    QImageReader reader(path);
    return uprightSize(reader);
}

QSize uprightSize(const QByteArray &bytes) {
    QBuffer buffer;
    buffer.setData(bytes);
    buffer.open(QIODevice::ReadOnly);
    QImageReader reader(&buffer);
    return uprightSize(reader);
}

// An output that's there but isn't a file or a folder (/dev/null, a FIFO, a
// terminal) can't be replaced as a file is, so it's written straight to.
bool special(const QString &path) {
    const QFileInfo file(path);
    return file.exists() && !file.isFile() && !file.isDir();
}

// Why the PNG can't be written at `path`, said before the model runs, or
// nothing. As writePng writes it: a new file beside it, renamed over it.
QString unwritable(const QString &path) {
    const QFileInfo file(path);
    if (file.isDir())
        return "it's a folder";
    if (special(path))
        return file.isWritable() ? QString() : QString("permission denied");
    const QFileInfo folder(file.absolutePath());
    if (!folder.isDir())
        return "there's no folder " + folder.filePath();
    if (!folder.isWritable())
        return "can't write in " + folder.filePath();
    return {};
}

// The mask as an 8-bit grey picture, cropped: what --mask writes instead of
// the cutout, so neither the picture's pixels nor its colours go into it.
QImage grey(const QImage &alpha, QRect crop) {
    QImage out(crop.size(), QImage::Format_Grayscale8);
    for (int y = 0; y < crop.height(); ++y)
        std::memcpy(out.scanLine(y), alpha.constScanLine(crop.top() + y) + crop.left(), size_t(crop.width()));
    return out;
}

// The three readings' masks as one picture's red, green and blue, cropped.
QImage channels(const std::array<QImage, 3> &alphas, QRect crop) {
    QImage out(crop.size(), QImage::Format_RGB888);
    for (int y = 0; y < crop.height(); ++y) {
        uchar *line = out.scanLine(y);
        for (int k = 0; k < 3; ++k) {
            const uchar *in = alphas[k].constScanLine(crop.top() + y) + crop.left();
            for (int x = 0; x < crop.width(); ++x)
                line[3 * x + k] = in[x];
        }
    }
    return out;
}

// An edge's loops, each flat, x then y, to two places: a loop is hundreds
// of points, and a hundredth of a pixel is finer than anything drawn.
QJsonArray loopsJson(const QList<QPolygonF> &loops) {
    QJsonArray all;
    for (const QPolygonF &loop : loops) {
        QJsonArray points;
        for (const QPointF &point : loop)
            points << std::round(point.x() * 100) / 100 << std::round(point.y() * 100) / 100;
        all.append(points);
    }
    return all;
}

// The PNG made whole before any of it goes out, so a write that fails is
// omalift's to say in one line, not the PNG library's.
QByteArray png(const QImage &image) {
    QByteArray bytes;
    QBuffer buffer(&bytes);
    buffer.open(QIODevice::WriteOnly);
    image.save(&buffer, "PNG", pngQuality);
    return bytes;
}

bool writeAll(QFileDevice &file, const QByteArray &bytes) { return file.write(bytes) == bytes.size() && file.flush(); }

bool writePng(const QImage &image, const QString &path, QString *error) {
    if (special(path)) {
        QFile file(path);
        if (!file.open(QIODevice::WriteOnly) || !writeAll(file, png(image))) {
            *error = file.errorString();
            return false;
        }
        return true;
    }
    QSaveFile file(path);
    file.setDirectWriteFallback(false);
    if (!file.open(QIODevice::WriteOnly) || !image.save(&file, "PNG", pngQuality) || !file.commit()) {
        *error = file.errorString();
        return false;
    }
    return true;
}

QString describe(const QRectF &box) {
    return QString("%1,%2,%3,%4").arg(box.x()).arg(box.y()).arg(box.width()).arg(box.height());
}

// What's wrong with a box or the points for a picture of `size`, or nothing.
QString outside(QSize size, const QList<segment::Point> &points, const std::optional<QRectF> &boxed) {
    const segment::Geometry geometry = segment::Geometry::of(size);
    for (const segment::Point &point : points)
        if (!geometry.contains(point.at))
            return QString("%1,%2 is outside the picture, which is %3x%4.")
                .arg(point.at.x()).arg(point.at.y()).arg(size.width()).arg(size.height());
    if (boxed && !QRectF(QPointF(0, 0), QSizeF(size)).contains(*boxed))
        return QString("The box %1 isn't inside the picture, which is %2x%3.")
            .arg(describe(*boxed)).arg(size.width()).arg(size.height());
    return {};
}

QJsonArray candidates(const segment::Masks &masks) {
    QJsonArray measures;
    for (int k = 0; k < 3; ++k) {
        const segment::Confidence c = segment::measure(masks, k);
        measures.append(QJsonObject{{"score", double(c.score)}, {"area", c.area}, {"border", c.border},
                                    {"sides", QJsonObject{{"top", c.top}, {"bottom", c.bottom},
                                                          {"left", c.left}, {"right", c.right}}},
                                    {"stability", c.stability}, {"whole", c.whole}, {"filled", c.filled}, {"rim", c.rim},
                                    {"held", c.held},
                                    {"inside", c.boxed}, {"confident", segment::confident(c)}});
    }
    return measures;
}

QJsonArray scores(const segment::Masks &masks) {
    QJsonArray scores;
    for (float score : masks.scores)
        scores.append(double(score));
    return scores;
}

QJsonObject boxJson(const QRectF &box) {
    return QJsonObject{{"x", box.x()}, {"y", box.y()}, {"width", box.width()}, {"height", box.height()}};
}

}  // namespace

int run(const QStringList &arguments) {
    QElapsedTimer clock;
    clock.start();
    QCommandLineParser parser;
    parser.setApplicationDescription(
        "Lift the subject out of a picture onto transparency, as a PNG cropped to it. With no box and no point, "
        "the subject is whatever the picture was taken round, as a screenshot of a region is.");
    parser.addPositionalArgument("file", "The picture, or - to read it from standard input.");
    const QCommandLineOption help({"h", "help"}, "Show this help.");
    const QCommandLineOption output({"o", "output"},
                                    "The PNG to write (default <name>-cutout.png here, cutout.png from standard "
                                    "input), or - for standard output.",
                                    "file");
    const QCommandLineOption box({"b", "box"},
                                 "A box round the subject, in the upright picture's pixels: its left and top, "
                                 "width and height. Drawn with some room round it is best.",
                                 "x,y,w,h");
    const QCommandLineOption at({"a", "at"}, "A point on the subject; repeat for more.", "x,y");
    const QCommandLineOption exclude({"x", "exclude"}, "A point that isn't part of it; repeat for more.", "x,y");
    const QCommandLineOption candidate("candidate",
                                       "Which of the model's three readings: 0 a part, 1 the thing, 2 the thing "
                                       "and more (default: the one it's surest of).",
                                       "n");
    const QCommandLineOption noCrop("no-crop", "Keep the picture's whole size instead of cropping to the subject.");
    const QCommandLineOption mask("mask", "Write the subject's mask, an 8-bit grey PNG, instead of the cutout.");
    const QCommandLineOption screen(
        "screen", "The picture is a screenshot: a reading that is only a filled rectangle (a picture on a page, "
                  "a card, a window) is passed over for a smaller subject inside it.");
    const QCommandLineOption force("force", "Lift it even when the model isn't sure it's a subject.");
    const QCommandLineOption json("json", "Say what was lifted as JSON.");
    const QCommandLineOption outline("outline", "With --json, give the subject's edge as well, as closed loops of "
                                                "points in the picture's pixels.");
    const QCommandLineOption saveReading("save-reading",
                                         "Only read the picture (the slow part) and save that reading to a file, "
                                         "for --reading.",
                                         "file");
    const QCommandLineOption fromReading("reading",
                                         "Lift with a reading --save-reading saved of the same picture, without "
                                         "reading it again.",
                                         "file");
    const QCommandLineOption allCandidates(
        "all-candidates", "With --mask, write all three readings' masks as the red, green and blue of one PNG, "
                          "cropped to what they cover together, so another can be shown without running again.");
    const QCommandLineOption check("check", "Only say whether lifting can work here: built with onnxruntime and the "
                                            "model installed. No picture; exit 0, or 3 with why.");
    for (const QCommandLineOption *option : {&help, &output, &box, &at, &exclude, &candidate, &noCrop, &mask, &screen,
                                             &force, &json, &outline, &saveReading, &fromReading, &check,
                                             &allCandidates})
        parser.addOption(*option);
    if (!parser.parse(QStringList{"omalift"} + arguments))
        return wrong(parser.errorText());
    if (parser.isSet(help)) {
        fprintf(stdout, "%s", qPrintable(parser.helpText()));
        print(stdout, "\nExit status: 0 lifted (or read, with --save-reading); 1 nothing found, only background; 2 a "
                      "command line it can't use; 3 couldn't run (no model, a picture it can't read, an output it "
                      "can't write, a reading that isn't of this picture or model). On 1 and 3, one line on "
                      "standard error says why.");
        return done;
    }
    const QStringList files = parser.positionalArguments();
    // For a program deciding whether to offer lifting at all: what a run
    // would say first, without a picture and without opening the model.
    if (parser.isSet(check)) {
        if (!files.isEmpty() || parser.optionNames().size() != 1)
            return wrong("--check takes nothing else: it only says whether lifting can work here.");
        if (const segment::Error problem = segment::available())
            return fail(problem.detail);
        return done;
    }
    if (files.size() != 1)
        return wrong(files.isEmpty() ? "Which picture?" : "One picture at a time: " + files.join(' '));
    const QString path = files.first();
    const bool fromInput = path == "-";
    const bool saving = parser.isSet(saveReading);
    const bool reused = parser.isSet(fromReading);

    if (saving) {
        for (const QCommandLineOption *option : {&output, &box, &at, &exclude, &candidate, &noCrop, &mask, &screen,
                                                 &force, &json, &outline, &fromReading, &allCandidates})
            if (parser.isSet(*option))
                return wrong("--save-reading only reads the picture: lift from what it saves with --reading.");
        if (parser.value(saveReading).isEmpty() || parser.value(saveReading) == "-")
            return wrong("Save the reading where? --save-reading takes a file.");
    }
    if (parser.isSet(allCandidates) && !parser.isSet(mask))
        return wrong("--all-candidates writes masks: it goes with --mask.");
    if (parser.isSet(outline) && !parser.isSet(json))
        return wrong("--outline is part of the JSON: it goes with --json.");
    if (reused && parser.value(fromReading).isEmpty())
        return wrong("Which reading? --reading takes the file --save-reading wrote.");

    QList<segment::Point> points;
    for (const auto &[option, include] : {std::pair{&at, true}, std::pair{&exclude, false}})
        for (const QString &value : parser.values(*option)) {
            const std::optional<QPointF> point = parsePoint(value);
            if (!point)
                return wrong("Not a point: " + value + " (it takes x,y in pixels).");
            points << segment::Point{*point, include};
        }
    if (!parser.isSet(at) && parser.isSet(exclude) && !parser.isSet(box))
        return wrong("--exclude takes away from a subject, so it needs --at or --box as well.");
    std::optional<QRectF> boxed;
    if (parser.isSet(box)) {
        boxed = parseBox(parser.value(box));
        if (!boxed)
            return wrong("Not a box: " + parser.value(box) + " (it takes x,y,w,h in pixels, w and h above 0).");
    }
    int chosen = -1;
    if (parser.isSet(candidate)) {
        bool ok = false;
        chosen = parser.value(candidate).toInt(&ok);
        if (!ok || chosen < 0 || chosen > 2)
            return wrong("Not a candidate: " + parser.value(candidate) + " (it takes 0, 1 or 2).");
    }
    if (parser.isSet(output) && parser.value(output).isEmpty())
        return wrong("Write where? -o takes a file, or - for standard output.");
    const bool toOutput = !saving && parser.value(output) == "-";
    const QString out = saving   ? QFileInfo(parser.value(saveReading)).absoluteFilePath()
                        : toOutput ? QString("-")
                                   : QFileInfo(parser.isSet(output) ? parser.value(output)
                                               : fromInput          ? QString("cutout.png")
                                                                    : QFileInfo(path).completeBaseName() + "-cutout.png")
                                         .absoluteFilePath();
    // The same file by any name: a link to the picture, or the picture
    // through a linked folder. An output not there yet is its folder's real
    // path and its own name; a picture not there is never matched.
    if (!fromInput && !toOutput && QFileInfo::exists(path)) {
        const QFileInfo target(out);
        const QString real = target.exists() ? target.canonicalFilePath()
                                             : QFileInfo(target.absolutePath()).canonicalFilePath() + '/' + target.fileName();
        if (real == QFileInfo(path).canonicalFilePath())
            return wrong("Won't write over the picture itself: " + out);
    }
    // With the PNG on standard output, what would be said goes to standard
    // error, so a pipe gets the picture alone.
    FILE *const report = toOutput ? stderr : stdout;
    // A box or point off a picture is the command line's fault whatever else
    // is wrong, so it's said first when the file's header gives its size.
    if (!fromInput) {
        if (const QSize size = uprightSize(path); size.isValid())
            if (const QString problem = outside(size, points, boxed); !problem.isEmpty())
                return wrong(problem);
    }

    // Missing a model is said before a picture is read, so a script finds
    // out at once, whatever it pipes in.
    if (const segment::Error problem = segment::available())
        return fail(problem.detail);
    // And an output it can't write, before the model's two seconds.
    if (!toOutput)
        if (const QString why = unwritable(out); !why.isEmpty())
            return fail("Could not write " + out + ": " + why + ".");

    QString error;
    QImage image;
    // The picture's own bytes, when a reading is saved or used: what ties
    // the reading to it.
    QByteArray bytes;
    if (fromInput) {
        QFile input;
        if (!input.open(stdin, QIODevice::ReadOnly))
            return fail("Could not read standard input: " + input.errorString());
        bytes = input.readAll();
        if (bytes.isEmpty())
            return fail("Could not read a picture from standard input: nothing came in.");
    } else {
        if (!QFileInfo(path).isFile())
            return fail("No such file: " + path);
        if (saving || reused) {
            QFile file(path);
            if (!file.open(QIODevice::ReadOnly))
                return fail("Could not read " + path + ": " + file.errorString());
            bytes = file.readAll();
        }
    }
    // The picture's pixels: read at once, unless a reading means only the
    // cutout (or a scrap of text's test) needs them, and then only then.
    auto readPicture = [&]() -> bool {
        if (!image.isNull())
            return true;
        if (fromInput) {
            QBuffer buffer(&bytes);
            buffer.open(QIODevice::ReadOnly);
            image = read(&buffer, &error);
            if (image.isNull())
                error = "Could not read a picture from standard input: " + oneLine(error);
        } else {
            QFile file(path);
            if (!file.open(QIODevice::ReadOnly)) {
                error = "Could not read " + path + ": " + file.errorString();
                return false;
            }
            image = read(&file, &error);
            if (image.isNull())
                error = "Could not read " + path + ": " + oneLine(error);
        }
        qCDebug(timing, "picture read in %lld ms from the start", clock.elapsed());
        return !image.isNull();
    };

    segment::Segmenter segmenter;
    segment::Embedding embedding;
    QSize size;
    if (reused) {
        // The decoder opens (most of a lift from a reading) while the
        // reading is loaded and checked.
        segment::Error decoderProblem;
        std::thread decoderOpening([&] { decoderProblem = segmenter.openDecoder(); });
        const auto opened = qScopeGuard([&] {
            if (decoderOpening.joinable())
                decoderOpening.join();
        });
        QFile file(parser.value(fromReading));
        if (!file.open(QIODevice::ReadOnly))
            return fail("Could not read the reading " + parser.value(fromReading) + ": " + file.errorString());
        const QByteArray saved = file.readAll();
        embedding = reading::decode(saved, reading::pictureIdentity(bytes), reading::modelIdentity(), &error);
        if (!embedding.valid())
            return fail("Can't lift from the reading " + parser.value(fromReading) + ": " + error + ".");
        size = uprightSize(bytes);
        if (!size.isValid()) {
            if (!readPicture())
                return fail(error);
            size = image.size();
        }
        if (size != embedding.geometry.picture)
            return fail("Can't lift from the reading " + parser.value(fromReading) + ": it is of another picture.");
        qCDebug(timing, "reading loaded in %lld ms from the start", clock.elapsed());
        decoderOpening.join();
        if (decoderProblem)
            return fail(oneLine(decoderProblem.detail));
        qCDebug(timing, "decoder open in %lld ms from the start", clock.elapsed());
    } else {
        if (!readPicture())
            return fail(error);
        size = image.size();
        if (saving) {
            if (const segment::Error problem = segmenter.encode(image, &embedding))
                return fail(oneLine(problem.detail));
            qCDebug(timing, "read in %lld ms from the start", clock.elapsed());
            QSaveFile file(out);
            file.setDirectWriteFallback(false);
            const QByteArray saved =
                reading::encode(embedding, reading::pictureIdentity(bytes), reading::modelIdentity());
            if (!file.open(QIODevice::WriteOnly) || !writeAll(file, saved) || !file.commit())
                return fail("Could not write " + out + ": " + oneLine(file.errorString()));
            print(stdout, QString("Wrote %1 (the reading of a %2x%3 picture)").arg(out).arg(size.width()).arg(size.height()));
            return done;
        }
    }
    if (const QString problem = outside(size, points, boxed); !problem.isEmpty())
        return wrong(problem);
    // Neither box nor point: the picture was taken round the subject, as a
    // screenshot of a region is, so the whole of it is the box.
    const bool whole = !boxed && points.isEmpty();

    if (!reused) {
        // The decoder opens (about an eighth of a second) while the encoder reads.
        segment::Error decoderProblem;
        std::thread decoderOpening([&] { decoderProblem = segmenter.openDecoder(); });
        const segment::Error encodeProblem = segmenter.encode(image, &embedding);
        decoderOpening.join();
        if (encodeProblem)
            return fail(oneLine(encodeProblem.detail));
        if (decoderProblem)
            return fail(oneLine(decoderProblem.detail));
        qCDebug(timing, "read in %lld ms from the start", clock.elapsed());
        // One picture, one decode: the encoder's memory can go now.
        segmenter.releaseEncoder();
    }
    // One point picks the whole subject under it (segment::pick), and on
    // background, or on what the model isn't sure of, lifts nothing. A box,
    // or the whole picture, does the same within it, with or without points,
    // and holds to the gate even when a candidate is asked for: only points
    // on the subject (--at) are the caller's own say.
    const bool pointed = parser.isSet(at);
    segment::Masks masks;
    segment::Decision decision;
    // With neither box nor point, the box is the picture inset by a
    // twentieth; when that reads no subject, by a tenth (README.md has why).
    const QList<double> insets = whole ? QList<double>(segment::framedInsets.begin(), segment::framedInsets.end())
                                       : QList<double>{0};
    for (double inset : insets) {
        if (whole)
            boxed = segment::framedBox(size, inset);
        if (const segment::Error problem = segmenter.decode(embedding, points, &masks, boxed.value_or(QRectF())))
            return fail(oneLine(problem.detail));
        masks.framed = whole;
        masks.screen = parser.isSet(screen);
        decision = segment::decide(masks, chosen, int(points.size()), boxed.has_value(), pointed);
        if (decision.lifts)
            break;
    }
    qCDebug(timing, "decoded in %lld ms from the start", clock.elapsed());
    chosen = decision.reading;
    if (!decision.lifts && !parser.isSet(force)) {
        const QString where = whole  ? QString("in the picture")
                              : boxed ? "in " + describe(*boxed)
                                      : QString("at %1,%2").arg(points.first().at.x()).arg(points.first().at.y());
        const QString why = segment::refusal(masks, decision, pointed);
        if (parser.isSet(json)) {
            QJsonObject answer{{"lifted", false}, {"reason", why}, {"scores", scores(masks)},
                               {"candidates", candidates(masks)}};
            if (boxed)
                answer.insert("box", boxJson(*boxed));
            print(report, answer);
        }
        // With the JSON on standard error already, it says why itself.
        if (!parser.isSet(json) || report != stderr)
            print(stderr, QString("Nothing to lift %1: %2. --force lifts it anyway.").arg(where, why));
        return nothingFound;
    }
    if (chosen < 0)
        chosen = masks.best();
    QList<QPolygonF> edge;
    const QImage alpha = segment::alpha(masks, chosen, parser.isSet(outline) ? &edge : nullptr);
    const QRect bounds = segment::bounds(alpha);
    if (bounds.isEmpty()) {
        print(stderr, "Nothing to lift: the model found no subject there.");
        return nothingFound;
    }
    qCDebug(timing, "cut in %lld ms from the start", clock.elapsed());
    // A single point on a word, as a press on one: a scrap of text is no
    // subject. Only something no taller than a line can be one, so only then
    // are the picture's pixels needed to tell.
    if (decision.picked && pointed && !parser.isSet(force) && bounds.height() * 24 <= size.height()) {
        if (!readPicture())
            return fail(error);
        if (segment::scrapOfText(image, bounds)) {
            const QString why("it's a scrap of text");
            if (parser.isSet(json))
                print(report, QJsonObject{{"lifted", false}, {"reason", why}, {"scores", scores(masks)},
                                          {"candidates", candidates(masks)}});
            if (!parser.isSet(json) || report != stderr)
                print(stderr, QString("Nothing to lift at %1,%2: %3. --force lifts it anyway.")
                                  .arg(points.first().at.x()).arg(points.first().at.y()).arg(why));
            return nothingFound;
        }
    }
    // Each reading's cut, the chosen one's as above and the other two's on
    // threads of their own: a caller showing another needn't run again.
    const bool all = parser.isSet(allCandidates);
    std::array<QImage, 3> alphas;
    std::array<QList<QPolygonF>, 3> edges;
    std::array<QRect, 3> boxes;
    QRect covered = bounds;
    if (all) {
        std::vector<std::thread> cutting;
        for (int k = 0; k < 3; ++k)
            if (k != chosen)
                cutting.emplace_back([&, k] {
                    alphas[k] = segment::alpha(masks, k, parser.isSet(outline) ? &edges[k] : nullptr);
                    boxes[k] = segment::bounds(alphas[k]);
                });
        for (std::thread &thread : cutting)
            thread.join();
        alphas[chosen] = alpha;
        edges[chosen] = edge;
        boxes[chosen] = bounds;
        for (const QRect &box : boxes)
            covered |= box;
    }
    const QRect crop = parser.isSet(noCrop) ? QRect(QPoint(0, 0), size) : covered;
    QImage lifted;
    if (all) {
        lifted = channels(alphas, crop);
    } else if (parser.isSet(mask)) {
        lifted = grey(alpha, crop);
    } else {
        if (!readPicture())
            return fail(error);
        if (image.size() != size)
            return fail("Can't lift from the reading " + parser.value(fromReading) + ": it is of another picture.");
        lifted = segment::cutout(image, alpha, crop);
    }
    image = QImage();
    qCDebug(timing, "cut out in %lld ms from the start", clock.elapsed());
    if (toOutput) {
        // A reader that has gone (a closed pipe) is a write that fails, said
        // in a line, rather than a signal that ends omalift without a word.
        std::signal(SIGPIPE, SIG_IGN);
        QFile standardOutput;
        if (!standardOutput.open(stdout, QIODevice::WriteOnly) || !writeAll(standardOutput, png(lifted)))
            return fail("Could not write the PNG to standard output: " + oneLine(standardOutput.errorString()));
    } else if (!writePng(lifted, out, &error)) {
        return fail("Could not write " + out + ": " + oneLine(error));
    }
    qCDebug(timing, "written in %lld ms from the start", clock.elapsed());

    if (parser.isSet(json)) {
        QJsonObject answer{{"lifted", true},
                           {"output", out},
                           {"width", lifted.width()},
                           {"height", lifted.height()},
                           {"subject", QJsonObject{{"x", bounds.x()}, {"y", bounds.y()},
                                                   {"width", bounds.width()}, {"height", bounds.height()}}},
                           {"candidate", chosen},
                           {"score", double(masks.scores[chosen])},
                           {"scores", scores(masks)},
                           {"candidates", candidates(masks)}};
        if (boxed)
            answer.insert("box", boxJson(*boxed));
        if (parser.isSet(outline))
            answer.insert("outline", loopsJson(edge));
        if (all) {
            // In the PNG's channels' order: red is 0, green 1, blue 2. One
            // with nothing in it has no subject.
            QJsonArray cuts;
            for (int k = 0; k < 3; ++k) {
                QJsonObject cut{{"candidate", k},
                                {"subject", boxes[k].isEmpty() ? QJsonValue()
                                                               : QJsonValue(QJsonObject{{"x", boxes[k].x()},
                                                                                        {"y", boxes[k].y()},
                                                                                        {"width", boxes[k].width()},
                                                                                        {"height", boxes[k].height()}})}};
                if (parser.isSet(outline))
                    cut.insert("outline", loopsJson(edges[k]));
                cuts.append(cut);
            }
            answer.insert("crop", QJsonObject{{"x", crop.x()}, {"y", crop.y()},
                                              {"width", crop.width()}, {"height", crop.height()}});
            answer.insert("cuts", cuts);
        }
        print(report, answer);
    } else {
        print(report, QString("Wrote %1 (%2x%3 from %4,%5, candidate %6, score %7)")
                          .arg(out).arg(lifted.width()).arg(lifted.height()).arg(crop.x()).arg(crop.y())
                          .arg(chosen).arg(masks.scores[chosen], 0, 'f', 2));
    }
    return done;
}

}  // namespace cli
