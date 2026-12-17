#include <QDir>
#include <QFile>
#include <QScopeGuard>
#include <QTemporaryDir>
#include <QtTest>
#include <array>
#include <cmath>
#include <functional>

#include "cli.h"
#include "reading.h"
#include "segment.h"

namespace {

bool write(const QString &path, const QByteArray &contents) {
    QFile file(path);
    return file.open(QIODevice::WriteOnly) && file.write(contents) == contents.size();
}

}  // namespace

// The pick and the gate are Omaview's (src/segment.cpp is shared), so these
// are its tests of them, with the whole picture as a box added for omalift.
class OmaliftTests : public QObject {
    Q_OBJECT

private slots:
    void liftGateRefusesBackground() {
        // A 1024x768 picture: on the decoder's grid, 256 by 192 of it.
        auto masks = [](float score, auto in) {
            segment::Masks m;
            m.geometry = segment::Geometry::of(QSize(1024, 768));
            m.scores = {score, score, score};
            m.logits.assign(3 * segment::maskSide * segment::maskSide, -8.0f);
            for (int y = 0; y < segment::maskSide; ++y)
                for (int x = 0; x < segment::maskSide; ++x)
                    if (in(x, y))
                        m.logits[size_t(y * segment::maskSide + x)] = 8.0f;
            return m;
        };
        auto disc = [](double cx, double cy, double r) {
            return [=](int x, int y) { return std::hypot(x - cx, y - cy) < r; };
        };
        // A small thing in the middle: a mug's rabbit, a name tag.
        segment::Confidence small = segment::measure(masks(0.9f, disc(128, 96, 6)), 0);
        QVERIFY(small.area > 0 && small.area < 0.01);
        QCOMPARE(small.border, 0.0);
        QCOMPARE(small.stability, 1.0);
        QVERIFY(segment::confident(small));
        // A subject the frame cuts off at the bottom.
        QVERIFY(segment::confident(segment::measure(masks(0.95f, disc(128, 191, 60)), 0)));
        // Sky: the top third, along the whole top edge and down both sides.
        const segment::Confidence sky = segment::measure(masks(1.0f, [](int, int y) { return y < 64; }), 0);
        QVERIFY2(sky.border > 0.3, qPrintable(QString::number(sky.border)));
        QVERIFY(!segment::confident(sky));
        // A wall behind everything, off the edges but most of the picture.
        const segment::Confidence wall = segment::measure(masks(0.99f, [](int x, int y) {
            return x > 8 && x < 247 && y > 8 && y < 183; }), 0);
        QCOMPARE(wall.border, 0.0);
        QVERIFY(wall.area > 0.5);
        QVERIFY(!segment::confident(wall));
        // A close-up the frame cuts off along the bottom, as a portrait is:
        // over half the picture, and a subject all the same.
        const segment::Confidence portrait = segment::measure(masks(0.98f, [](int x, int y) {
            return x > 40 && x < 216 && y > 20; }), 0);
        QVERIFY(portrait.area > 0.5 && portrait.border < 0.3 && portrait.bottom > 0.5 && portrait.top == 0);
        QVERIFY(segment::confident(portrait));
        // As much reaching the top as well is a backdrop, not a sitter.
        const segment::Confidence backdrop = segment::measure(masks(0.98f, [](int x, int y) {
            return (x > 40 && x < 216 && y > 20) || (x > 100 && x < 140); }), 0);
        QVERIFY(backdrop.area > 0.5 && backdrop.border < 0.3 && backdrop.top > 0.05);
        QVERIFY(!segment::confident(backdrop));
        // The model unsure of a thing, however thing-like.
        QVERIFY(!segment::confident(segment::measure(masks(0.6f, disc(128, 96, 30)), 0)));
        // The padding below the picture's rows is no part of its edge.
        QCOMPARE(segment::measure(masks(0.9f, [](int, int y) { return y >= 192; }), 0).area, 0.0);

        // A box stands in for the picture: the picture's 200,160 400x320,
        // the grid's 50,40 to 150,120.
        auto boxed = [&](float score, auto in) {
            segment::Masks m = masks(score, in);
            m.box = QRectF(200, 160, 400, 320);
            return m;
        };
        // A subject filling most of a box drawn round it is still one: the
        // frame cuts nothing off, and it keeps off the rim.
        const segment::Confidence filled = segment::measure(boxed(0.98f, [](int x, int y) {
            return x > 58 && x < 142 && y > 46 && y < 116; }), 0);
        QVERIFY2(filled.area > 0.5 && filled.border < 0.1, qPrintable(QString::number(filled.border)));
        QVERIFY(filled.held && segment::confident(filled));
        // Grass boxed fills the rim all round as well.
        const segment::Confidence lawn = segment::measure(boxed(0.95f, [](int x, int y) {
            return x >= 40 && x < 160 && y >= 30 && y < 130; }), 0);
        QVERIFY2(lawn.border > 0.9, qPrintable(QString::number(lawn.border)));
        QVERIFY(!segment::confident(lawn));
        // One running well out of the box isn't what was boxed.
        const segment::Confidence spilling = segment::measure(boxed(0.98f, [](int x, int y) {
            return x > 70 && x < 200 && y > 60 && y < 100; }), 0);
        QVERIFY(spilling.boxed < 0.9 && !spilling.held);
    }

    void liftPicksTheWholeSubject() {
        // Three guesses on a 1024x768 picture, each a shape on the decoder's
        // grid at a logit of 8, with a softer fringe at 0.5 where asked.
        using Shape = std::function<float(int, int)>;
        auto masks = [](std::array<float, 3> scores, std::array<Shape, 3> shapes, QPointF press) {
            segment::Masks m;
            m.geometry = segment::Geometry::of(QSize(1024, 768));
            m.scores = scores;
            m.includes = {press};
            m.logits.assign(3 * segment::maskSide * segment::maskSide, -8.0f);
            for (int k = 0; k < 3; ++k)
                for (int y = 0; y < segment::maskSide; ++y)
                    for (int x = 0; x < segment::maskSide; ++x)
                        m.logits[size_t((k * segment::maskSide + y) * segment::maskSide + x)] = shapes[k](x, y);
            return m;
        };
        auto box = [](int x0, int y0, int x1, int y1, float in = 8) {
            return Shape([=](int x, int y) { return x >= x0 && x < x1 && y >= y0 && y < y1 ? in : -8.0f; });
        };
        auto both = [](Shape a, Shape b) { return Shape([=](int x, int y) { return std::max(a(x, y), b(x, y)); }); };
        // A press at the grid's 100,100 is the picture's 400,400.
        const QPointF press(400, 400);
        const Shape jacket = box(90, 90, 110, 115);
        const Shape person = box(85, 70, 115, 160);
        // The jacket scores a little higher than the person in it: the person.
        QCOMPARE(segment::pick(masks({0.98f, 0.5f, 0.965f}, {jacket, box(0, 0, 1, 1), person}, press)), 2);
        // Far lower, it's the jacket after all.
        QCOMPARE(segment::pick(masks({0.98f, 0.5f, 0.9f}, {jacket, box(0, 0, 1, 1), person}, press)), 0);
        // Many times larger is something else it's on: the salmon, not the
        // bear holding it.
        const Shape salmon = box(95, 95, 105, 105);
        const Shape bear = both(salmon, box(20, 40, 100, 180));
        QCOMPARE(segment::pick(masks({0.93f, 0.92f, 0.91f}, {salmon, salmon, bear}, press)), 0);
        // One dragging in a neighbour's scraps by a soft fringe loses to the
        // clean one, though it scores higher: the teddy, not the teddy with
        // bits of the kitten.
        const Shape teddy = box(80, 80, 130, 150);
        const Shape scraps = both(teddy, box(40, 60, 80, 150, 0.5f));
        QCOMPARE(segment::pick(masks({0.85f, 0.948f, 0.956f}, {box(95, 95, 105, 105), teddy, scraps}, press)), 1);
        // A guess in two pieces, or one off the press, is passed over.
        const Shape apart = both(box(90, 90, 110, 110), box(150, 150, 170, 170));
        const Shape elsewhere = box(10, 10, 30, 30);
        QCOMPARE(segment::pick(masks({0.99f, 0.98f, 0.9f}, {apart, elsewhere, jacket}, press)), 2);
        // None holding the press in one piece: nothing.
        const segment::Masks none = masks({0.99f, 0.98f, 0.97f}, {apart, elsewhere, elsewhere}, press);
        QCOMPARE(segment::pick(none), -1);
        QVERIFY(!segment::lifts(none, segment::pick(none)));
        // A clean patch beside background the model scored highest: no
        // subject either (a press on a lawn, a tuft of it off the edge).
        const Shape lawn = both(box(0, 60, 120, 192), box(140, 60, 256, 192));
        const segment::Masks grass = masks({0.85f, 0.8f, 0.95f}, {jacket, jacket, lawn}, press);
        QCOMPARE(segment::pick(grass), 0);
        QVERIFY(!segment::lifts(grass, segment::pick(grass)));
        QVERIFY(segment::lifts(masks({0.98f, 0.5f, 0.965f}, {jacket, box(0, 0, 1, 1), person}, press), 2));
    }

    // On a screen a press on a thing in a picture reads as the thing, the
    // picture's rectangle and the window; the picture is no subject itself.
    void liftOnAScreenPassesOverThePicture() {
        using Shape = std::function<float(int, int)>;
        auto masks = [](std::array<float, 3> scores, std::array<Shape, 3> shapes, bool screen) {
            segment::Masks m;
            m.geometry = segment::Geometry::of(QSize(1024, 768));
            m.scores = scores;
            m.includes = {QPointF(400, 400)};  // the grid's 100,100
            m.screen = screen;
            m.logits.assign(3 * segment::maskSide * segment::maskSide, -8.0f);
            for (int k = 0; k < 3; ++k)
                for (int y = 0; y < segment::maskSide; ++y)
                    for (int x = 0; x < segment::maskSide; ++x)
                        m.logits[size_t((k * segment::maskSide + y) * segment::maskSide + x)] = shapes[k](x, y);
            return m;
        };
        // A card with corners rounded `r` cells, or square.
        auto card = [](int x0, int y0, int x1, int y1, double r = 0) {
            return Shape([=](int x, int y) {
                if (x < x0 || x >= x1 || y < y0 || y >= y1)
                    return -8.0f;
                const double dx = std::max({0.0, x0 + r - x - 0.5, x + 0.5 - (x1 - r)});
                const double dy = std::max({0.0, y0 + r - y - 0.5, y + 0.5 - (y1 - r)});
                return std::hypot(dx, dy) <= r ? 8.0f : -8.0f;
            });
        };
        const Shape sneaker([](int x, int y) { return std::hypot((x - 100) / 2.0, y - 100) < 12 ? 8.0f : -8.0f; });
        const Shape picture = card(70, 80, 130, 125, 3);
        const Shape window = card(10, 10, 200, 180);
        // What each fills of its box: the rounded card and the window are
        // rectangles, the sneaker isn't.
        const segment::Masks reads = masks({0.95f, 0.967f, 0.91f}, {sneaker, picture, window}, false);
        QVERIFY(segment::measure(reads, 0).filled < 0.85);
        QVERIFY(segment::rectangle(segment::measure(reads, 1)) && segment::rectangle(segment::measure(reads, 2)));
        QCOMPARE(segment::measure(reads, 2).filled, 1.0);
        // Without --screen the whole over the part is the picture, as before;
        // with it, the sneaker.
        QCOMPARE(segment::pick(reads), 1);
        QCOMPARE(segment::pick(masks({0.95f, 0.967f, 0.91f}, {sneaker, picture, window}, true)), 0);
        // A press on a picture with nothing in it reads as rectangles alone:
        // the pick is as without it.
        const Shape icon = card(90, 90, 110, 110);
        QCOMPARE(segment::pick(masks({0.95f, 0.96f, 0.91f}, {icon, picture, window}, true)),
                 segment::pick(masks({0.95f, 0.96f, 0.91f}, {icon, picture, window}, false)));
        // The thing must lie inside the rectangle for it to be passed over:
        // a part of the picture and more beside it is no thing in it.
        const Shape spilling([](int x, int y) { return std::hypot((x - 130) / 2.0, y - 100) < 15 ? 8.0f : -8.0f; });
        QCOMPARE(segment::pick(masks({0.95f, 0.967f, 0.3f}, {spilling, picture, window}, true)), 1);
        // A press on what lies round a thing in a picture, the snow round a
        // cat, reads as the picture with the thing cut out of it: no
        // rectangle for the hole, and no subject. Off a screen it is as it was.
        const Shape big = card(20, 20, 220, 170);
        const Shape cat([](int x, int y) { return std::hypot((x - 120) / 1.5, y - 100) < 45 ? 8.0f : -8.0f; });
        const Shape snow([=](int x, int y) { return big(x, y) > 0 && cat(x, y) < 0 ? 8.0f : -8.0f; });
        auto pressed = [&](segment::Masks m) {
            m.includes = {QPointF(160, 160)};  // the grid's 40,40, on the snow
            return m;
        };
        const segment::Masks ground = pressed(masks({0.98f, 0.9f, 0.5f}, {snow, big, window}, true));
        const segment::Confidence round = segment::measure(ground, 0);
        QVERIFY2(!segment::rectangle(round) && round.rim > 0.9, qPrintable(QString::number(round.rim)));
        QVERIFY(segment::backdrop(round));
        QVERIFY(!segment::lifts(ground, segment::pick(ground)));
        const segment::Masks photo = pressed(masks({0.98f, 0.9f, 0.5f}, {snow, big, window}, false));
        QCOMPARE(segment::pick(photo), 0);
        // The cat itself touches its box at four points, and lifts.
        const segment::Masks thing = masks({0.98f, 0.9f, 0.5f}, {cat, big, window}, true);
        QVERIFY2(segment::measure(thing, 0).rim < 0.2, qPrintable(QString::number(segment::measure(thing, 0).rim)));
        QCOMPARE(segment::pick(thing), 0);
        QVERIFY(segment::lifts(thing, 0));
        // Too small to tell by its edge: a few cells are mostly edge.
        const Shape dot([](int x, int y) { return std::hypot(x - 100.0, y - 100.0) < 3 ? 8.0f : -8.0f; });
        QVERIFY(!segment::backdrop(segment::measure(masks({0.98f, 0.9f, 0.5f}, {dot, big, window}, true), 0)));
    }

    // A region dragged tight round a subject may cut it off along one side;
    // background fills the rim along all four.
    void liftForgivesTheOneSideARegionCutsOff() {
        // A 1024x768 region: the grid's 256 by 192; inset a twentieth, the
        // box is the grid's 13,10 to 243,182.
        auto masks = [](auto in) {
            segment::Masks m;
            m.geometry = segment::Geometry::of(QSize(1024, 768));
            m.scores = {0.98f, 0.98f, 0.98f};
            m.box = segment::framedBox(QSize(1024, 768), segment::framedInsets[0]);
            m.framed = true;
            m.logits.assign(3 * segment::maskSide * segment::maskSide, -8.0f);
            for (int y = 0; y < segment::maskSide; ++y)
                for (int x = 0; x < segment::maskSide; ++x)
                    if (in(x, y))
                        m.logits[size_t(y * segment::maskSide + x)] = 8.0f;
            return m;
        };
        // A cat whose feet the region cut off: it runs over the bottom.
        const auto cat = [](int x, int y) { return x > 60 && x < 196 && y > 40 && y < 192; };
        segment::Masks cut = masks(cat);
        const segment::Confidence framed = segment::measure(cut, 0);
        QVERIFY(framed.bottom > 0.5);
        QVERIFY2(framed.border < 0.1, qPrintable(QString::number(framed.border)));
        QVERIFY(segment::confident(framed));
        // The same as a box someone drew counts the bottom.
        cut.framed = false;
        QVERIFY(segment::measure(cut, 0).border > framed.border);
        // Grass to the edges, or along three of them, is no subject.
        QVERIFY(!segment::confident(segment::measure(masks([](int, int y) { return y < 192; }), 0)));
        QVERIFY(!segment::confident(segment::measure(masks([](int x, int y) { return x > 100 && y < 192; }), 0)));
    }

    void liftFindsTheModelInTheDataDirectories() {
        // As ~/.local/share and /usr/share are, both files in one folder.
        QTemporaryDir home, system;
        const QByteArray dataHome = qgetenv("XDG_DATA_HOME"), dataDirs = qgetenv("XDG_DATA_DIRS");
        const auto restore = qScopeGuard([&] {
            qputenv("XDG_DATA_HOME", dataHome);
            qputenv("XDG_DATA_DIRS", dataDirs);
        });
        qputenv("XDG_DATA_HOME", home.path().toUtf8());
        qputenv("XDG_DATA_DIRS", system.path().toUtf8());
        const auto install = [](const QTemporaryDir &root, const char *folder, bool both = true) {
            QVERIFY(QDir(root.path()).mkpath(folder));
            QVERIFY(write(root.filePath(QString(folder) + "/" + segment::encoderFile), "x"));
            if (both)
                QVERIFY(write(root.filePath(QString(folder) + "/" + segment::decoderFile), "x"));
        };
        // Half a model in the user's folder is no model, and says why.
        install(home, segment::modelDirectory, false);
        QVERIFY(segment::modelPath().isEmpty());
        const segment::Error missing = segment::available();
        // onnxruntime comes first: built without it, or with it but not
        // loading, no model would help.
        const bool runs = !segment::runtime();
        QCOMPARE(missing.problem, runs ? segment::Problem::NoModel : segment::Problem::Unsupported);
        QVERIFY(missing.detail.contains(runs ? segment::decoderFile : "onnxruntime"));
        // Omaview's, installed for it, serves when omalift has none.
        install(system, segment::omaviewModelDirectory);
        QCOMPARE(segment::modelPath(), QDir(system.filePath(segment::omaviewModelDirectory)).absolutePath());
        // Omalift's own comes first, from any data directory.
        install(system, segment::modelDirectory);
        QCOMPARE(segment::modelPath(), QDir(system.filePath(segment::modelDirectory)).absolutePath());
        install(home, segment::modelDirectory);
        QCOMPARE(segment::modelPath(), QDir(home.filePath(segment::modelDirectory)).absolutePath());
        // A file under the model's name that can't be it (a stub, a page
        // saved by mistake) is said to be damaged, before any run.
        if (runs) {
            const segment::Error damaged = segment::available();
            QCOMPARE(damaged.problem, segment::Problem::NoModel);
            QVERIFY2(damaged.detail.contains("damaged") && damaged.detail.contains("too small"), qPrintable(damaged.detail));
        }
#ifdef OMALIFT_ONNX
        QVERIFY(segment::supported());
#else
        QVERIFY(!segment::supported());
#endif
    }

    // The model's threads are set from the cores this process may run on,
    // counted by the hardware threads that share each.
    void coresAreCountedBySiblingsWithinTheAffinity() {
        QTemporaryDir sys;
        const auto cpu = [&](const QString &machine, int n, const QByteArray &siblings, const QByteArray &coreId) {
            const QString topology = QString("%1/cpu%2/topology").arg(machine).arg(n);
            QVERIFY(QDir(sys.path()).mkpath(topology));
            QVERIFY(write(sys.filePath(topology + "/core_cpus_list"), siblings + "\n"));
            QVERIFY(write(sys.filePath(topology + "/core_id"), coreId + "\n"));
        };
        // Two clusters of four, as ARM numbers them: core_id 0 to 3 in each,
        // eight cores all the same.
        for (int n = 0; n < 8; ++n)
            cpu("arm", n, QByteArray::number(n), QByteArray::number(n % 4));
        QCOMPARE(segment::physicalCores(sys.filePath("arm"), {0, 1, 2, 3, 4, 5, 6, 7}), 8);
        // Two cores of two threads each.
        for (int n = 0; n < 4; ++n)
            cpu("x86", n, n % 2 ? "1,3" : "0,2", QByteArray::number(n % 2));
        QCOMPARE(segment::physicalCores(sys.filePath("x86"), {0, 1, 2, 3}), 2);
        // Held to some of them (taskset, a container): only theirs count.
        QCOMPARE(segment::physicalCores(sys.filePath("x86"), {0, 2}), 1);
        QCOMPARE(segment::physicalCores(sys.filePath("arm"), {4, 5}), 2);
        // No topology to read: each allowed CPU is a core.
        QCOMPARE(segment::physicalCores(sys.filePath("none"), {0, 1, 2}), 3);
        QVERIFY(segment::availableCores() >= 1);
    }

    void readingRoundTripsAndRefusesWhatIsntItsOwn() {
        segment::Embedding embedding;
        embedding.geometry = segment::Geometry::of(QSize(1500, 1000));
        for (std::vector<float> *floats : {&embedding.image, &embedding.positional}) {
            floats->resize(segment::embeddingSize);
            for (size_t i = 0; i < floats->size(); ++i)
                (*floats)[i] = float(i % 977) * (floats == &embedding.image ? 0.5f : -0.25f);
        }
        const QByteArray picture = reading::pictureIdentity("the picture's bytes");
        const QByteArray model = QByteArray("sixteen bytes!!!");
        const QByteArray bytes = reading::encode(embedding, picture, model);
        QString error;
        const segment::Embedding back = reading::decode(bytes, picture, model, &error);
        QVERIFY2(back.valid(), qPrintable(error));
        QCOMPARE(back.geometry.picture, QSize(1500, 1000));
        QCOMPARE(back.geometry.scaled, embedding.geometry.scaled);
        QVERIFY(back.image == embedding.image);
        QVERIFY(back.positional == embedding.positional);

        // Each way a reading isn't this picture's, this model's, or whole:
        // refused, saying which, never a reading of something else.
        auto refused = [&](const QByteArray &given, const QByteArray &forPicture, const QByteArray &forModel) {
            QString why;
            const bool valid = reading::decode(given, forPicture, forModel, &why).valid();
            return valid ? QString() : why;
        };
        QCOMPARE(refused(bytes, reading::pictureIdentity("another picture"), model), QString("it is of another picture"));
        QVERIFY(refused(bytes, picture, QByteArray("another model!!!")).contains("another model"));
        QCOMPARE(refused(bytes.left(bytes.size() - 4), picture, model), QString("it is cut short"));
        QCOMPARE(refused(bytes.left(40), picture, model), QString("it is cut short"));
        QCOMPARE(refused(bytes + "x", picture, model), QString("it is too long"));
        QCOMPARE(refused(QByteArray(8 + 4, 'x') + bytes.mid(12), picture, model), QString("it isn't an omalift reading"));
        QByteArray newer = bytes;
        newer[8] = char(reading::version + 1);
        QVERIFY(refused(newer, picture, model).contains("version 2"));
    }
};

QTEST_GUILESS_MAIN(OmaliftTests)
#include "omalift_tests.moc"
