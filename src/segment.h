#pragma once

#include <QImage>
#include <QList>
#include <QPointF>
#include <QPolygonF>
#include <QRect>
#include <QRectF>
#include <QSize>
#include <QString>
#include <array>
#include <atomic>
#include <memory>
#include <vector>

// This file is Omaview's src/segment.h, with omalift's model folder: a fix to
// one belongs in both.
//
// Lifting a subject out of a picture: press on it, and what it is comes away
// from its background. MobileSAM does the seeing, through onnxruntime when the
// build has it: an encoder reads the whole picture once (a second or two on a
// laptop's CPU), and a small decoder turns each press into masks in tens of
// milliseconds, so more presses, to add or take away, come back at once.
//
// Nothing here is a QObject, so the command line, the tests and the window's
// worker threads share it. A Segmenter may encode on two threads at once, one
// of them at idle priority (a reading ahead of any press) and one not; it
// keeps an encoder for each, since a session's threads take the priority of
// the thread that opens it. Everything else, and decoding, is from one
// thread at a time; interrupt() may come from any.
namespace segment {

// Where the model's two files live: omalift/models/mobilesam under
// $XDG_DATA_HOME (~/.local/share), where the user puts them, then under each
// of $XDG_DATA_DIRS in turn (/usr/local/share, /usr/share), where a package
// does; failing those, Omaview's folder in the same places, since it uses the
// same model. Omalift never downloads them.
inline constexpr const char *modelDirectory = "omalift/models/mobilesam";
inline constexpr const char *omaviewModelDirectory = "omaview/models/mobilesam";
inline constexpr const char *encoderFile = "vision_encoder.onnx";
inline constexpr const char *decoderFile = "prompt_encoder_mask_decoder.onnx";

// The encoder sees a 1024 pixel square; the decoder answers at 256.
inline constexpr int inputSide = 1024;
inline constexpr int maskSide = 256;
inline constexpr int embeddingSize = 256 * 64 * 64;

enum class Problem {
    None,
    Unsupported,  // built without onnxruntime, or it can't be loaded
    NoModel,      // the model's files aren't installed
    NoPicture,    // nothing to look at
    Outside,      // a point lies outside the picture
    Failed,       // onnxruntime refused, or the model isn't the one expected
    Cancelled,
};

// What went wrong, for the window to say in its own words (from the problem)
// and the command line in English (the detail).
struct Error {
    Problem problem = Problem::None;
    QString detail;
    explicit operator bool() const { return problem != Problem::None; }
};

// Whether lifting can work on this machine, and if not, why not: built with
// onnxruntime, onnxruntime there to load (once, the first time it's asked),
// and the model's files there. Only looks for the files, so it is cheap
// enough to ask again whenever they may have changed. supported() is only
// whether it was built with onnxruntime, runtime() whether it also loads.
bool supported();
Error runtime();
Error available();
// The first of those folders holding both files, or empty: the one place
// that looks for them.
QString modelPath();

// How a picture sits in the encoder's square: scaled so its longer side is
// 1024, at the top left, the rest zero.
struct Geometry {
    QSize picture;
    double scale = 0;
    QSize scaled;

    static Geometry of(QSize picture);
    bool valid() const { return scale > 0; }
    // A point in the upright picture's pixels, in the encoder's square.
    QPointF toModel(QPointF point) const;
    bool contains(QPointF point) const;
};

// The encoder's input: the picture resized, normalized by ImageNet's mean and
// spread per channel, as planes of floats, 3 x 1024 x 1024.
std::vector<float> encoderInput(const QImage &picture, const Geometry &geometry);

// What the encoder made of one picture; every press decodes against it.
struct Embedding {
    Geometry geometry;
    std::vector<float> image;       // 256 x 64 x 64
    std::vector<float> positional;  // 256 x 64 x 64
    bool valid() const { return geometry.valid() && image.size() == size_t(embeddingSize)
                                && positional.size() == size_t(embeddingSize); }
};

// A press: on the subject (include) or on what isn't part of it.
struct Point {
    QPointF at;  // in the upright picture's pixels
    bool include = true;
};

// The decoder's three guesses at what was meant (a part, the thing, the thing
// and what it's on), as 256 x 256 logits over the encoder's square, with how
// sure it is of each.
struct Masks {
    Geometry geometry;
    QList<QPointF> includes;  // the points on the subject, in the picture's pixels
    QRectF box;               // the box drawn round it, in the picture's pixels, or empty
    // The box is the picture's own frame (omalift with no box or point): a
    // region dragged round a subject may cut it off along one side.
    bool framed = false;
    // The picture is a screen's: a reading that is only a filled rectangle
    // (a picture, a card, a window) is the frame round a subject, passed over
    // for a smaller one inside it that is a subject (see pick()).
    bool screen = false;
    std::array<float, 3> scores{};
    std::vector<float> logits;  // 3 x 256 x 256
    int best() const;
    bool valid() const { return geometry.valid() && logits.size() == size_t(3 * maskSide * maskSide); }
};

// How sure a mask is of being a subject, read off the decoder's own grid
// over where the picture sat: its predicted score; the share of the
// picture it covers; the share of the picture's edge it runs along, all
// round and side by side; its stability, as SAM's own automatic masks
// measure it, how much of the mask at a logit of -1 survives at +1 (an
// object's edge is sharp, a stretch of background's is not); the share of
// it in its largest piece; and whether it holds every point pressed on.
// With a box, the box stands in for the picture: the area is the share of
// the box; the edge is a rim just inside it, a twentieth of its size deep
// (sky or grass boxed reaches into it all round, a subject boxed with room
// round it hardly does); and holding means lying mostly inside it (boxed,
// the share of the mask that does) as well. And how much of its bounding
// box its largest piece fills: a rectangle, a picture or a window on a
// screen, fills all of it.
struct Confidence {
    float score = 0;
    double area = 0;
    double border = 0;
    double top = 0, bottom = 0, left = 0, right = 0;
    double stability = 0;
    double whole = 0;
    double filled = 0;
    // The share of that bounding box's own edge the largest piece lies
    // along: a thing touches its box here and there, what lies round a
    // thing in a picture runs along most of it.
    double rim = 0;
    double boxed = 1;
    bool held = false;
    bool inBox = false;  // measured against a box rather than the picture
};
Confidence measure(const Masks &masks, int candidate);
// Whether a mask is a subject to lift: see the rule in confident()'s body.
bool confident(const Confidence &c);
// Whether a reading is only a filled rectangle: on a screen, a picture, a
// card or a window, not a thing.
bool rectangle(const Confidence &c);
// Whether a reading is what lies round a thing in a picture on a screen,
// the snow round a cat: no rectangle, for the hole the thing leaves, but
// along most of its bounding box's edge as a rectangle is.
bool backdrop(const Confidence &c);
// Which of the three guesses a press means: a whole subject over a part of
// it, a clean edge over one that drags in pieces of a neighbour. -1 when
// none holds the press in one piece. See the rule in pick()'s body.
int pick(const Masks &masks);
// Whether a first press lifts `candidate` (from pick()): the model's own
// first choice and the pick are both subjects, not background.
bool lifts(const Masks &masks, int candidate);

// What a prompt lifts: `chosen` the candidate asked for, or -1; `points`
// how many points, on the subject or not; `boxed` whether a box was drawn
// (the picture's own frame included); `pointed` whether any point is on
// the subject. One point alone, or a box, picks (pick()); the rules
// (lifts()) apply whenever it picks or no point is on the subject; several
// points, or one with a candidate asked for, are the caller's own say.
struct Decision {
    int reading = -1;  // the candidate to lift: -1 for the model's best
    bool picked = false;
    bool gated = false;
    bool lifts = false;
};
Decision decide(const Masks &masks, int chosen, int points, bool boxed, bool pointed);
// Why a decision didn't lift, named by the first rule it failed.
QString refusal(const Masks &masks, const Decision &decision, bool pointed);

// Whether what a press found at `bounds` (in the picture's pixels) is a
// scrap of text, a word or a piece of a line: no taller than a line on a
// screen (a 24th of the picture), and holding two or more marks side by side
// on one line against an even ground, as letters stand. One press means a
// thing; a word on a page is no thing to lift, and a press on text lifts
// nothing. An icon is one mark, or marks stacked; a subject in a photo has
// no even ground round it. Only for a single press: a box drawn round text
// asks for it.
bool scrapOfText(const QImage &picture, QRect bounds);

// The box standing in for a whole picture: its frame inset by `inset` of
// its size on every side, so the rim the rules read falls on the room a
// region dragged round a subject has, not on its edge. framedInsets are
// tried in turn while nothing lifts (omalift's README.md has why).
QRectF framedBox(QSize picture, double inset);
inline constexpr std::array<double, 2> framedInsets{0.05, 0.1};

// The physical cores among the CPUs `allowed` (numbers under `cpus`, a
// sysfs folder such as /sys/devices/system/cpu), counted by the threads that
// share each; when the topology can't be read, every allowed CPU.
int physicalCores(const QString &cpus, const QList<int> &allowed);
// The physical cores this process may run on, which the model's threads are
// set from.
int availableCores();

// Bilinear resize with pixel centres at half steps, as OpenCV's INTER_LINEAR,
// which the model's own reference code uses.
std::vector<float> resize(const float *source, QSize from, QSize to);

// The decoder's 256 grid, up at 1024, steps in fours: blurred (about a
// Gaussian of 2.4 cells) so the edge cut from it runs smooth, not in stairs.
void smoothEdge(std::vector<float> &grid, QSize size);

// One candidate as the picture's alpha: logits up to 1024, cropped to where
// the picture sat, specks dropped (see dropSpecks), smoothed (smoothEdge), up
// to the picture's own size, cut at 0, and feathered over about a third of a
// grid cell in the picture's pixels, so a large photo's edge is as soft as a
// small one's.
// Format_Alpha8, picture-sized. With `outline`, also the edge of the same
// cut as trace() finds it on the 1024 grid, in the picture's pixels.
QImage alpha(const Masks &masks, int candidate, QList<QPolygonF> *outline = nullptr);
// The same in two steps, so what shows the subject at once needn't wait for
// the picture-sized alpha: first the cut on the 1024 grid, its edge in the
// picture's pixels, and the cut as a small alpha (Format_Alpha8, the grid's
// size, 255 in); then the picture-sized alpha from it.
struct Cut {
    Geometry geometry;
    std::vector<float> grid;
    QList<QPolygonF> outline;
    QImage small;
};
Cut cut(const Masks &masks, int candidate);
QImage alpha(const Cut &cut);
// The edges of a mask (`grid` > 0 is in) as closed loops through the middles
// of the pixel edges between in and out, staircases straightened and corners
// rounded, in the grid's own units. Outer edges run clockwise on screen,
// holes the other way; holes smaller than a thousandth of the grid go.
QList<QPolygonF> trace(const std::vector<float> &grid, QSize size);
// Drops the islands of a mask too small to be what was meant, as SAM's own
// post-processing does: a scatter of them far off would otherwise stretch
// the crop across the picture. An island holding a point on the subject
// stays, however small. `logits` is `size` large; returns how many went.
int dropSpecks(std::vector<float> &logits, QSize size, const QList<QPointF> &keep);
// The pixels alpha() lets through any of, or empty.
QRect bounds(const QImage &alpha);
// The picture through the alpha, cropped to `crop` (the whole picture when
// empty). Format_ARGB32, straight rather than premultiplied, so the colours
// at a soft edge survive as they are into a PNG.
QImage cutout(const QImage &picture, const QImage &alpha, QRect crop = QRect());

class Segmenter {
public:
    Segmenter();
    ~Segmenter();
    Segmenter(const Segmenter &) = delete;
    Segmenter &operator=(const Segmenter &) = delete;

    // The slow part, once per picture. The sessions open on first use.
    // `cancelled` is checked between stages; interrupt() also stops the
    // encoder mid-run.
    // `picture` may be a copy already made small (picture::loadSmall) of
    // one of `size`, which the embedding then maps to; the encoder only ever
    // sees a picture inputSide across.
    Error encode(const QImage &picture, Embedding *embedding, const std::atomic_bool *cancelled = nullptr,
                 QSize size = QSize());
    // The quick part, once per press (or set of presses), and a box drawn
    // round the subject when not empty, in the upright picture's pixels: the
    // points may then all be off it, or none.
    Error decode(const Embedding &embedding, const QList<Point> &points, Masks *masks, QRectF box = QRectF());
    // Opens the sessions now rather than on first use: the encoder for the
    // calling thread's priority, and at normal priority the decoder too.
    Error open();
    // Opens the decoder alone, at the calling thread's priority, so it can
    // open on one thread while the encoder opens or runs on another.
    Error openDecoder();
    // Lets go of the encoders' sessions and their memory, until the next
    // encode; one still running finishes first.
    void releaseEncoder();
    // From any thread: stops every running encode and decode.
    void interrupt();

    // onnxruntime's sessions, out of this header so it builds without them.
    struct Sessions;

private:
    std::unique_ptr<Sessions> m_sessions;
};

}  // namespace segment
