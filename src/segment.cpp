#include "segment.h"

#include <QDir>
#include <QFile>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QLoggingCategory>
#include <QMutex>
#include <QSet>
#include <QThread>
#include <QtAlgorithms>
#include <QStandardPaths>
#include <QTransform>
#include <algorithm>
#include <type_traits>
#include <cmath>
#include <cstring>

#ifdef OMALIFT_ONNX
#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>
#endif
#ifdef Q_OS_LINUX
#include <sched.h>
#endif

Q_STATIC_LOGGING_CATEGORY(timing, "omalift", QtInfoMsg)

namespace segment {

int physicalCores(const QString &cpus, const QList<int> &allowed) {
    // A physical core is a set of hardware threads sharing it: the sets each
    // allowed CPU names are the cores this process may run on. Not core_id,
    // which ARM numbers afresh in each cluster, so a phone-style big.LITTLE
    // chip (cores 0-3 in each of two clusters) would count four for eight.
    QSet<QString> cores;
    for (int cpu : allowed) {
        const QString topology = QString("%1/cpu%2/topology/").arg(cpus).arg(cpu);
        QFile siblings(topology + "core_cpus_list");
        if (!siblings.open(QIODevice::ReadOnly)) {
            siblings.setFileName(topology + "thread_siblings_list");
            if (!siblings.open(QIODevice::ReadOnly))
                return int(allowed.size());
        }
        cores.insert(QString::fromLatin1(siblings.readAll().trimmed()));
    }
    return int(cores.size());
}

int availableCores() {
    // The CPUs this process may run on, which a container, taskset or a
    // cgroup's cpuset can make fewer than the machine has.
    QList<int> allowed;
#ifdef Q_OS_LINUX
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu, &set))
                allowed << cpu;
#endif
    if (allowed.isEmpty())
        return QThread::idealThreadCount();
    return std::max(1, physicalCores("/sys/devices/system/cpu", allowed));
}

namespace {

// ImageNet's, which the encoder was trained on.
constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
constexpr float spread[3] = {0.229f, 0.224f, 0.225f};

// Where each output column (or row) reads from: the two source pixels either
// side of its centre and how far it is towards the second, clamped at the
// edges, as OpenCV's INTER_LINEAR does.
struct Taps {
    std::vector<int> first;
    std::vector<float> weight;
};

Taps taps(int from, int to) {
    Taps t;
    t.first.resize(to);
    t.weight.resize(to);
    const double scale = double(from) / to;
    for (int i = 0; i < to; ++i) {
        const double position = (i + 0.5) * scale - 0.5;
        int index = int(std::floor(position));
        float fraction = float(position - index);
        if (index < 0) {
            index = 0;
            fraction = 0;
        }
        if (index >= from - 1) {
            index = from - 1;
            fraction = 0;
        }
        t.first[i] = index;
        t.weight[i] = fraction;
    }
    return t;
}

// Resizes row by row, handing each finished row to `row`, so a picture-sized
// result never has to be held as floats.
template <typename Row>
void resample(const float *source, QSize from, QSize to, Row row) {
    const Taps across = taps(from.width(), to.width());
    const Taps down = taps(from.height(), to.height());
    // Each source row resized across once, the two a target row needs kept.
    std::vector<float> upper(to.width()), lower(to.width()), out(to.width());
    int upperRow = -1, lowerRow = -1;
    auto stretch = [&](int y, std::vector<float> &into) {
        const float *line = source + size_t(y) * from.width();
        for (int x = 0; x < to.width(); ++x) {
            const int i = across.first[x];
            const float w = across.weight[x];
            into[x] = w > 0 ? line[i] + (line[i + 1] - line[i]) * w : line[i];
        }
    };
    for (int y = 0; y < to.height(); ++y) {
        const int a = down.first[y];
        const int b = std::min(a + 1, from.height() - 1);
        if (upperRow != a) {
            if (lowerRow == a) {
                std::swap(upper, lower);
                upperRow = a;
            } else {
                stretch(a, upper);
                upperRow = a;
            }
        }
        if (lowerRow != b) {
            stretch(b, lower);
            lowerRow = b;
        }
        const float w = down.weight[y];
        for (int x = 0; x < to.width(); ++x)
            out[x] = upper[x] + (lower[x] - upper[x]) * w;
        row(y, out.data());
    }
}

// One box pass of `radius` along each row (step 1) or each column (step
// the row's length) of `values`, clamped at the ends.
template <typename T, typename Sum>
void boxPass(T *values, int count, int lines, size_t step, size_t stride, int radius) {
    std::vector<T> line(count);
    const Sum width = 2 * radius + 1;
    for (int l = 0; l < lines; ++l) {
        T *first = values + size_t(l) * stride;
        for (int i = 0; i < count; ++i)
            line[i] = first[size_t(i) * step];
        auto at = [&](int i) { return Sum(line[std::clamp(i, 0, count - 1)]); };
        Sum sum = 0;
        for (int i = -radius; i <= radius; ++i)
            sum += at(i);
        for (int i = 0; i < count; ++i) {
            if constexpr (std::is_floating_point_v<T>)
                first[size_t(i) * step] = T(sum / width);
            else
                first[size_t(i) * step] = T((sum + width / 2) / width);
            sum += at(i + radius + 1) - at(i - radius);
        }
    }
}

// Two box passes of `radius` each way, about a Gaussian of 0.8 radius,
// over `area` only (and its margin): where the mask has an edge, and
// nowhere else is touched.
void feather(QImage &mask, QRect area, int radius) {
    area = area.adjusted(-2 * radius, -2 * radius, 2 * radius, 2 * radius) & mask.rect();
    if (area.isEmpty())
        return;
    uchar *first = mask.scanLine(area.top()) + area.left();
    const size_t stride = size_t(mask.bytesPerLine());
    for (int pass = 0; pass < 2; ++pass) {
        boxPass<uchar, int>(first, area.width(), area.height(), 1, stride, radius);
        boxPass<uchar, int>(first, area.height(), area.width(), stride, 1, radius);
    }
}

}  // namespace

void smoothEdge(std::vector<float> &grid, QSize size) {
    // Three passes of two, about a Gaussian of 2.4 cells: the decoder's
    // 256 grid is four of these cells a step, and its staircase goes.
    for (int pass = 0; pass < 3; ++pass) {
        boxPass<float, float>(grid.data(), size.width(), size.height(), 1, size_t(size.width()), 2);
        boxPass<float, float>(grid.data(), size.height(), size.width(), size_t(size.width()), 1, 2);
    }
}

namespace {

double distanceToLine(QPointF p, QPointF a, QPointF b) {
    const QPointF d = b - a;
    const double length = std::hypot(d.x(), d.y());
    if (length == 0)
        return std::hypot(p.x() - a.x(), p.y() - a.y());
    return std::abs(d.x() * (a.y() - p.y()) - d.y() * (a.x() - p.x())) / length;
}

// Douglas-Peucker over a closed loop: the points that stay within
// `tolerance` of the line between their neighbours go.
QPolygonF simplify(const QPolygonF &loop, double tolerance) {
    const int n = loop.size();
    if (n < 8)
        return loop;
    int far = 0;
    double farthest = -1;
    for (int i = 1; i < n; ++i) {
        const QPointF d = loop[i] - loop[0];
        const double distance = d.x() * d.x() + d.y() * d.y();
        if (distance > farthest) {
            farthest = distance;
            far = i;
        }
    }
    std::vector<bool> keep(n + 1, false);
    keep[0] = keep[far] = keep[n] = true;
    std::vector<std::pair<int, int>> spans{{0, far}, {far, n}};
    while (!spans.empty()) {
        const auto [from, to] = spans.back();
        spans.pop_back();
        int worst = -1;
        double most = tolerance;
        for (int i = from + 1; i < to; ++i) {
            const double distance = distanceToLine(loop[i % n], loop[from], loop[to % n]);
            if (distance > most) {
                most = distance;
                worst = i;
            }
        }
        if (worst < 0)
            continue;
        keep[worst] = true;
        spans.push_back({from, worst});
        spans.push_back({worst, to});
    }
    QPolygonF kept;
    for (int i = 0; i < n; ++i)
        if (keep[i])
            kept << loop[i];
    return kept;
}

// Chaikin's corner cutting, once round a closed loop: each corner becomes two
// points a quarter of the way along its edges, but never more than half a
// pixel from it, so a staircase's steps round off and a box keeps its corners.
QPolygonF rounded(const QPolygonF &loop) {
    const int n = loop.size();
    if (n < 3)
        return loop;
    QPolygonF out;
    out.reserve(2 * n);
    for (int i = 0; i < n; ++i) {
        const QPointF a = loop[i], b = loop[(i + 1) % n];
        const double length = std::hypot(b.x() - a.x(), b.y() - a.y());
        const double cut = std::min(0.25, 0.5 / std::max(length, 1e-9));
        out << a + (b - a) * cut << b + (a - b) * cut;
    }
    return out;
}

double signedArea(const QPolygonF &loop) {
    double sum = 0;
    for (int i = 0; i < loop.size(); ++i) {
        const QPointF a = loop[i], b = loop[(i + 1) % loop.size()];
        sum += a.x() * b.y() - b.x() * a.y();
    }
    return sum / 2;
}

}  // namespace

QList<QPolygonF> trace(const std::vector<float> &grid, QSize size) {
    QList<QPolygonF> loops;
    const int w = size.width(), h = size.height();
    if (w <= 0 || h <= 0 || grid.size() != size_t(w) * h)
        return loops;
    auto in = [&](int x, int y) { return x >= 0 && y >= 0 && x < w && y < h && grid[size_t(y) * w + x] > 0; };
    // Every edge between a pixel in and one out, as a step from one corner
    // of the grid to the next with what's in on its right: right, down, left
    // and up are bits 0 to 3 of the corner it leaves.
    const int stride = w + 1;
    const int dx[4] = {1, 0, -1, 0}, dy[4] = {0, 1, 0, -1};
    std::vector<quint8> steps(size_t(stride) * (h + 1), 0);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (!in(x, y))
                continue;
            if (!in(x, y - 1))
                steps[size_t(y) * stride + x] |= 1;
            if (!in(x + 1, y))
                steps[size_t(y) * stride + x + 1] |= 2;
            if (!in(x, y + 1))
                steps[size_t(y + 1) * stride + x + 1] |= 4;
            if (!in(x - 1, y))
                steps[size_t(y + 1) * stride + x] |= 8;
        }
    const double smallest = std::max(1, w * h / 1000);
    for (size_t start = 0; start < steps.size(); ++start) {
        while (steps[start]) {
            const int first = qCountTrailingZeroBits(unsigned(steps[start]));
            size_t at = start;
            int d = first;
            QPolygonF loop;
            for (;;) {
                steps[at] &= quint8(~(1 << d));
                loop << QPointF(int(at % stride) + 0.5 * dx[d], int(at / stride) + 0.5 * dy[d]);
                at = size_t(qint64(at) + dx[d] + qint64(dy[d]) * stride);
                // Where two pixels touch only at a corner, turning left keeps
                // them one, as the specks are counted eight ways.
                const int bits = steps[at] | (at == start ? 1 << first : 0);
                const int left = (d + 3) % 4, right = (d + 1) % 4;
                const int next = bits & (1 << left) ? left : bits & (1 << d) ? d : bits & (1 << right) ? right : -1;
                if (next < 0 || (at == start && next == first))
                    break;
                d = next;
            }
            const double area = signedArea(loop);
            if (area < 0 && -area < smallest)
                continue;
            loops << rounded(rounded(simplify(loop, 0.3)));
        }
    }
    return loops;
}

bool supported() {
#ifdef OMALIFT_ONNX
    return true;
#else
    return false;
#endif
}

#ifdef OMALIFT_ONNX
namespace {

// onnxruntime is loaded when first needed, not linked: Arch versions its
// symbols by release (VERS_1.32.0), so a binary linked to one release won't
// start with the next. Only OrtGetApiBase is looked up, by name alone; the
// API it gives is numbered, and any release from the headers' on gives it.
// Loaded once, and never let go.
Error loadRuntime() {
    const auto unusable = [](const QString &why) {
        return Error{Problem::Unsupported, "onnxruntime can't be loaded, so omalift can't lift subjects out of pictures: "
                                               + why};
    };
    void *library = dlopen("libonnxruntime.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library)
        return unusable(QString::fromLocal8Bit(dlerror()).simplified() + '.');
    using GetApiBase = const OrtApiBase *(*)();
    const auto getApiBase = reinterpret_cast<GetApiBase>(dlsym(library, "OrtGetApiBase"));
    const OrtApiBase *base = getApiBase ? getApiBase() : nullptr;
    if (!base)
        return unusable("libonnxruntime.so.1 isn't onnxruntime: it has no OrtGetApiBase.");
    const QString version = QString::fromUtf8(base->GetVersionString ? base->GetVersionString() : "");
    // Asked of an older release, GetApi prints its own complaint; a release's
    // minor number is its API's, so an older one is told apart first.
    const QStringList parts = version.split('.');
    bool numbered = false;
    const int minor = parts.size() > 1 && parts[0] == "1" ? parts[1].toInt(&numbered) : 0;
    const OrtApi *api = numbered && minor < ORT_API_VERSION ? nullptr : base->GetApi(ORT_API_VERSION);
    if (!api)
        return unusable(QString("it is %1, older than the 1.%2 this omalift was built for.")
                            .arg(version.isEmpty() ? "an unknown release" : version)
                            .arg(ORT_API_VERSION));
    Ort::InitApi(api);
    return {};
}

}  // namespace
#endif

Error runtime() {
#ifdef OMALIFT_ONNX
    static const Error loaded = loadRuntime();
    return loaded;
#else
    return {Problem::Unsupported, "This omalift was built without onnxruntime, so it can't lift subjects out of pictures."};
#endif
}

QString modelPath() {
    // Omalift's own folder under $XDG_DATA_HOME first, then under each of
    // $XDG_DATA_DIRS, with their defaults when unset (the XDG order, as Qt
    // keeps it); then Omaview's, in the same order, so a model installed
    // for Omaview serves both.
    for (const char *folder : {modelDirectory, omaviewModelDirectory})
        for (const QString &root : QStandardPaths::standardLocations(QStandardPaths::GenericDataLocation)) {
            const QDir directory(root + '/' + folder);
            if (QFileInfo(directory.filePath(encoderFile)).isFile() && QFileInfo(directory.filePath(decoderFile)).isFile())
                return directory.absolutePath();
        }
    return {};
}

namespace {

// Whether a model file could be one: the size of a network, not a stub or
// an error page saved under its name, and opening as an ONNX model's
// protobuf does, with its IR version (field 1, a varint). Cheap: one short
// read, so it is asked before every run and by --check.
QString implausible(const QString &path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return QString("%1 can't be read: %2").arg(path, file.errorString());
    if (file.size() < 1024 * 1024)
        return QString("%1 is too small to be the model (%2 bytes)").arg(path).arg(file.size());
    char first = 0;
    if (!file.getChar(&first) || first != 0x08)
        return QString("%1 isn't an ONNX model").arg(path);
    return {};
}

}  // namespace

Error available() {
    if (const Error error = runtime())
        return error;
    const QString folder = modelPath();
    if (folder.isEmpty())
        return {Problem::NoModel,
                QString("The MobileSAM model isn't installed: %1 and %2 belong in ~/.local/share/%3/, "
                        "or /usr/share/%3/ from a package (%3 or %4 under any XDG data directory).")
                    .arg(encoderFile, decoderFile, modelDirectory, omaviewModelDirectory)};
    for (const char *file : {encoderFile, decoderFile})
        if (const QString why = implausible(QDir(folder).filePath(file)); !why.isEmpty())
            return {Problem::NoModel, QString("The MobileSAM model is damaged: %1. Install it again.").arg(why)};
    return {};
}

Geometry Geometry::of(QSize picture) {
    Geometry g;
    if (picture.isEmpty())
        return g;
    g.picture = picture;
    g.scale = double(inputSide) / std::max(picture.width(), picture.height());
    g.scaled = QSize(std::clamp(qRound(picture.width() * g.scale), 1, inputSide),
                     std::clamp(qRound(picture.height() * g.scale), 1, inputSide));
    return g;
}

QPointF Geometry::toModel(QPointF point) const { return point * scale; }

bool Geometry::contains(QPointF point) const {
    return std::isfinite(point.x()) && std::isfinite(point.y()) && point.x() >= 0 && point.y() >= 0
           && point.x() < picture.width() && point.y() < picture.height();
}

std::vector<float> encoderInput(const QImage &picture, const Geometry &geometry) {
    const size_t plane = size_t(inputSide) * inputSide;
    // Zero after normalizing, so the padding is the mean colour, as in training.
    std::vector<float> input(3 * plane, 0.0f);
    // Qt's smooth downscale averages what it shrinks, as the PIL resize in
    // SAM's own preprocessing does, where a plain bilinear one aliases.
    const QImage small = picture
                             .scaled(geometry.scaled, Qt::IgnoreAspectRatio, Qt::SmoothTransformation)
                             .convertToFormat(QImage::Format_RGB888);
    for (int y = 0; y < small.height(); ++y) {
        const uchar *line = small.constScanLine(y);
        for (int x = 0; x < small.width(); ++x)
            for (int c = 0; c < 3; ++c)
                input[c * plane + size_t(y) * inputSide + x] = (line[3 * x + c] / 255.0f - mean[c]) / spread[c];
    }
    return input;
}

namespace {
// How much of a mask must lie inside the box drawn round it to be what was
// boxed: see README.md for the boxes it was set from.
constexpr double boxedShare = 0.9;
}  // namespace

Confidence measure(const Masks &masks, int candidate) {
    Confidence c;
    if (!masks.valid() || candidate < 0 || candidate > 2)
        return c;
    c.score = masks.scores[size_t(candidate)];
    const float *grid = masks.logits.data() + size_t(candidate) * maskSide * maskSide;
    // The picture's part of the grid: the encoder's square holds it at the
    // top left, a quarter of its size here (whole cells only, so the edge
    // row is the picture's, not half padding).
    const int w = std::clamp(masks.geometry.scaled.width() / 4, 1, maskSide);
    const int h = std::clamp(masks.geometry.scaled.height() / 4, 1, maskSide);
    qint64 in = 0, loose = 0, tight = 0, edge = 0, edgeIn = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float v = grid[y * maskSide + x];
            in += v > 0;
            loose += v > -1;
            tight += v > 1;
            if (x == 0 || y == 0 || x == w - 1 || y == h - 1) {
                ++edge;
                edgeIn += v > 0;
            }
        }
    // The box, in whole cells of the grid, standing in for the picture.
    int x0 = 0, y0 = 0, x1 = w - 1, y1 = h - 1;
    const bool boxed = !masks.box.isEmpty();
    if (boxed) {
        const QRectF cells(masks.geometry.toModel(masks.box.topLeft()) / 4, masks.geometry.toModel(masks.box.bottomRight()) / 4);
        x0 = std::clamp(int(std::floor(cells.left())), 0, w - 1);
        y0 = std::clamp(int(std::floor(cells.top())), 0, h - 1);
        x1 = std::clamp(int(std::ceil(cells.right())) - 1, x0, w - 1);
        y1 = std::clamp(int(std::ceil(cells.bottom())) - 1, y0, h - 1);
        qint64 inBox = 0;
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
                inBox += grid[y * maskSide + x] > 0;
        c.area = double(inBox) / (qint64(x1 - x0 + 1) * (y1 - y0 + 1));
        c.boxed = in ? double(inBox) / in : 0;
        c.inBox = true;
    } else {
        c.area = double(in) / (qint64(w) * h);
    }
    c.border = edge ? double(edgeIn) / edge : 0;
    c.stability = loose ? double(tight) / loose : 0;
    // Its pieces, eight ways round as dropSpecks floods them, each cell
    // labelled with the size of its own.
    std::vector<int> label(size_t(w) * h, -1);
    std::vector<qint64> sizes;
    std::vector<QRect> spans;
    std::vector<int> stack;
    for (int start = 0; start < w * h; ++start) {
        if (label[size_t(start)] >= 0 || grid[(start / w) * maskSide + start % w] <= 0)
            continue;
        const int id = int(sizes.size());
        sizes.push_back(0);
        spans.emplace_back(start % w, start / w, 1, 1);
        stack.assign(1, start);
        label[size_t(start)] = id;
        while (!stack.empty()) {
            const int at = stack.back();
            stack.pop_back();
            ++sizes.back();
            const int x = at % w, y = at / w;
            spans.back() |= QRect(x, y, 1, 1);
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx, ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h || label[size_t(ny * w + nx)] >= 0
                        || grid[ny * maskSide + nx] <= 0)
                        continue;
                    label[size_t(ny * w + nx)] = id;
                    stack.push_back(ny * w + nx);
                }
        }
    }
    const auto biggest = std::max_element(sizes.begin(), sizes.end());
    const qint64 largest = sizes.empty() ? 0 : *biggest;
    c.whole = in ? double(largest) / in : 0;
    // How much of its bounding box the largest piece fills, in whole cells:
    // a rectangle on the grid fills it all, however it falls on the cells.
    if (largest) {
        const QRect span = spans[size_t(biggest - sizes.begin())];
        c.filled = double(largest) / (qint64(span.width()) * span.height());
        const int id = int(biggest - sizes.begin());
        qint64 edge = 0, on = 0;
        for (int y = span.top(); y <= span.bottom(); ++y)
            for (int x = span.left(); x <= span.right(); ++x)
                if (x == span.left() || x == span.right() || y == span.top() || y == span.bottom()) {
                    ++edge;
                    on += label[size_t(y * w + x)] == id;
                }
        c.rim = edge ? double(on) / edge : 0;
    }
    // Where it meets each side, leaving out the specks the cut drops (see
    // dropSpecks): a scatter of them along an edge is no part of the subject.
    const qint64 smallest = std::max<qint64>(1, qint64(w) * h / 1000);
    auto along = [&](int x0, int y0, int dx, int dy, int n) {
        int count = 0;
        for (int i = 0; i < n; ++i) {
            const int id = label[size_t((y0 + i * dy) * w + x0 + i * dx)];
            count += id >= 0 && sizes[size_t(id)] >= smallest;
        }
        return double(count) / n;
    };
    if (boxed) {
        // A rim a twentieth of the box deep along each side, in whole cells.
        const int deepX = std::max(1, qRound(0.05 * (x1 - x0 + 1))), deepY = std::max(1, qRound(0.05 * (y1 - y0 + 1)));
        auto share = [&](int ax, int ay, int bx, int by) {
            qint64 count = 0, on = 0;
            for (int y = ay; y <= by; ++y)
                for (int x = ax; x <= bx; ++x) {
                    const int id = label[size_t(y * w + x)];
                    ++count;
                    on += id >= 0 && sizes[size_t(id)] >= smallest;
                }
            return std::pair{on, count};
        };
        const auto top = share(x0, y0, x1, std::min(y1, y0 + deepY - 1));
        const auto bottom = share(x0, std::max(y0, y1 - deepY + 1), x1, y1);
        const auto left = share(x0, y0, std::min(x1, x0 + deepX - 1), y1);
        const auto right = share(std::max(x0, x1 - deepX + 1), y0, x1, y1);
        const auto part = [](std::pair<qint64, qint64> p) { return p.second ? double(p.first) / p.second : 0.0; };
        c.top = part(top);
        c.bottom = part(bottom);
        c.left = part(left);
        c.right = part(right);
        // The corners are in two sides' rims: counted once each way is
        // close enough for a share.
        const qint64 on = top.first + bottom.first + left.first + right.first;
        const qint64 count = top.second + bottom.second + left.second + right.second;
        c.border = count ? double(on) / count : 0;
        // A region dragged round a subject may cut it off along one side, as
        // a portrait's frame cuts off the sitter: the fullest side doesn't
        // count. Background still fills the rim along the other three (see
        // README.md for the regions this was set from).
        if (masks.framed) {
            std::array<double, 4> sides{part(top), part(bottom), part(left), part(right)};
            std::sort(sides.begin(), sides.end());
            c.border = (sides[0] + sides[1] + sides[2]) / 3;
        }
    } else {
        c.top = along(0, 0, 1, 0, w);
        c.bottom = along(0, h - 1, 1, 0, w);
        c.left = along(0, 0, 0, 1, h);
        c.right = along(w - 1, 0, 0, 1, h);
    }
    // A point on its very edge counts as in: the grid's cells are four of the
    // encoder's pixels, so the press may be a cell off.
    c.held = in > 0;
    for (const QPointF &point : masks.includes) {
        const QPointF at = masks.geometry.toModel(point) / 4;
        const int px = std::clamp(int(at.x()), 0, w - 1), py = std::clamp(int(at.y()), 0, h - 1);
        bool near = false;
        for (int y = std::max(0, py - 1); y <= std::min(h - 1, py + 1); ++y)
            for (int x = std::max(0, px - 1); x <= std::min(w - 1, px + 1); ++x)
                near = near || grid[y * maskSide + x] > 0;
        c.held = c.held && near;
    }
    // Drawn round a subject, a box holds it: what spills well out of it is
    // background running on (boxedShare).
    if (boxed)
        c.held = c.held && c.boxed >= boxedShare;
    return c;
}

bool confident(const Confidence &c) {
    // From presses on photos of subjects, parts of them and background
    // (README.md has the tables). The decoder's own score is no help
    // on its own: sky, floor and wall score as high as a cat. What sets
    // background apart is that it runs off the picture: every press on sky,
    // a floor, a wall or a cliff gave a mask along 0.33 or more of the
    // picture's edge, and no subject or part did (the most, 0.22 of the
    // edge, a cat cut off by the frame). The score floor is the model
    // saying it's unsure, below every subject seen (0.80).
    // Boxed, the rim of a box on sky, grass, snow or water is 0.39 to 0.46
    // filled, a subject's with room round it at most 0.29.
    if (c.score < 0.75f || c.border >= (c.inBox ? 0.35 : 0.3))
        return false;
    // Boxed, a subject may fill most of its box, as a close-up fills a
    // picture, and the frame cuts nothing off: the rim alone tells it from
    // background (README.md has the boxes).
    if (c.area < 0.5 || c.inBox)
        return true;
    // Over half the picture is a close-up, as a portrait is, only when the
    // frame cuts it off along the bottom, perhaps a little way up a side,
    // and never along the top: the girl with the pearl earring (half the
    // picture, along 0.69 of the bottom and 0.09 of the right side) and the
    // Mona Lisa (0.61 of the picture, 0.50 of the bottom, 0.23 of the
    // right). Sky, water, snow, a backdrop or a wall that big reaches the
    // top, or down most of a side, or both.
    return c.bottom >= 0.25 && c.top < 0.05 && std::max(c.left, c.right) < 0.5;
}

bool rectangle(const Confidence &c) {
    // From a screenshot of three windows (a page of pictures, a terminal
    // showing one, a picture viewer): the pictures' rectangles, rounded
    // corners and all, fill 0.97 to 0.99 of their bounding boxes, and the
    // windows, borders and what overlaps them, 0.93 to 0.95; the things in
    // the pictures, sneakers and a cat, 0.57 to 0.89. Of 39 subjects in
    // photos none fills more than 0.75, and of every reading of them and of
    // background, 0.91 at most. A thing that is itself a rectangle face on,
    // a phone or a book, fills as much as a picture does.
    return c.filled >= 0.9;
}

bool backdrop(const Confidence &c) {
    // From a screenshot of three windows (a photo of a cat on snow in a
    // browser, a video editor showing a car, a slide with a statue): the
    // snow round the cat lies along 0.58 to 0.99 of its bounding box's edge,
    // by where it's pressed, and the cat, the car and the statue 0.06 to
    // 0.28. Of 14 photos shown in a window, a press on the subject of each
    // lifted a reading along 0.30 at most (a portrait the picture cuts off
    // lies along its bottom and little of the other sides). A small reading
    // is a few cells of the grid, where most cells are on the edge: under a
    // twentieth of the screen it isn't told apart this way.
    return !rectangle(c) && c.area >= 0.05 && c.rim >= 0.5;
}

int pick(const Masks &masks) {
    if (!masks.valid())
        return -1;
    std::array<Confidence, 3> c;
    for (int k = 0; k < 3; ++k)
        c[size_t(k)] = measure(masks, k);
    // A guess can be what was meant only if the model is near sure of it
    // (the gate's own floor), it holds the press, and it is one thing: the
    // share outside its largest piece no more than a tenth (the Mona Lisa's
    // face with her hands apart is 0.70 and 0.30).
    std::array<bool, 3> clean{};
    double steadiest = 0;
    for (size_t k = 0; k < 3; ++k) {
        clean[k] = c[k].score >= 0.75f && c[k].held && c[k].whole >= 0.9;
        if (clean[k])
            steadiest = std::max(steadiest, c[k].stability);
    }
    // One that drags in pieces of a neighbour has a ragged, soft edge where
    // they hang on: its stability falls well below a guess with a clean edge
    // (the teddy with bits of the kitten, 0.57, against the teddy, 0.87; the
    // bear with spray off the falls, 0.24, against the bear, 0.99). Thin
    // things are unstable in every guess, so this is against the steadiest
    // guess, not a floor: a bicycle's frame is 0.51 and its best rival 0.69.
    for (size_t k = 0; k < 3; ++k)
        clean[k] = clean[k] && c[k].stability >= steadiest - 0.2;
    // How much of one guess lies inside another.
    const QSize grid(std::clamp(masks.geometry.scaled.width() / 4, 1, maskSide),
                     std::clamp(masks.geometry.scaled.height() / 4, 1, maskSide));
    auto inside = [&](int part, int whole) {
        const float *a = masks.logits.data() + size_t(part) * maskSide * maskSide;
        const float *b = masks.logits.data() + size_t(whole) * maskSide * maskSide;
        qint64 in = 0, both = 0;
        for (int y = 0; y < grid.height(); ++y)
            for (int x = 0; x < grid.width(); ++x)
                if (a[y * maskSide + x] > 0) {
                    ++in;
                    both += b[y * maskSide + x] > 0;
                }
        return in ? double(both) / in : 0.0;
    };
    // On a screen, a press on a picture in a page reads as the thing in it,
    // the picture's rectangle, and the window: a whole over a part (below)
    // would take the picture. So a rectangle is passed over when a smaller
    // reading lies inside it that is a subject and no rectangle itself; when
    // every reading is a rectangle, the pick is as anywhere else.
    if (masks.screen) {
        // What lies round a thing in a picture is no subject: a press on
        // the snow is a press on background, as it is in the photo itself.
        for (size_t k = 0; k < 3; ++k)
            clean[k] = clean[k] && !backdrop(c[k]);
        int thing = -1;
        for (int k = 0; k < 3; ++k)
            if (clean[size_t(k)] && !rectangle(c[size_t(k)]) && confident(c[size_t(k)])
                && (thing < 0 || c[size_t(k)].area < c[size_t(thing)].area))
                thing = k;
        for (int k = 0; k < 3; ++k)
            if (thing >= 0 && rectangle(c[size_t(k)]) && c[size_t(k)].area > c[size_t(thing)].area
                && inside(thing, k) >= 0.9)
                clean[size_t(k)] = false;
    }
    int chosen = -1;
    for (int k = 0; k < 3; ++k)
        if (clean[size_t(k)] && (chosen < 0 || c[size_t(k)].score > c[size_t(chosen)].score))
            chosen = k;
    if (chosen < 0)
        return -1;
    // A whole over a part: when a larger clean guess holds the one the model
    // scored highest and scores nearly as well, the press was on a part of
    // it, and what's lifted is the whole, as on an iPhone: a Beatle's jacket
    // (0.98) or the whole Beatle (0.97), a woman's face (0.98) or the woman
    // (0.96). Larger means at least half again (the bear and the bear with
    // the salmon in its mouth differ by a twentieth: that's the same thing),
    // and at most ten times: past that it's something else the part is on
    // or beside, as the salmon is to the bear holding it (23 times) and a
    // name tag to the cat (83 times). Nearly as well is within 0.03: a cat
    // with the laptop it sits on is 0.055 below the cat, a kitten with the
    // teddy beside it 0.12 below the kitten.
    const Confidence part = c[size_t(chosen)];
    int whole = chosen;
    for (int k = 0; k < 3; ++k) {
        const Confidence &o = c[size_t(k)];
        if (clean[size_t(k)] && o.area >= 1.5 * part.area && o.area <= 10 * part.area
            && o.score >= part.score - 0.03f && o.area > c[size_t(whole)].area && confident(o)
            && inside(chosen, k) >= 0.9)
            whole = k;
    }
    return whole;
}

bool lifts(const Masks &masks, int candidate) {
    // The model's own first choice counts too: a press on background most
    // often scores the background highest, and a clean bit of it beside
    // (a patch of grass off the edge of a lawn) is no subject either.
    if (candidate < 0)
        return false;
    const Confidence picked = measure(masks, candidate), first = measure(masks, masks.best());
    if (masks.screen && (backdrop(picked) || backdrop(first)))
        return false;
    return confident(picked) && confident(first);
}

Decision decide(const Masks &masks, int chosen, int points, bool boxed, bool pointed) {
    Decision d;
    d.picked = chosen < 0 && (boxed || points == 1);
    d.gated = d.picked || !pointed;
    d.reading = d.picked ? pick(masks) : chosen;
    d.lifts = d.gated ? lifts(masks, d.reading)
                      : points != 1 || confident(measure(masks, d.reading < 0 ? masks.best() : d.reading));
    return d;
}

namespace {

QString percent(double share) { return QString::number(qRound(share * 100)) + "%"; }

// Why a reading isn't a subject to lift, by the first of confident()'s
// rules it fails, or nothing when it is one.
QString notConfident(const Confidence &c) {
    if (c.score < 0.75f)
        return QString("the model isn't sure of it (score %1, under 0.75)").arg(c.score, 0, 'f', 2);
    if (c.border >= (c.inBox ? 0.35 : 0.3))
        return c.inBox ? QString("it fills %1 of the rim just inside the box, as background does (a subject, "
                                 "under 35%)").arg(percent(c.border))
                       : QString("it runs along %1 of the picture's edge, as background does (a subject, under "
                                 "30%)").arg(percent(c.border));
    if (!confident(c))
        return QString("it covers %1 of the picture and reaches its top or most of a side, as background does")
            .arg(percent(c.area));
    return {};
}

// Why no reading can be what was meant at all (pick()'s first rules), from
// the one the model scores highest.
QString unclean(const Confidence &c, bool pointed) {
    if (c.score < 0.75f)
        return QString("the model isn't sure of any reading (the best scores %1, under 0.75)").arg(c.score, 0, 'f', 2);
    if (c.inBox && c.boxed < 0.9)
        return QString("what it reads spills out of the box (%1 of it inside, under 90%)").arg(percent(c.boxed));
    if (!c.held)
        return pointed ? QString("no reading holds the point") : QString("no reading lies in the box");
    if (c.whole < 0.9)
        return QString("what it reads is in pieces (%1 in the largest, under 90%)").arg(percent(c.whole));
    return QString("what it reads has a ragged edge");
}

}  // namespace

QString refusal(const Masks &masks, const Decision &decision, bool pointed) {
    if (masks.screen && decision.gated) {
        const Confidence first = measure(masks, masks.best());
        if (backdrop(first) || (decision.reading >= 0 && backdrop(measure(masks, decision.reading))))
            return QString("it lies along %1 of its own bounding box's edge, as what is round a thing in a picture "
                           "does (a subject, under 50%)").arg(percent(first.rim));
    }
    if (decision.picked && decision.reading < 0)
        return unclean(measure(masks, masks.best()), pointed);
    if (const QString why = notConfident(measure(masks, decision.reading < 0 ? masks.best() : decision.reading));
        !why.isEmpty())
        return why;
    if (const QString why = notConfident(measure(masks, masks.best())); !why.isEmpty())
        return "the model's own first reading isn't a subject: " + why;
    return QString("the model found no subject there");
}

bool scrapOfText(const QImage &picture, QRect bounds) {
    bounds &= picture.rect();
    if (bounds.isEmpty() || bounds.height() * 24 > picture.height())
        return false;
    const QImage gray = picture.copy(bounds).convertToFormat(QImage::Format_Grayscale8);
    const int w = gray.width(), h = gray.height();
    if (w < 2 || h < 2)
        return false;
    // The ground: the commonest shade along the region's own edge.
    std::array<int, 256> counts{};
    for (int x = 0; x < w; ++x) {
        ++counts[gray.constScanLine(0)[x]];
        ++counts[gray.constScanLine(h - 1)[x]];
    }
    for (int y = 1; y < h - 1; ++y) {
        ++counts[gray.constScanLine(y)[0]];
        ++counts[gray.constScanLine(y)[w - 1]];
    }
    const int ground = int(std::max_element(counts.begin(), counts.end()) - counts.begin());
    // Even: most of the edge within a few shades of it, as a page or a bar
    // is and a photo's ground is not.
    int near = 0;
    for (int v = std::max(0, ground - 6); v <= std::min(255, ground + 6); ++v)
        near += counts[size_t(v)];
    if (near * 2 < 2 * (w + h) - 4)
        return false;
    // The marks: what stands well off the ground, half as far as the
    // furthest does and at least an eighth of the way.
    int furthest = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            furthest = std::max(furthest, std::abs(gray.constScanLine(y)[x] - ground));
    const int threshold = std::max(32, furthest / 2);
    std::vector<int> label(size_t(w) * h, -1);
    struct Mark { int top, bottom, left, right; };
    std::vector<Mark> marks;
    std::vector<int> stack;
    for (int start = 0; start < w * h; ++start) {
        if (label[size_t(start)] >= 0 || std::abs(gray.constScanLine(start / w)[start % w] - ground) < threshold)
            continue;
        Mark mark{start / w, start / w, start % w, start % w};
        const int id = int(marks.size());
        label[size_t(start)] = id;
        stack.assign(1, start);
        while (!stack.empty()) {
            const int at = stack.back();
            stack.pop_back();
            const int x = at % w, y = at / w;
            mark = {std::min(mark.top, y), std::max(mark.bottom, y), std::min(mark.left, x), std::max(mark.right, x)};
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx, ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h || label[size_t(ny * w + nx)] >= 0
                        || std::abs(gray.constScanLine(ny)[nx] - ground) < threshold)
                        continue;
                    label[size_t(ny * w + nx)] = id;
                    stack.push_back(ny * w + nx);
                }
        }
        marks.push_back(mark);
    }
    // Letters: marks at least a quarter of the region tall (not a dot or a
    // comma), side by side, each sharing most of its height with the next.
    std::vector<Mark> letters;
    for (const Mark &mark : marks)
        if ((mark.bottom - mark.top + 1) * 4 >= h)
            letters.push_back(mark);
    std::sort(letters.begin(), letters.end(), [](const Mark &a, const Mark &b) { return a.left < b.left; });
    int row = letters.empty() ? 0 : 1;
    for (size_t i = 1; i < letters.size(); ++i) {
        const Mark &a = letters[i - 1], &b = letters[i];
        const int shared = std::min(a.bottom, b.bottom) - std::max(a.top, b.top) + 1;
        const int shorter = std::min(a.bottom - a.top, b.bottom - b.top) + 1;
        if (b.left > a.right && shared * 2 >= shorter)
            ++row;
    }
    return row >= 2;
}

QRectF framedBox(QSize picture, double inset) {
    return QRectF(picture.width() * inset, picture.height() * inset, picture.width() * (1 - 2 * inset),
                  picture.height() * (1 - 2 * inset));
}

int Masks::best() const { return int(std::max_element(scores.begin(), scores.end()) - scores.begin()); }

int dropSpecks(std::vector<float> &logits, QSize size, const QList<QPointF> &keep) {
    const int w = size.width(), h = size.height();
    if (logits.size() != size_t(w) * h || w <= 0 || h <= 0)
        return 0;
    // A thousandth of the picture: about 32 pixels square of the encoder's 1024.
    const int smallest = std::max(1, w * h / 1000);
    std::vector<int> label(logits.size(), -1);
    std::vector<int> stack;
    std::vector<int> pixels;
    int dropped = 0;
    for (int start = 0; start < w * h; ++start) {
        if (logits[start] <= 0 || label[start] >= 0)
            continue;
        // Flood the island, eight ways as OpenCV's connected components do.
        pixels.clear();
        stack.assign(1, start);
        label[start] = start;
        bool held = false;
        while (!stack.empty()) {
            const int at = stack.back();
            stack.pop_back();
            pixels.push_back(at);
            const int x = at % w, y = at / w;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx, ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h)
                        continue;
                    const int next = ny * w + nx;
                    if (logits[next] > 0 && label[next] < 0) {
                        label[next] = start;
                        stack.push_back(next);
                    }
                }
        }
        if (int(pixels.size()) >= smallest)
            continue;
        for (const QPointF &point : keep) {
            const int x = std::clamp(int(point.x()), 0, w - 1), y = std::clamp(int(point.y()), 0, h - 1);
            held = held || label[y * w + x] == start;
        }
        if (held)
            continue;
        // Its neighbours are all at or below zero already, so any negative
        // value keeps the upscaled edge of what stays where it was.
        for (int at : pixels)
            logits[at] = -1.0f;
        ++dropped;
    }
    return dropped;
}

std::vector<float> resize(const float *source, QSize from, QSize to) {
    std::vector<float> out(size_t(to.width()) * to.height());
    resample(source, from, to, [&](int y, const float *row) {
        std::memcpy(out.data() + size_t(y) * to.width(), row, sizeof(float) * to.width());
    });
    return out;
}

QImage alpha(const Masks &masks, int candidate, QList<QPolygonF> *outline) {
    Cut made = cut(masks, candidate);
    if (outline)
        *outline = made.outline;
    return alpha(made);
}

Cut cut(const Masks &masks, int candidate) {
    if (!masks.valid() || candidate < 0 || candidate > 2)
        return {};
    const Geometry &g = masks.geometry;
    const std::vector<float> square = resize(masks.logits.data() + size_t(candidate) * maskSide * maskSide,
                                             QSize(maskSide, maskSide), QSize(inputSide, inputSide));
    // Only where the picture sat; the rest of the square was padding.
    std::vector<float> placed(size_t(g.scaled.width()) * g.scaled.height());
    for (int y = 0; y < g.scaled.height(); ++y)
        std::memcpy(placed.data() + size_t(y) * g.scaled.width(), square.data() + size_t(y) * inputSide,
                    sizeof(float) * g.scaled.width());
    QList<QPointF> keep;
    for (const QPointF &point : masks.includes)
        keep << g.toModel(point);
    dropSpecks(placed, g.scaled, keep);
    smoothEdge(placed, g.scaled);
    Cut made;
    made.geometry = g;
    // The grid's corners are the picture's at its own scale.
    const QTransform toPicture = QTransform::fromScale(double(g.picture.width()) / g.scaled.width(),
                                                       double(g.picture.height()) / g.scaled.height());
    for (const QPolygonF &loop : trace(placed, g.scaled))
        made.outline << toPicture.map(loop);
    made.small = QImage(g.scaled, QImage::Format_Alpha8);
    if (!made.small.isNull())
        for (int y = 0; y < g.scaled.height(); ++y) {
            uchar *line = made.small.scanLine(y);
            const float *row = placed.data() + size_t(y) * g.scaled.width();
            for (int x = 0; x < g.scaled.width(); ++x)
                line[x] = row[x] > 0 ? 255 : 0;
        }
    made.grid = std::move(placed);
    return made;
}

QImage alpha(const Cut &made) {
    const Geometry &g = made.geometry;
    if (made.grid.empty() || g.picture.isEmpty())
        return {};
    const std::vector<float> &placed = made.grid;
    QImage mask(g.picture, QImage::Format_Alpha8);
    if (mask.isNull())
        return {};
    int top = -1, bottom = -1, left = g.picture.width(), right = -1;
    resample(placed.data(), g.scaled, g.picture, [&](int y, const float *row) {
        uchar *line = mask.scanLine(y);
        for (int x = 0; x < g.picture.width(); ++x) {
            const bool in = row[x] > 0;
            line[x] = in ? 255 : 0;
            if (in) {
                left = std::min(left, x);
                right = std::max(right, x);
                if (top < 0)
                    top = y;
                bottom = y;
            }
        }
    });
    if (top >= 0) {
        // Softened over about a third of a grid cell in the picture,
        // so a large photo's edge is as soft as a small one's.
        const int radius = std::max(1, int(std::lround(double(g.picture.width()) / g.scaled.width() / 3)));
        feather(mask, QRect(QPoint(left, top), QPoint(right, bottom)), radius);
    }
    return mask;
}

QRect bounds(const QImage &alpha) {
    int top = -1, bottom = -1, left = alpha.width(), right = -1;
    for (int y = 0; y < alpha.height(); ++y) {
        const uchar *line = alpha.constScanLine(y);
        int x = 0;
        while (x < alpha.width() && !line[x])
            ++x;
        if (x == alpha.width())
            continue;
        int last = alpha.width() - 1;
        while (!line[last])
            --last;
        left = std::min(left, x);
        right = std::max(right, last);
        if (top < 0)
            top = y;
        bottom = y;
    }
    return top < 0 ? QRect() : QRect(QPoint(left, top), QPoint(right, bottom));
}

QImage cutout(const QImage &picture, const QImage &alpha, QRect crop) {
    if (picture.isNull() || alpha.size() != picture.size())
        return {};
    crop = crop.isEmpty() ? picture.rect() : crop & picture.rect();
    if (crop.isEmpty())
        return {};
    QImage out = picture.copy(crop).convertToFormat(QImage::Format_ARGB32);
    for (int y = 0; y < out.height(); ++y) {
        QRgb *line = reinterpret_cast<QRgb *>(out.scanLine(y));
        const uchar *mask = alpha.constScanLine(crop.top() + y) + crop.left();
        for (int x = 0; x < out.width(); ++x) {
            // A picture that was see-through already stays so.
            const int a = (qAlpha(line[x]) * mask[x] + 127) / 255;
            line[x] = qRgba(qRed(line[x]), qGreen(line[x]), qBlue(line[x]), a);
        }
    }
    return out;
}

#ifdef OMALIFT_ONNX

// A run interrupt() can stop.
struct Running {
    Ort::RunOptions options;
    bool stopped = false;
};

struct Segmenter::Sessions {
    // Made with the first session (under slotLock), so a window that never
    // lifts never sets up onnxruntime.
    std::unique_ptr<Ort::Env> env;
    // A session's threads are made by the thread that opens it, and take its
    // priority; idle, they can never leave it (see background()). So there
    // is an encoder for each: one opened by a reading ahead, at idle
    // priority, and one for a press. The decoder only ever opens at normal
    // priority. Each is held by whatever runs it, so letting go of one
    // never pulls it from under a run.
    QMutex slotLock;
    std::shared_ptr<Ort::Session> encoders[2];
    std::shared_ptr<Ort::Session> decoder;
    // The runs interrupt() stops, under the lock so it can't stop one that
    // has already ended.
    QMutex lock;
    QList<Running *> running;
};

namespace {

// The threads the model runs on, for a machine with `cores` physical cores:
// every core on two, where leaving one free would halve the model's speed
// and the window still gets its share; one left for the window from four
// up; at most eight, past which the encoder hardly gains.
int threadsFor(int cores) { return std::clamp(cores <= 2 ? cores : cores - 1, 1, 8); }

Ort::SessionOptions options() {
    Ort::SessionOptions options;
    static const int threads = threadsFor(availableCores());
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // The arena keeps the encoder's largest intermediate tensors allocated
    // between runs; without it they go back after each picture.
    options.DisableCpuMemArena();
    return options;
}

// Opens a session and checks it has the inputs this code feeds it, so a
// different model in the folder says so rather than failing obscurely.
Error open(Ort::Env &env, const QString &file, const QStringList &inputs, std::shared_ptr<Ort::Session> *session) {
    try {
        auto opened = std::make_shared<Ort::Session>(env, QFile::encodeName(file).constData(), options());
        Ort::AllocatorWithDefaultOptions allocator;
        QStringList has;
        for (size_t i = 0; i < opened->GetInputCount(); ++i)
            has << QString::fromUtf8(opened->GetInputNameAllocated(i, allocator).get());
        for (const QString &input : inputs)
            if (!has.contains(input))
                return {Problem::Failed, QString("%1 isn't MobileSAM's: it has no input %2.").arg(file, input)};
        *session = std::move(opened);
        return {};
    } catch (const Ort::Exception &e) {
        return {Problem::Failed, QString("Could not load %1: %2").arg(file, QString::fromUtf8(e.what()))};
    }
}

bool isCancelled(const std::atomic_bool *cancelled) { return cancelled && *cancelled; }

const Error cancelledError{Problem::Cancelled, "Cancelled."};

// Whether the calling thread runs at idle priority (SCHED_IDLE), as a
// reading ahead of any press does.
bool background() {
#ifdef Q_OS_LINUX
    return sched_getscheduler(0) == SCHED_IDLE;
#else
    return false;
#endif
}

const QStringList encoderInputs{"pixel_values"};
const QStringList decoderInputs{"image_embeddings", "image_positional_embeddings", "input_points", "input_labels"};

// The session in `slot`, opened now if it isn't: outside the lock, so a
// slow open at idle priority never holds up a press.
Error session(Segmenter::Sessions &s, std::shared_ptr<Ort::Session> &slot, const char *file, const QStringList &inputs,
              std::shared_ptr<Ort::Session> *session) {
    {
        QMutexLocker locker(&s.slotLock);
        *session = slot;
    }
    if (*session)
        return {};
    QElapsedTimer clock;
    clock.start();
    Ort::Env *env = nullptr;
    {
        QMutexLocker locker(&s.slotLock);
        try {
            if (!s.env)
                s.env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "omalift");
        } catch (const Ort::Exception &e) {
            return {Problem::Failed, "onnxruntime failed to start: " + QString::fromUtf8(e.what())};
        }
        env = s.env.get();
    }
    if (const Error error = open(*env, QDir(modelPath()).filePath(file), inputs, session))
        return error;
    qCDebug(timing, "%s opened in %lld ms", file, clock.elapsed());
    QMutexLocker locker(&s.slotLock);
    if (slot)
        *session = slot;
    else
        slot = *session;
    return {};
}

// One run of a session that interrupt() can stop. Empty results when it was
// stopped, or cancelled before it began; throws what onnxruntime throws.
std::vector<Ort::Value> runStoppably(Segmenter::Sessions &s, Ort::Session &session, const char *const *inputNames,
                                     const Ort::Value *inputs, size_t inputCount, const char *const *outputNames,
                                     size_t outputCount, const std::atomic_bool *cancelled) {
    Running run;
    {
        // Cancelled before interrupt() could see this run: don't start it.
        QMutexLocker locker(&s.lock);
        if (isCancelled(cancelled))
            return {};
        s.running << &run;
    }
    auto finish = [&] {
        QMutexLocker locker(&s.lock);
        s.running.removeOne(&run);
        return run.stopped;
    };
    try {
        std::vector<Ort::Value> results = session.Run(run.options, inputNames, inputs, inputCount, outputNames, outputCount);
        if (finish())
            return {};
        return results;
    } catch (const Ort::Exception &) {
        if (finish())
            return {};
        throw;
    }
}

}  // namespace

Segmenter::Segmenter() : m_sessions(std::make_unique<Sessions>()) {}
Segmenter::~Segmenter() = default;

Error Segmenter::openDecoder() {
    if (const Error error = available())
        return error;
    std::shared_ptr<Ort::Session> opened;
    return session(*m_sessions, m_sessions->decoder, decoderFile, decoderInputs, &opened);
}

Error Segmenter::open() {
    if (const Error error = available())
        return error;
    Sessions &s = *m_sessions;
    const bool idle = background();
    std::shared_ptr<Ort::Session> opened;
    if (const Error error = session(s, s.encoders[idle], encoderFile, encoderInputs, &opened))
        return error;
    if (!idle)
        return session(s, s.decoder, decoderFile, decoderInputs, &opened);
    return {};
}

void Segmenter::releaseEncoder() {
    QMutexLocker locker(&m_sessions->slotLock);
    for (auto &encoder : m_sessions->encoders)
        encoder.reset();
}

void Segmenter::interrupt() {
    QMutexLocker locker(&m_sessions->lock);
    for (Running *run : std::as_const(m_sessions->running)) {
        run->options.SetTerminate();
        run->stopped = true;
    }
}

Error Segmenter::encode(const QImage &picture, Embedding *embedding, const std::atomic_bool *cancelled, QSize size) {
    *embedding = Embedding();
    if (picture.isNull())
        return {Problem::NoPicture, "There is no picture to lift from."};
    if (const Error error = available())
        return error;
    if (isCancelled(cancelled))
        return cancelledError;
    Sessions &s = *m_sessions;
    std::shared_ptr<Ort::Session> encoder;
    if (const Error error = session(s, s.encoders[background()], encoderFile, encoderInputs, &encoder))
        return error;
    QElapsedTimer clock;
    clock.start();
    const Geometry geometry = Geometry::of(size.isValid() ? size : picture.size());
    std::vector<float> input = encoderInput(picture, geometry);
    if (isCancelled(cancelled))
        return cancelledError;

    try {
        const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t shape[] = {1, 3, inputSide, inputSide};
        Ort::Value tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape, 4);
        const char *inputs[] = {"pixel_values"};
        const char *outputs[] = {"image_embeddings", "image_positional_embeddings"};
        std::vector<Ort::Value> results = runStoppably(s, *encoder, inputs, &tensor, 1, outputs, 2, cancelled);
        if (results.size() != 2)
            return cancelledError;
        // The input is 12 MB the decoder never needs.
        std::vector<float>().swap(input);
        Embedding made;
        made.geometry = geometry;
        for (int i = 0; i < 2; ++i) {
            const size_t count = results[i].GetTensorTypeAndShapeInfo().GetElementCount();
            if (count != size_t(embeddingSize))
                return {Problem::Failed, QString("The encoder's %1 has %2 values, not %3.")
                                             .arg(outputs[i]).arg(count).arg(embeddingSize)};
            const float *data = results[i].GetTensorData<float>();
            (i == 0 ? made.image : made.positional).assign(data, data + count);
        }
        if (isCancelled(cancelled))
            return cancelledError;
        qCDebug(timing, "encoder ran in %lld ms", clock.elapsed());
        *embedding = std::move(made);
        return {};
    } catch (const Ort::Exception &e) {
        return {Problem::Failed, "The encoder failed: " + QString::fromUtf8(e.what())};
    }
}

Error Segmenter::decode(const Embedding &embedding, const QList<Point> &points, Masks *masks, QRectF box) {
    *masks = Masks();
    if (!embedding.valid())
        return {Problem::NoPicture, "The picture hasn't been read yet."};
    if (box.isEmpty() && std::none_of(points.begin(), points.end(), [](const Point &p) { return p.include; }))
        return {Problem::Outside, "Lifting needs at least one point on the subject, or a box round it."};
    if (!box.isEmpty() && !QRectF(QPointF(0, 0), QSizeF(embedding.geometry.picture)).contains(box))
        return {Problem::Outside, QString("The box %1,%2,%3,%4 isn't inside the picture (%5x%6).")
                                      .arg(box.x()).arg(box.y()).arg(box.width()).arg(box.height())
                                      .arg(embedding.geometry.picture.width())
                                      .arg(embedding.geometry.picture.height())};
    for (const Point &point : points)
        if (!embedding.geometry.contains(point.at))
            return {Problem::Outside, QString("%1,%2 is outside the picture (%3x%4).")
                                          .arg(point.at.x()).arg(point.at.y())
                                          .arg(embedding.geometry.picture.width())
                                          .arg(embedding.geometry.picture.height())};
    if (const Error error = available())
        return error;
    Sessions &s = *m_sessions;
    std::shared_ptr<Ort::Session> decoder;
    if (const Error error = session(s, s.decoder, decoderFile, decoderInputs, &decoder))
        return error;
    std::vector<float> coordinates;
    std::vector<int64_t> labels;
    for (const Point &point : points) {
        const QPointF at = embedding.geometry.toModel(point.at);
        coordinates.push_back(float(at.x()));
        coordinates.push_back(float(at.y()));
        labels.push_back(point.include ? 1 : 0);
    }
    // A box is SAM's two corner points, labelled 2 and 3, after the points:
    // the exported decoder has no input of its own for one, but its prompt
    // encoder adds the corners' own embeddings for those labels.
    if (!box.isEmpty()) {
        for (const QPointF &corner : {box.topLeft(), box.bottomRight()}) {
            const QPointF at = embedding.geometry.toModel(corner);
            coordinates.push_back(float(at.x()));
            coordinates.push_back(float(at.y()));
        }
        labels.push_back(2);
        labels.push_back(3);
    }
    try {
        const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t embeddingShape[] = {1, 256, 64, 64};
        const int64_t n = int64_t(labels.size());
        const int64_t pointShape[] = {1, 1, n, 2};
        const int64_t labelShape[] = {1, 1, n};
        // The decoder only reads its inputs; ORT's API takes them as mutable.
        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<float>(memory, const_cast<float *>(embedding.image.data()),
                                                         embedding.image.size(), embeddingShape, 4));
        inputs.push_back(Ort::Value::CreateTensor<float>(memory, const_cast<float *>(embedding.positional.data()),
                                                         embedding.positional.size(), embeddingShape, 4));
        inputs.push_back(Ort::Value::CreateTensor<float>(memory, coordinates.data(), coordinates.size(), pointShape, 4));
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory, labels.data(), labels.size(), labelShape, 3));
        const char *inputNames[] = {"image_embeddings", "image_positional_embeddings", "input_points", "input_labels"};
        const char *outputNames[] = {"iou_scores", "pred_masks"};
        std::vector<Ort::Value> results =
            runStoppably(s, *decoder, inputNames, inputs.data(), inputs.size(), outputNames, 2, nullptr);
        if (results.size() != 2)
            return cancelledError;
        const size_t scoreCount = results[0].GetTensorTypeAndShapeInfo().GetElementCount();
        const size_t maskCount = results[1].GetTensorTypeAndShapeInfo().GetElementCount();
        if (scoreCount != 3 || maskCount != size_t(3 * maskSide * maskSide))
            return {Problem::Failed, QString("The decoder answered with %1 scores and %2 mask values, not 3 and %3.")
                                         .arg(scoreCount).arg(maskCount).arg(3 * maskSide * maskSide)};
        Masks made;
        made.geometry = embedding.geometry;
        made.box = box;
        for (const Point &point : points)
            if (point.include)
                made.includes << point.at;
        const float *scores = results[0].GetTensorData<float>();
        std::copy(scores, scores + 3, made.scores.begin());
        const float *logits = results[1].GetTensorData<float>();
        made.logits.assign(logits, logits + maskCount);
        *masks = std::move(made);
        return {};
    } catch (const Ort::Exception &e) {
        return {Problem::Failed, "The decoder failed: " + QString::fromUtf8(e.what())};
    }
}

#else

// Without onnxruntime the pure parts above still build and are tested; the
// model itself is unavailable, and says why.
struct Segmenter::Sessions {};

Segmenter::Segmenter() : m_sessions(std::make_unique<Sessions>()) {}
Segmenter::~Segmenter() = default;
Error Segmenter::open() { return available(); }
Error Segmenter::openDecoder() { return available(); }
void Segmenter::releaseEncoder() {}
void Segmenter::interrupt() {}

Error Segmenter::encode(const QImage &, Embedding *embedding, const std::atomic_bool *, QSize) {
    *embedding = Embedding();
    return available();
}

Error Segmenter::decode(const Embedding &, const QList<Point> &, Masks *masks, QRectF) {
    *masks = Masks();
    return available();
}

#endif

}  // namespace segment
