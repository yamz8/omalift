#include "reading.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QtEndian>
#include <cstring>

namespace reading {

namespace {

// The floats are written as they lie in memory, which on every machine
// omalift builds for is little-endian.
static_assert(Q_BYTE_ORDER == Q_LITTLE_ENDIAN, "a reading's floats are little-endian");

constexpr int hashSize = 32;
constexpr int modelSize = 16;
constexpr qsizetype headerSize = sizeof(magic) + 4 + 8 + hashSize + modelSize;
constexpr qsizetype floatsSize = qsizetype(2) * segment::embeddingSize * sizeof(float);

template <typename T> void put(QByteArray &bytes, T value) {
    const T little = qToLittleEndian(value);
    bytes.append(reinterpret_cast<const char *>(&little), sizeof(T));
}

template <typename T> T take(const char *&at) {
    T value;
    std::memcpy(&value, at, sizeof(T));
    at += sizeof(T);
    return qFromLittleEndian(value);
}

}  // namespace

QByteArray modelIdentity() {
    const QString folder = segment::modelPath();
    if (folder.isEmpty())
        return {};
    const QFileInfo encoder(QDir(folder).filePath(segment::encoderFile));
    QByteArray identity;
    put<qint64>(identity, encoder.size());
    put<qint64>(identity, encoder.lastModified().toMSecsSinceEpoch());
    return identity;
}

QByteArray pictureIdentity(const QByteArray &bytes) {
    return QCryptographicHash::hash(bytes, QCryptographicHash::Blake2b_256);
}

QByteArray encode(const segment::Embedding &embedding, const QByteArray &picture, const QByteArray &model) {
    QByteArray bytes;
    bytes.reserve(headerSize + floatsSize);
    bytes.append(magic, sizeof(magic));
    put<quint32>(bytes, version);
    put<qint32>(bytes, embedding.geometry.picture.width());
    put<qint32>(bytes, embedding.geometry.picture.height());
    bytes.append(picture.leftJustified(hashSize, '\0', true));
    bytes.append(model.leftJustified(modelSize, '\0', true));
    for (const std::vector<float> *floats : {&embedding.image, &embedding.positional})
        bytes.append(reinterpret_cast<const char *>(floats->data()), qsizetype(floats->size() * sizeof(float)));
    return bytes;
}

segment::Embedding decode(const QByteArray &bytes, const QByteArray &picture, const QByteArray &model,
                          QString *error) {
    if (bytes.size() < qsizetype(sizeof(magic)) || std::memcmp(bytes.constData(), magic, sizeof(magic)) != 0) {
        *error = "it isn't an omalift reading";
        return {};
    }
    const char *at = bytes.constData() + sizeof(magic);
    if (bytes.size() < headerSize) {
        *error = "it is cut short";
        return {};
    }
    if (const quint32 made = take<quint32>(at); made != version) {
        *error = QString("it is a version %1 reading, and this omalift reads version %2").arg(made).arg(version);
        return {};
    }
    const int width = take<qint32>(at);
    const int height = take<qint32>(at);
    const QByteArray hash(at, hashSize);
    at += hashSize;
    const QByteArray identity(at, modelSize);
    at += modelSize;
    if (bytes.size() != headerSize + floatsSize) {
        *error = bytes.size() < headerSize + floatsSize ? QString("it is cut short") : QString("it is too long");
        return {};
    }
    if (hash != picture.leftJustified(hashSize, '\0', true)) {
        *error = "it is of another picture";
        return {};
    }
    if (identity != model.leftJustified(modelSize, '\0', true)) {
        *error = "it was read by another model than the one installed";
        return {};
    }
    if (width <= 0 || height <= 0) {
        *error = "it has no picture size";
        return {};
    }
    segment::Embedding embedding;
    embedding.geometry = segment::Geometry::of(QSize(width, height));
    const float *floats = reinterpret_cast<const float *>(at);
    embedding.image.assign(floats, floats + segment::embeddingSize);
    embedding.positional.assign(floats + segment::embeddingSize, floats + 2 * segment::embeddingSize);
    return embedding;
}

}  // namespace reading
