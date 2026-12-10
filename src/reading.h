#pragma once

#include <QByteArray>
#include <QString>

#include "segment.h"

// A saved reading: what the encoder made of one picture, kept in a file so a
// later omalift lifts from it with the decoder alone (--save-reading, then
// --reading). The file says which picture and which model it belongs to, and
// one that doesn't match the picture given, or the model installed, is
// refused rather than used.
//
// Its layout, little-endian:
//   8 bytes   "OMALIFTR"
//   uint32    version (1)
//   int32 x2  the upright picture's width and height
//   32 bytes  BLAKE2b-256 of the picture's file as given (its bytes, not pixels)
//   int64 x2  the encoder file's size and modification time (ms since epoch)
//   float32   256 x 64 x 64 image embedding, then the same of positional
namespace reading {

inline constexpr char magic[8] = {'O', 'M', 'A', 'L', 'I', 'F', 'T', 'R'};
inline constexpr quint32 version = 1;

// Which model a reading comes from: the installed encoder's size and time,
// cheap to look at and changed by any reinstall. Empty when there is none.
QByteArray modelIdentity();
// The picture's own bytes, hashed: the reading's tie to it.
QByteArray pictureIdentity(const QByteArray &bytes);

// The file's bytes for an embedding of a picture.
QByteArray encode(const segment::Embedding &embedding, const QByteArray &picture, const QByteArray &model);

// Reads a reading back, for the picture and model given. Empty, with `error`
// saying why in a line, when it is not a reading, is cut short, is of
// another version, picture or model.
segment::Embedding decode(const QByteArray &bytes, const QByteArray &picture, const QByteArray &model,
                          QString *error);

}  // namespace reading
