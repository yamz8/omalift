#pragma once

#include <QRectF>
#include <QSize>
#include <QStringList>

namespace cli {

// Exit codes: lifted; nothing found (the picture or box holds only
// background); a command line that doesn't say what to do; and couldn't
// run at all (no model, a build without onnxruntime, a picture that can't
// be read, an output that can't be written, the model failing). A script
// says "no subject" only on `nothingFound`.
inline constexpr int done = 0;
inline constexpr int nothingFound = 1;
inline constexpr int usage = 2;
inline constexpr int failed = 3;

// Runs omalift with its arguments (without the program's name) and returns
// the exit code.
int run(const QStringList &arguments);

}  // namespace cli
