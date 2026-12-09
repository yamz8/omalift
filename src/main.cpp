#include <QCoreApplication>

#include "cli.h"

// A command, not an app: no window, no display, no GUI application object.
// QImage reads, scales and writes pictures without one.
int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    QCoreApplication::setApplicationName("omalift");
    return cli::run(app.arguments().mid(1));
}
