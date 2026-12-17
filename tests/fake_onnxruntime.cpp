// Stand-ins for libonnxruntime.so.1 that omalift must refuse, not crash on:
// one with no OrtGetApiBase, and one of a release older than its headers.
#include <cstdint>

extern "C" {

#ifdef FAKE_NO_API_BASE
__attribute__((visibility("default"))) int NotOrtGetApiBase() { return 0; }
#else
struct OrtApi;
struct OrtApiBase {
    const OrtApi *(*GetApi)(uint32_t version);
    const char *(*GetVersionString)();
};

static const OrtApi *noApi(uint32_t) { return nullptr; }
static const char *oldVersion() { return "1.20.0"; }
static const OrtApiBase base{noApi, oldVersion};

__attribute__((visibility("default"))) const OrtApiBase *OrtGetApiBase() { return &base; }
#endif
}
