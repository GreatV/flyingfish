#include <nvtx3/nvToolsExt.h>

extern "C" void ff_profile_push(const char *label) {
    nvtxRangePushA(label);
}

extern "C" void ff_profile_pop() {
    nvtxRangePop();
}
