// Minimal CUPTI activity trace. No process environment or replay is captured.
#include <cupti.h>
#include <cstdlib>
#include <mutex>
#include <vector>

struct Span { uint64_t start, end; };
static std::vector<Span> spans;
static std::mutex mutex;
static CUptiResult error = CUPTI_SUCCESS;
static size_t dropped = 0;
static bool initialized = false;

static void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *records) {
    *size = 1024 * 1024;
    *records = 0;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
    if (!*buffer)
        *size = 0;
}

static void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *buffer,
                              size_t size, size_t valid) {
    std::lock_guard<std::mutex> lock(mutex);
    CUpti_Activity *record = nullptr;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto *kernel = reinterpret_cast<CUpti_ActivityKernel11*>(record);
            spans.push_back({kernel->start, kernel->end});
        }
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED)
        error = status;
    size_t count = 0;
    status = cuptiActivityGetNumDroppedRecords(context, stream, &count);
    if (status != CUPTI_SUCCESS)
        error = status;
    dropped += count;
    std::free(buffer);
}

extern "C" int kernels_start() {
    if (!initialized) {
        auto status = cuptiActivityRegisterCallbacks(request, complete);
        if (status != CUPTI_SUCCESS)
            return status;
        initialized = true;
    }
    spans.clear();
    dropped = 0;
    error = CUPTI_SUCCESS;
    return cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}

extern "C" int kernels_stop() {
    auto status = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    auto flush = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    if (status != CUPTI_SUCCESS)
        return status;
    return flush == CUPTI_SUCCESS ? error : flush;
}

extern "C" size_t kernels_count() { return spans.size(); }
extern "C" size_t kernels_dropped() { return dropped; }
extern "C" const Span *kernels_spans() { return spans.data(); }
