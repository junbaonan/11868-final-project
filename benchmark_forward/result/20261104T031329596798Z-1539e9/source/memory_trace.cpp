// CUPTI allocation events for a separate, untimed forward call.
#include <cupti.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>
struct Event { uint64_t time, address, bytes; uint32_t context, device, operation; };
static std::mutex lock;
static std::vector<Event> events;
static uint64_t dropped = 0;
static CUptiResult callback_error = CUPTI_SUCCESS;
static bool initialized = false;
static void CUPTIAPI requested(uint8_t **buffer, size_t *size, size_t *records) {
    *size = 1024 * 1024; *records = 0;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
    if (!*buffer) *size = 0;
}
static void CUPTIAPI completed(CUcontext context, uint32_t stream, uint8_t *buffer,
                               size_t size, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *record = nullptr;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_MEMORY2) continue;
        auto *m = reinterpret_cast<CUpti_ActivityMemory4*>(record);
        if (m->memoryKind == CUPTI_ACTIVITY_MEMORY_KIND_DEVICE)
            events.push_back({m->timestamp, m->address, m->bytes, m->contextId,
                              m->deviceId, static_cast<uint32_t>(m->memoryOperationType)});
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) callback_error = status;
    size_t count = 0;
    status = cuptiActivityGetNumDroppedRecords(context, stream, &count);
    if (status != CUPTI_SUCCESS) callback_error = status;
    dropped += count;
    std::free(buffer);
}
extern "C" int trace_start() {
    if (!initialized) {
        auto status = cuptiActivityRegisterCallbacks(requested, completed);
        if (status != CUPTI_SUCCESS) return status;
        uint8_t pinned = 1; size_t size = sizeof(pinned);
        status = cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_MEM_ALLOCATION_TYPE_HOST_PINNED,
                                           &size, &pinned);
        if (status != CUPTI_SUCCESS) return status;
        initialized = true;
    }
    events.clear(); dropped = 0; callback_error = CUPTI_SUCCESS;
    return cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMORY2);
}
extern "C" int trace_stop() {
    auto status = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    auto disabled = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMORY2);
    if (status != CUPTI_SUCCESS) return status;
    if (disabled != CUPTI_SUCCESS) return disabled;
    if (callback_error != CUPTI_SUCCESS) return callback_error;
    std::stable_sort(events.begin(), events.end(), [](const Event &a, const Event &b) {
        return a.time < b.time;
    });
    return 0;
}
extern "C" uint64_t trace_count() { return events.size(); }
extern "C" uint64_t trace_dropped() { return dropped; }
extern "C" const Event *trace_events() { return events.data(); }
extern "C" const char *trace_error(int status) {
    const char *message = nullptr;
    cuptiGetResultString(static_cast<CUptiResult>(status), &message);
    return message ? message : "Unknown CUPTI error";
}
