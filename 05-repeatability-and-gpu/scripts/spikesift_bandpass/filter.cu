// C14 pilot: 30 kHz, int16 input, negative spikes, widths 3 and 6.
// Compute the change at each time in parallel tiles, then accumulate each
// channel in the original float32 time order (including its warm-up samples).
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int channels_per_tile = 32;
constexpr int tile_time = 256;
constexpr int narrow = 3, wide = 6, padding = 8 * wide;

template<int length>
__device__ float advance(float buffer[length][4][channels_per_tile], int lane,
                         int slot, float input) {
    int previous = slot == 0 ? length - 1 : slot - 1;
    float outgoing = buffer[slot][0][lane];
    buffer[slot][0][lane] = input;
    float change = input - outgoing;
    #pragma unroll
    for (int stage = 1; stage <= 3; ++stage) {
        float updated = buffer[previous][stage][lane] + change;
        change = updated - buffer[slot][stage][lane];
        buffer[slot][stage][lane] = updated;
    }
    return change;
}

__global__ void differences(const int16_t* raw, float* delta, int rows, int channels) {
    __shared__ float small[2 * narrow + 1][4][channels_per_tile];
    __shared__ float large[2 * wide + 1][4][channels_per_tile];
    int lane = threadIdx.x;
    int channel = blockIdx.x * channels_per_tile + lane;
    if (channel >= channels) return;
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 4; ++j) small[i][j][lane] = 0.0f;
    for (int i = 0; i < 13; ++i)
        for (int j = 0; j < 4; ++j) large[i][j][lane] = 0.0f;
    int first = blockIdx.y * tile_time;
    int begin = max(0, first - 4 * 13);
    for (int t = begin; t < min(first + tile_time, rows); ++t) {
        int shifted = t - 4 * (wide - narrow);
        float a = advance<7>(small, lane, t % 7,
            shifted < 0 ? 0.0f : float(raw[size_t(shifted) * channels + channel]));
        float b = advance<13>(large, lane, t % 13, float(raw[size_t(t) * channels + channel]));
        if (t >= first)
            delta[size_t(t) * channels + channel] = a * (1.0f / 2401.0f) + b * (-1.0f / 28561.0f);
    }
}

// Several warps read and write each tile together. Eight ordered sums are
// carried from tile to tile. Reassociating these sums would change rounding.
__global__ void accumulate(const float* delta, float* output, int rows, int channels) {
    constexpr int width = 8, height = 128;
    __shared__ float tile[height][width];
    int lane = threadIdx.x % width;
    int channel = blockIdx.x * width + lane;
    float running = 0.0f;
    for (int first = 0; first < rows; first += height) {
        int count = min(height, rows - first);
        for (int j = threadIdx.x / width; j < count; j += blockDim.x / width)
            if (channel < channels) tile[j][lane] = delta[size_t(first + j) * channels + channel];
        __syncthreads();
        if (threadIdx.x < width && channel < channels) {
            for (int j = 0; j < count; ++j) {
                running += tile[j][lane];
                tile[j][lane] = running;
            }
        }
        __syncthreads();
        for (int j = threadIdx.x / width; j < count; j += blockDim.x / width)
            if (channel < channels && first + j >= padding)
                output[size_t(first + j - padding) * channels + channel] = tile[j][lane];
        __syncthreads();
    }
}

static int16_t* device_raw;
static float *device_delta, *device_output;
static size_t capacity;

extern "C" const char* error_text(int code) { return cudaGetErrorString(cudaError_t(code)); }
extern "C" int initialize() { return cudaFree(nullptr); }
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return int(e); } while (0)

extern "C" int filter(const int16_t* raw, float* output, int rows, int channels) {
    size_t elements = size_t(rows) * channels;
    if (elements > capacity) {
        CHECK(cudaFree(device_raw)); CHECK(cudaFree(device_delta)); CHECK(cudaFree(device_output));
        CHECK(cudaMalloc(&device_raw, elements * sizeof(int16_t)));
        CHECK(cudaMalloc(&device_delta, elements * sizeof(float)));
        CHECK(cudaMalloc(&device_output, elements * sizeof(float)));
        capacity = elements;
    }
    CHECK(cudaMemcpy(device_raw, raw, elements * sizeof(int16_t), cudaMemcpyHostToDevice));
    differences<<<dim3((channels + 31) / 32, (rows + tile_time - 1) / tile_time), 32>>>(
        device_raw, device_delta, rows, channels);
    CHECK(cudaGetLastError());
    accumulate<<<(channels + 7) / 8, 256>>>(device_delta, device_output, rows, channels);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(output, device_output, size_t(rows - padding) * channels * sizeof(float),
                     cudaMemcpyDeviceToHost));
    return 0;
}
