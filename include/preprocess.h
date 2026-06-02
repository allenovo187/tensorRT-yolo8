#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <cuda_runtime.h>

void preprocess_yolo(const cv::Mat& img, std::vector<float>& out,
                     int target_h = 640, int target_w = 640);

struct LetterboxInfo {
    float scale;
    int pad_w;
    int pad_h;
};

LetterboxInfo preprocess_yolo_with_info(const cv::Mat& img, std::vector<float>& out,
                                        int target_h = 640, int target_w = 640);

struct PreprocessContext {
    uint8_t* d_staging = nullptr;
    uint8_t* h_pinned  = nullptr;
    size_t capacity = 0;

    PreprocessContext() = default;
    ~PreprocessContext() { release(); }

    PreprocessContext(const PreprocessContext&) = delete;
    PreprocessContext& operator=(const PreprocessContext&) = delete;

    void release() {
        if (d_staging) { cudaFree(d_staging); d_staging = nullptr; }
        if (h_pinned)  { cudaFreeHost(h_pinned); h_pinned = nullptr; }
        capacity = 0;
    }

    void ensure(size_t required_bytes) {
        if (required_bytes <= capacity) return;
        release();
        cudaMalloc(&d_staging, required_bytes);
        cudaMallocHost(&h_pinned, required_bytes);
        capacity = required_bytes;
    }
};

LetterboxInfo preprocess_yolo_gpu(const cv::Mat& img, float* d_out,
                                  PreprocessContext& ctx,
                                  cudaStream_t stream = 0,
                                  int target_h = 640, int target_w = 640);
