#include "preprocess.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <algorithm>
#include <cstring>

__global__ void preprocess_yolo_kernel(
    const uint8_t* __restrict__ d_in,
    int in_h, int in_w, int in_stride,
    float* __restrict__ d_out,
    int out_h, int out_w,
    float scale, int pad_top, int pad_left,
    int new_h, int new_w,
    float norm
) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    if (h >= out_h || w >= out_w) return;

    int plane_size = out_h * out_w;
    int idx = h * out_w + w;

    if (h < pad_top || h >= pad_top + new_h || w < pad_left || w >= pad_left + new_w) {
        float val = 114.0f * norm;
        d_out[0 * plane_size + idx] = val;
        d_out[1 * plane_size + idx] = val;
        d_out[2 * plane_size + idx] = val;
        return;
    }

    float sy = ((float)(h - pad_top) + 0.5f) / scale - 0.5f;
    float sx = ((float)(w - pad_left) + 0.5f) / scale - 0.5f;

    int y0 = (int)floorf(sy);
    int x0 = (int)floorf(sx);
    int y1 = y0 + 1;
    int x1 = x0 + 1;

    float fy = sy - (float)y0;
    float fx = sx - (float)x0;

    y0 = (y0 < 0) ? 0 : (y0 >= in_h ? in_h - 1 : y0);
    y1 = (y1 < 0) ? 0 : (y1 >= in_h ? in_h - 1 : y1);
    x0 = (x0 < 0) ? 0 : (x0 >= in_w ? in_w - 1 : x0);
    x1 = (x1 < 0) ? 0 : (x1 >= in_w ? in_w - 1 : x1);

    const uint8_t* p00 = d_in + y0 * in_stride + x0 * 3;
    const uint8_t* p01 = d_in + y0 * in_stride + x1 * 3;
    const uint8_t* p10 = d_in + y1 * in_stride + x0 * 3;
    const uint8_t* p11 = d_in + y1 * in_stride + x1 * 3;

    float w00 = (1.0f - fy) * (1.0f - fx);
    float w01 = (1.0f - fy) * fx;
    float w10 = fy * (1.0f - fx);
    float w11 = fy * fx;

    float b = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * norm;
    float g = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * norm;
    float r = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * norm;

    d_out[0 * plane_size + idx] = r;
    d_out[1 * plane_size + idx] = g;
    d_out[2 * plane_size + idx] = b;
}

LetterboxInfo preprocess_yolo_gpu(const cv::Mat& img, float* d_out,
                                  PreprocessContext& ctx,
                                  cudaStream_t stream,
                                  int target_h, int target_w) {
    float scale = std::min(target_w / (float)img.cols, target_h / (float)img.rows);
    int new_w = static_cast<int>(img.cols * scale);
    int new_h = static_cast<int>(img.rows * scale);
    int pad_w = (target_w - new_w) / 2;
    int pad_h = (target_h - new_h) / 2;

    int in_stride = static_cast<int>(img.step[0]);
    size_t img_bytes = static_cast<size_t>(img.rows) * in_stride;

    ctx.ensure(img_bytes);

    memcpy(ctx.h_pinned, img.data, img_bytes);
    cudaMemcpyAsync(ctx.d_staging, ctx.h_pinned, img_bytes,
                    cudaMemcpyHostToDevice, stream);

    dim3 block(16, 16);
    dim3 grid((target_w + block.x - 1) / block.x, (target_h + block.y - 1) / block.y);

    preprocess_yolo_kernel<<<grid, block, 0, stream>>>(
        ctx.d_staging, img.rows, img.cols, in_stride,
        d_out, target_h, target_w,
        scale, pad_h, pad_w,
        new_h, new_w,
        1.0f / 255.0f
    );

    return LetterboxInfo{scale, pad_w, pad_h};
}

void preprocess_yolo(const cv::Mat& img, std::vector<float>& out,
                     int target_h, int target_w) {
    LetterboxInfo info = preprocess_yolo_with_info(img, out, target_h, target_w);
    (void)info;
}

LetterboxInfo preprocess_yolo_with_info(const cv::Mat& img, std::vector<float>& out,
                                        int target_h, int target_w) {
    LetterboxInfo info;

    float scale = std::min(target_w / (float)img.cols, target_h / (float)img.rows);
    info.scale = scale;

    int new_w = static_cast<int>(img.cols * scale);
    int new_h = static_cast<int>(img.rows * scale);

    info.pad_w = (target_w - new_w) / 2;
    info.pad_h = (target_h - new_h) / 2;

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h));

    cv::Mat padded(target_h, target_w, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(info.pad_w, info.pad_h, new_w, new_h)));

    cv::Mat float_img;
    padded.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

    out.resize(3 * target_h * target_w);
    float* ptr = out.data();
    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < target_h; ++h) {
            for (int w = 0; w < target_w; ++w) {
                ptr[c * target_h * target_w + h * target_w + w] =
                    float_img.at<cv::Vec3f>(h, w)[2 - c];
            }
        }
    }

    return info;
}
