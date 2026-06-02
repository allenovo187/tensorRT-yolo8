#include "postprocess.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

static const char* kNeuDetClassNames[] = {
    "crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"
};

const char* getClassName(int class_id) {
    const int num_classes = 6;
    if (class_id >= 0 && class_id < num_classes) return kNeuDetClassNames[class_id];
    return "unknown";
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static bool nms_compare(const Detection& a, const Detection& b) { return a.conf > b.conf; }

static float iou(const Detection& a, const Detection& b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

std::vector<Detection> postprocess_yolo11(
    const std::vector<float>& trt_output,
    const std::vector<int>& output_dims,
    int img_w, int img_h,
    int model_input_size,
    float conf_threshold,
    float nms_threshold,
    int batch_idx) {

    const int num_classes = 6;

    int dim1 = (output_dims.size() >= 2) ? output_dims[output_dims.size() - 2] : 84;
    int dim2 = (output_dims.size() >= 1) ? output_dims[output_dims.size() - 1] : 8400;

    size_t batch_stride = static_cast<size_t>(dim1) * dim2;
    const float* data = trt_output.data() + batch_idx * batch_stride;

    int num_anchors;
    bool transposed;

    if (dim2 == 4 + num_classes) {
        num_anchors = dim1;
        transposed = true;
        std::cout << "[Postprocess] Layout: [batch, " << dim1 << ", " << dim2
                  << "] transposed" << std::endl;
    } else if (dim1 == 4 + num_classes) {
        num_anchors = dim2;
        transposed = false;
        std::cout << "[Postprocess] Layout: [batch, " << dim1 << ", " << dim2
                  << "] standard" << std::endl;
    } else {
        num_anchors = dim2;
        transposed = false;
        std::cout << "[Postprocess] WARNING: Unknown layout [" << dim1 << ", " << dim2
                  << "], assuming standard" << std::endl;
    }

    float max_cls_val = -std::numeric_limits<float>::max();
    float min_cls_val = std::numeric_limits<float>::max();
    int sample_count = 0;

    int sample_anchors = std::min(num_anchors, 100);
    for (int i = 0; i < sample_anchors; ++i) {
        for (int c = 0; c < num_classes; ++c) {
            float val;
            if (transposed) {
                val = data[i * (4 + num_classes) + (4 + c)];
            } else {
                val = data[(4 + c) * num_anchors + i];
            }
            max_cls_val = std::max(max_cls_val, val);
            min_cls_val = std::min(min_cls_val, val);
            sample_count++;
        }
    }

    bool need_sigmoid = (max_cls_val > 1.0f || min_cls_val < 0.0f);
    std::cout << "[Postprocess] Class score range: [" << min_cls_val << ", " << max_cls_val << "]" << std::endl;
    std::cout << "[Postprocess] Sigmoid: " << (need_sigmoid ? "YES" : "NO") << std::endl;

    float scale = std::min(model_input_size / (float)img_w, model_input_size / (float)img_h);
    float pad_x = (model_input_size - img_w * scale) / 2.0f;
    float pad_y = (model_input_size - img_h * scale) / 2.0f;

    std::vector<Detection> candidates;

    for (int i = 0; i < num_anchors; ++i) {
        float cx, cy, w, h;
        if (transposed) {
            cx = data[i * (4 + num_classes) + 0];
            cy = data[i * (4 + num_classes) + 1];
            w  = data[i * (4 + num_classes) + 2];
            h  = data[i * (4 + num_classes) + 3];
        } else {
            cx = data[0 * num_anchors + i];
            cy = data[1 * num_anchors + i];
            w  = data[2 * num_anchors + i];
            h  = data[3 * num_anchors + i];
        }

        float max_cls_score = -1e9f;
        int cls_id = -1;
        for (int c = 0; c < num_classes; ++c) {
            float val;
            if (transposed) {
                val = data[i * (4 + num_classes) + (4 + c)];
            } else {
                val = data[(4 + c) * num_anchors + i];
            }
            if (val > max_cls_score) {
                max_cls_score = val;
                cls_id = c;
            }
        }

        float conf = need_sigmoid ? sigmoid(max_cls_score) : max_cls_score;
        if (conf < conf_threshold) continue;

        float x1 = cx - w / 2.0f;
        float y1 = cy - h / 2.0f;
        float x2 = cx + w / 2.0f;
        float y2 = cy + h / 2.0f;

        x1 = (x1 - pad_x) / scale;
        y1 = (y1 - pad_y) / scale;
        x2 = (x2 - pad_x) / scale;
        y2 = (y2 - pad_y) / scale;

        x1 = std::max(0.0f, std::min(x1, (float)img_w));
        y1 = std::max(0.0f, std::min(y1, (float)img_h));
        x2 = std::max(0.0f, std::min(x2, (float)img_w));
        y2 = std::max(0.0f, std::min(y2, (float)img_h));

        candidates.push_back({x1, y1, x2, y2, conf, cls_id});
    }

    std::cout << "[Postprocess] After threshold " << conf_threshold << ": "
              << candidates.size() << " candidates" << std::endl;

    std::vector<Detection> results;
    for (int cls = 0; cls < num_classes; ++cls) {
        std::vector<Detection> cls_dets;
        for (auto& d : candidates) {
            if (d.class_id == cls) cls_dets.push_back(d);
        }
        if (cls_dets.empty()) continue;

        std::sort(cls_dets.begin(), cls_dets.end(), nms_compare);

        std::vector<bool> suppressed(cls_dets.size(), false);
        for (size_t i = 0; i < cls_dets.size(); ++i) {
            if (suppressed[i]) continue;
            results.push_back(cls_dets[i]);
            for (size_t j = i + 1; j < cls_dets.size(); ++j) {
                if (suppressed[j]) continue;
                if (iou(cls_dets[i], cls_dets[j]) > nms_threshold) {
                    suppressed[j] = true;
                }
            }
        }
    }

    return results;
}
