#pragma once
#include <vector>
#include <opencv2/opencv.hpp>

struct Detection {
    float x1, y1, x2, y2;
    float conf;
    int class_id;
};

std::vector<Detection> postprocess_yolo11(
    const std::vector<float>& trt_output,
    const std::vector<int>& output_dims,
    int img_w, int img_h,
    int model_input_size = 640,
    float conf_threshold = 0.25f,
    float nms_threshold = 0.45f,
    int batch_idx = 0
);

const char* getClassName(int class_id);
