#include <iostream>
#include <vector>
#include <string>
#include <exception>
#include <algorithm>

#include "arena.h"
#include "trt_engine.h"
#include "cuda_utils.h"
#include "preprocess.h"
#include "postprocess.h"

int main(int argc, char* argv[]) {
    try {
        std::string engine_path = "best-finetuned.engine";
        std::string image_path = "test.jpg";

        if (argc >= 2) engine_path = argv[1];
        if (argc >= 3) image_path = argv[2];

        GPUMemoryArena arena(512 * 1024 * 1024);
        TrtEngine engine(engine_path, &arena);

        cv::Mat img = cv::imread(image_path);
        if (img.empty()) throw std::runtime_error("Failed to load image: " + image_path);
        std::cout << "[Main] Image loaded: " << img.cols << "x" << img.rows << std::endl;

        CudaStream stream;
        PreprocessContext pctx;
        auto* d_input = engine.getInputDevicePtr();

        LetterboxInfo info = preprocess_yolo_gpu(img, static_cast<float*>(d_input), pctx, stream);

        std::vector<float> output;
        bool ok = engine.inferFromDevice(static_cast<float*>(d_input), output, stream);
        if (!ok) throw std::runtime_error("Inference failed");

        nvinfer1::Dims out_dims = engine.getOutputDims();
        std::vector<int> out_shape(out_dims.d, out_dims.d + out_dims.nbDims);

        auto dets = postprocess_yolo11(output, out_shape, img.cols, img.rows, 640, 0.25f, 0.45f);
        std::cout << "[Main] Detected " << dets.size() << " objects:" << std::endl;
        for (auto& d : dets) {
            std::cout << "  Class " << d.class_id << " (" << getClassName(d.class_id)
                      << "): conf=" << d.conf
                      << ", bbox=[" << d.x1 << "," << d.y1 << "," << d.x2 << "," << d.y2 << "]"
                      << std::endl;
        }

        cv::Mat vis = img.clone();
        for (auto& d : dets) {
            int x1 = std::max(0, std::min(static_cast<int>(d.x1), img.cols - 1));
            int y1 = std::max(0, std::min(static_cast<int>(d.y1), img.rows - 1));
            int x2 = std::max(0, std::min(static_cast<int>(d.x2), img.cols - 1));
            int y2 = std::max(0, std::min(static_cast<int>(d.y2), img.rows - 1));
            if (x2 <= x1 || y2 <= y1) continue;
            cv::rectangle(vis, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 2);
            std::string label = std::string(getClassName(d.class_id)) + " " +
                               std::to_string(static_cast<int>(d.conf * 100)) + "%";
            cv::putText(vis, label, cv::Point(x1, y1 > 20 ? y1 - 5 : y1 + 15),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        }
        cv::imwrite("result.jpg", vis);
        std::cout << "[Main] Result saved to result.jpg" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
