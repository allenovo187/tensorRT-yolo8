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
        int batch_size = 1;

        if (argc >= 2) engine_path = argv[1];
        if (argc >= 3) batch_size = std::stoi(argv[2]);

        std::vector<std::string> image_paths;
        if (argc >= 4) {
            for (int i = 3; i < argc; ++i) image_paths.push_back(argv[i]);
        } else {
            image_paths.push_back("test.jpg");  
        }

        while ((int)image_paths.size() < batch_size)
            image_paths.push_back(image_paths[0]);

        std::cout << "[Main] Batch size: " << batch_size
                  << " | Images: " << image_paths.size() << std::endl;

        GPUMemoryArena arena(512 * 1024 * 1024);
        TrtEngine engine(engine_path, &arena);

        if (batch_size > 1) {
            arena.reset();
            engine.setInputDimensions(nvinfer1::Dims4{batch_size, 3, 640, 640});
            if (!engine.setupTensors()) {
                throw std::runtime_error("Failed to setup tensors for batch=" +
                                         std::to_string(batch_size));
            }
        }

        std::vector<cv::Mat> images;
        for (int b = 0; b < batch_size; ++b) {
            cv::Mat img = cv::imread(image_paths[b]);
            if (img.empty())
                throw std::runtime_error("Failed to load image: " + image_paths[b]);
            images.push_back(img);
            std::cout << "[Main] Image[" << b << "]: " << img.cols << "x" << img.rows << std::endl;
        }

        CudaStream stream;
        PreprocessContext pctx;
        float* d_batch = static_cast<float*>(engine.getInputDevicePtr());
        const int plane_size = 3 * 640 * 640;

        for (int b = 0; b < batch_size; ++b) {
            preprocess_yolo_gpu(images[b], d_batch + b * plane_size, pctx, stream);
        }

        std::vector<float> output;
        bool ok = engine.inferFromDevice(d_batch, output, stream);
        if (!ok) throw std::runtime_error("Inference failed");

        nvinfer1::Dims out_dims = engine.getOutputDims();
        std::vector<int> out_shape(out_dims.d, out_dims.d + out_dims.nbDims);
        std::cout << "[Main] Output shape: [";
        for (size_t i = 0; i < out_shape.size(); ++i)
            std::cout << out_shape[i] << (i + 1 < out_shape.size() ? ", " : "");
        std::cout << "]" << std::endl;

        for (int b = 0; b < batch_size; ++b) {
            std::cout << "\n[Main] ===== Image " << b << " results =====" << std::endl;
            auto dets = postprocess_yolo11(output, out_shape,
                                           images[b].cols, images[b].rows,
                                           640, 0.25f, 0.45f, b);
            std::cout << "[Main] Detected " << dets.size() << " objects:" << std::endl;
            for (auto& d : dets) {
                std::cout << "  Class " << d.class_id << " (" << getClassName(d.class_id)
                          << "): conf=" << d.conf
                          << ", bbox=[" << d.x1 << "," << d.y1 << ","
                          << d.x2 << "," << d.y2 << "]" << std::endl;
            }

            cv::Mat vis = images[b].clone();
            for (auto& d : dets) {
                int x1 = std::max(0, std::min(static_cast<int>(d.x1), images[b].cols - 1));
                int y1 = std::max(0, std::min(static_cast<int>(d.y1), images[b].rows - 1));
                int x2 = std::max(0, std::min(static_cast<int>(d.x2), images[b].cols - 1));
                int y2 = std::max(0, std::min(static_cast<int>(d.y2), images[b].rows - 1));
                if (x2 <= x1 || y2 <= y1) continue;
                cv::rectangle(vis, cv::Point(x1, y1), cv::Point(x2, y2),
                              cv::Scalar(0, 255, 0), 2);
                std::string label = std::string(getClassName(d.class_id)) + " " +
                                    std::to_string(static_cast<int>(d.conf * 100)) + "%";
                cv::putText(vis, label, cv::Point(x1, y1 > 20 ? y1 - 5 : y1 + 15),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
            }
            std::string out_name = "result_batch" + std::to_string(b) + ".jpg";
            cv::imwrite(out_name, vis);
            std::cout << "[Main] Saved to " << out_name << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
