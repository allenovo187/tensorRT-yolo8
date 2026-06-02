#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cmath>

#include "arena.h"
#include "trt_engine.h"
#include "cuda_utils.h"
#include "preprocess.h"
#include "postprocess.h"

struct Timer {
    std::chrono::high_resolution_clock::time_point start;
    void tick() { start = std::chrono::high_resolution_clock::now(); }
    double tock_ms() {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }
};

int main(int argc, char* argv[]) {
    try {
        std::string engine_path = "best-finetuned.engine";
        std::string image_path = "test.jpg";
        int warmup = 10;
        int iters = 100;

        if (argc >= 2) engine_path = argv[1];
        if (argc >= 3) image_path = argv[2];
        if (argc >= 4) warmup = std::stoi(argv[3]);
        if (argc >= 5) iters = std::stoi(argv[4]);

        GPUMemoryArena arena(512 * 1024 * 1024);
        TrtEngine engine(engine_path, &arena);

        cv::Mat img = cv::imread(image_path);
        if (img.empty()) throw std::runtime_error("Failed to load image: " + image_path);
        std::cout << "Image: " << img.cols << "x" << img.rows << std::endl;
        std::cout << "Warmup: " << warmup << " | Iters: " << iters << std::endl;
        std::cout << "========================================" << std::endl;

        CudaStream stream;
        Timer timer;
        double preprocess_ms, inference_ms, postprocess_ms, total_ms;

        // ==================== CPU Path ====================
        {
            std::vector<double> t_pre, t_inf, t_post, t_total;

            for (int i = 0; i < warmup + iters; ++i) {
                timer.tick();
                std::vector<float> input;
                LetterboxInfo info = preprocess_yolo_with_info(img, input);
                preprocess_ms = timer.tock_ms();

                timer.tick();
                std::vector<float> output;
                engine.infer(input, output, stream);
                inference_ms = timer.tock_ms();

                timer.tick();
                nvinfer1::Dims out_dims = engine.getOutputDims();
                std::vector<int> out_shape(out_dims.d, out_dims.d + out_dims.nbDims);
                auto dets = postprocess_yolo11(output, out_shape, img.cols, img.rows);
                postprocess_ms = timer.tock_ms();

                total_ms = preprocess_ms + inference_ms + postprocess_ms;
                if (i >= warmup) {
                    t_pre.push_back(preprocess_ms);
                    t_inf.push_back(inference_ms);
                    t_post.push_back(postprocess_ms);
                    t_total.push_back(total_ms);
                }
            }

            auto avg = [](const std::vector<double>& v) {
                double s = 0; for (auto x : v) s += x; return s / v.size();
            };
            auto med = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };

            printf("[CPU Path]  preprocess  infer      postproc   total\n");
            printf("  avg (ms)  %-9.3f  %-9.3f  %-9.3f  %-9.3f\n",
                   avg(t_pre), avg(t_inf), avg(t_post), avg(t_total));
            printf("  med (ms)  %-9.3f  %-9.3f  %-9.3f  %-9.3f\n",
                   med(t_pre), med(t_inf), med(t_post), med(t_total));
        }

        std::cout << "========================================" << std::endl;

        // ==================== GPU Path ====================
        {
            PreprocessContext pctx;
            std::vector<double> t_pre, t_inf, t_post, t_total;

            for (int i = 0; i < warmup + iters; ++i) {
                auto* d_input = engine.getInputDevicePtr();

                timer.tick();
                LetterboxInfo info = preprocess_yolo_gpu(img, static_cast<float*>(d_input), pctx, stream);
                preprocess_ms = timer.tock_ms();

                timer.tick();
                std::vector<float> output;
                engine.inferFromDevice(static_cast<float*>(d_input), output, stream);
                inference_ms = timer.tock_ms();

                timer.tick();
                nvinfer1::Dims out_dims = engine.getOutputDims();
                std::vector<int> out_shape(out_dims.d, out_dims.d + out_dims.nbDims);
                auto dets = postprocess_yolo11(output, out_shape, img.cols, img.rows);
                postprocess_ms = timer.tock_ms();

                total_ms = preprocess_ms + inference_ms + postprocess_ms;
                if (i >= warmup) {
                    t_pre.push_back(preprocess_ms);
                    t_inf.push_back(inference_ms);
                    t_post.push_back(postprocess_ms);
                    t_total.push_back(total_ms);
                }
            }

            auto avg = [](const std::vector<double>& v) {
                double s = 0; for (auto x : v) s += x; return s / v.size();
            };
            auto med = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };

            printf("[GPU Path]  preprocess  infer      postproc   total\n");
            printf("  avg (ms)  %-9.3f  %-9.3f  %-9.3f  %-9.3f\n",
                   avg(t_pre), avg(t_inf), avg(t_post), avg(t_total));
            printf("  med (ms)  %-9.3f  %-9.3f  %-9.3f  %-9.3f\n",
                   med(t_pre), med(t_inf), med(t_post), med(t_total));
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
