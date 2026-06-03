#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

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

static double avg(const std::vector<double>& v) {
    double s = 0; for (auto x : v) s += x; return s / v.size();
}
static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end()); return v[v.size() / 2];
}

struct Row { const char* label; double avg; double med; };

int main(int argc, char* argv[]) {
    try {
        std::string engine_path = "best-finetuned.engine";
        std::string image_path = "test.jpg";
        int warmup = 10, iters = 100;

        if (argc >= 2) engine_path = argv[1];
        if (argc >= 3) image_path = argv[2];
        if (argc >= 4) warmup = std::stoi(argv[3]);
        if (argc >= 5) iters   = std::stoi(argv[4]);

        GPUMemoryArena arena(512 * 1024 * 1024);
        TrtEngine engine(engine_path, &arena);

        cv::Mat img = cv::imread(image_path);
        if (img.empty()) throw std::runtime_error("Failed to load: " + image_path);

        std::cout << "\nImage: " << img.cols << "x" << img.rows
                  << " | Warmup: " << warmup << " | Iters: " << iters
                  << "\nRunning ..." << std::flush;

        std::vector<Row> results;
        CudaStream stream;
        Timer timer;

        // ==================== CPU Path ====================
        {
            std::vector<double> t;
            nvinfer1::Dims od = engine.getOutputDims();
            std::vector<int> os(od.d, od.d + od.nbDims);
            std::vector<float> output;
            for (int i = 0; i < warmup + iters; ++i) {
                timer.tick();
                std::vector<float> input;
                preprocess_yolo_with_info(img, input);
                engine.infer(input, output, stream);
                postprocess_yolo11(output, os, img.cols, img.rows);
                if (i >= warmup) t.push_back(timer.tock_ms());
            }
            results.push_back({"CPU-batch1", avg(t), med(t)});
        }
        cudaDeviceSynchronize();

        // ==================== GPU Path ====================
        {
            PreprocessContext pctx;
            std::vector<double> t;
            void* d_in = engine.getInputDevicePtr();
            nvinfer1::Dims od = engine.getOutputDims();
            std::vector<int> os(od.d, od.d + od.nbDims);
            std::vector<float> output;
            for (int i = 0; i < warmup + iters; ++i) {
                timer.tick();
                preprocess_yolo_gpu(img, static_cast<float*>(d_in), pctx, stream);
                engine.inferFromDevice(static_cast<float*>(d_in), output, stream);
                postprocess_yolo11(output, os, img.cols, img.rows);
                if (i >= warmup) t.push_back(timer.tock_ms());
            }
            results.push_back({"GPU-batch1", avg(t), med(t)});
        }
        cudaDeviceSynchronize();

        // ==================== 4x batch=1 ====================
        {
            std::vector<cv::Mat> images(4, img);
            PreprocessContext pctx;
            void* d_in = engine.getInputDevicePtr();
            nvinfer1::Dims od = engine.getOutputDims();
            std::vector<int> os(od.d, od.d + od.nbDims);
            std::vector<float> out;
            std::vector<double> t;
            for (int i = 0; i < warmup + iters; ++i) {
                timer.tick();
                for (int b = 0; b < 4; ++b) {
                    preprocess_yolo_gpu(images[b], static_cast<float*>(d_in), pctx, stream);
                    engine.inferFromDevice(static_cast<float*>(d_in), out, stream);
                    postprocess_yolo11(out, os, images[b].cols, images[b].rows);
                }
                if (i >= warmup) t.push_back(timer.tock_ms());
            }
            results.push_back({"4 x batch1", avg(t), med(t)});
        }
        cudaDeviceSynchronize();

        // ==================== 1x batch=4 ====================
        {
            arena.reset();
            engine.setInputDimensions(nvinfer1::Dims4{4, 3, 640, 640});
            // setInputDimensions already binds output tensors; setupTensors is NOT needed,
            // calling it again would double-allocate memory in the bump arena.
            // engine.setupTensors();

            std::vector<cv::Mat> images(4, img);
            CudaStream sb;
            PreprocessContext pctx;
            float* d_batch = static_cast<float*>(engine.getInputDevicePtr());
            const int plane = 3 * 640 * 640;
            std::vector<double> t;
            nvinfer1::Dims od = engine.getOutputDims();
            std::vector<int> os(od.d, od.d + od.nbDims);
            std::vector<float> output;

            for (int i = 0; i < warmup + iters; ++i) {
                timer.tick();
                for (int b = 0; b < 4; ++b)
                    preprocess_yolo_gpu(images[b], d_batch + b * plane, pctx, sb);
                engine.inferFromDevice(d_batch, output, sb);
                for (int b = 0; b < 4; ++b)
                    postprocess_yolo11(output, os, images[b].cols, images[b].rows, 640, 0.25f, 0.45f, b);
                if (i >= warmup) t.push_back(timer.tock_ms());
            }
            results.push_back({"1 x batch4", avg(t), med(t)});
        }

        std::cout << " done!\n\n";
        printf("  %-12s  %8s   %8s\n", "", " avg", " med");
        printf("  %-12s  %8s   %8s\n", "------------", "   --------", "--------");
        for (auto& r : results)
            printf("  %-12s  %7.2f ms  %7.2f ms\n", r.label, r.avg, r.med);
        std::cout << "\n  (4 x batch1 and 1 x batch4 = total for 4 images)\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
