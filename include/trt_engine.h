#pragma once
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <memory>
#include <vector>
#include <string>
#include "arena.h"
#include "cuda_utils.h"

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << "[TRT] " << msg << std::endl;
        }
    }
};

extern Logger gLogger;

struct TrtDeleter {
    void operator()(nvinfer1::IRuntime* ptr) const { delete ptr; }
    void operator()(nvinfer1::ICudaEngine* ptr) const { delete ptr; }
    void operator()(nvinfer1::IExecutionContext* ptr) const { delete ptr; }
};

class TrtEngine {
public:
    explicit TrtEngine(const std::string& engine_path, GPUMemoryArena* arena);
    ~TrtEngine() = default;

    TrtEngine(TrtEngine&&) = default;
    TrtEngine& operator=(TrtEngine&&) = default;
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    bool infer(const std::vector<float>& input, std::vector<float>& output,
               cudaStream_t stream = 0);

    bool inferFromDevice(const float* d_input, std::vector<float>& output,
                         cudaStream_t stream = 0);

    bool inferAsync(const std::vector<float>& input, cudaStream_t stream);
    bool fetchOutput(std::vector<float>& output, cudaStream_t stream);

    bool setInputDimensions(const nvinfer1::Dims& dims, const std::string& tensor_name = "");

    nvinfer1::Dims getInputDims() const;
    nvinfer1::Dims getOutputDims() const;

    void* getInputDevicePtr() const { return tensors_.empty() ? nullptr : tensors_[0].device_ptr; }

    int getNbIOTensors() const { return engine_->getNbIOTensors(); }
    const char* getIOTensorName(int index) const { return engine_->getIOTensorName(index); }
    bool isInput(const std::string& name) const;

private:
    std::unique_ptr<ArenaTrtAllocator> trt_allocator_;
    std::unique_ptr<nvinfer1::IRuntime, TrtDeleter> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine, TrtDeleter> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext, TrtDeleter> context_;
    GPUMemoryArena* arena_;

    struct TensorInfo {
        std::string name;
        void* device_ptr;
        size_t bytes;
        bool is_input;
    };
    std::vector<TensorInfo> tensors_;

    bool setupTensors();
};
