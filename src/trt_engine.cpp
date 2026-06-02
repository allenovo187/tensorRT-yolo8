#include "trt_engine.h"
#include <fstream>
#include <iostream>
#include <cstring>
#include <algorithm>

using namespace nvinfer1;

Logger gLogger;

static std::vector<char> loadEngineFile(const std::string& fileName) {
    std::ifstream file(fileName, std::ios::binary | std::ios::ate);
    if (!file.good()) {
        throw std::runtime_error("Cannot open engine file: " + fileName);
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) {
        throw std::runtime_error("Failed to read engine file: " + fileName);
    }
    return buffer;
}

static bool hasDynamicDimension(const nvinfer1::Dims& dims) {
    for (int i = 0; i < dims.nbDims; i++) {
        if (dims.d[i] == -1) return true;
    }
    return false;
}

static bool calculateVolume(const nvinfer1::Dims& dims, size_t& volume) {
    volume = 1;
    for (int i = 0; i < dims.nbDims; i++) {
        if (dims.d[i] <= 0) {
            std::cerr << "[TrtEngine] Dimension " << i << " is " << dims.d[i]
                      << " (dynamic model requires setInputShape first)" << std::endl;
            return false;
        }
        volume *= static_cast<size_t>(dims.d[i]);
    }
    return true;
}

static void printDims(const std::string& label, const nvinfer1::Dims& dims) {
    std::cout << label << ": [";
    for (int i = 0; i < dims.nbDims; i++) {
        std::cout << dims.d[i];
        if (i < dims.nbDims - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
}

TrtEngine::TrtEngine(const std::string& engine_path, GPUMemoryArena* arena)
    : arena_(arena) {

    std::cout << "[TrtEngine] Loading engine: " << engine_path << std::endl;
    std::vector<char> engineData = loadEngineFile(engine_path);

    runtime_.reset(createInferRuntime(gLogger));
    if (!runtime_) {
        throw std::runtime_error("Failed to create runtime");
    }

    trt_allocator_ = std::make_unique<ArenaTrtAllocator>(arena_);
    runtime_->setGpuAllocator(trt_allocator_.get());

    engine_.reset(runtime_->deserializeCudaEngine(engineData.data(), engineData.size()));
    if (!engine_) {
        throw std::runtime_error("Failed to deserialize engine");
    }

    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        throw std::runtime_error("Failed to create execution context");
    }

    const char* input_name = engine_->getIOTensorName(0);
    Dims input_dims = engine_->getTensorShape(input_name);
    printDims("[TrtEngine] Engine input dims", input_dims);

    if (hasDynamicDimension(input_dims)) {
        std::cout << "[TrtEngine] Dynamic input detected, setting default shape [1,3,640,640]" << std::endl;
        Dims4 inference_shape{1, 3, 640, 640};
        if (!context_->setInputShape(input_name, inference_shape)) {
            throw std::runtime_error("Failed to set input shape");
        }
    }

    if (!setupTensors()) {
        throw std::runtime_error("Failed to setup tensors");
    }

    std::cout << "[TrtEngine] Arena used: " << arena_->used() << " / "
              << arena_->capacity() << " bytes" << std::endl;
}

bool TrtEngine::setupTensors() {
    int nb = engine_->getNbIOTensors();
    tensors_.resize(nb);

    std::cout << "[TrtEngine] Setting up " << nb << " IO tensors:" << std::endl;

    for (int i = 0; i < nb; ++i) {
        const char* name = engine_->getIOTensorName(i);
        bool is_input = (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT);
        Dims dims = context_->getTensorShape(name);

        printDims("  Tensor[" + std::to_string(i) + "] \"" +
                  std::string(name) + "\" " +
                  std::string(is_input ? "(IN)" : "(OUT)"), dims);

        size_t volume = 0;
        if (!calculateVolume(dims, volume)) {
            return false;
        }

        size_t bytes = volume * sizeof(float);
        std::cout << "    -> " << bytes << " bytes (" << bytes / 1024 << " KB)" << std::endl;

        void* ptr = arena_->allocate(bytes);
        if (!ptr) {
            std::cerr << "    -> Arena allocation failed! Need: " << bytes
                      << ", Arena remaining: " << (arena_->capacity() - arena_->used()) << std::endl;
            return false;
        }

        if (!context_->setTensorAddress(name, ptr)) {
            std::cerr << "    -> setTensorAddress failed for " << name << std::endl;
            return false;
        }

        tensors_[i] = {std::string(name), ptr, bytes, is_input};
        std::cout << "    -> Allocated from arena & bound" << std::endl;
    }
    return true;
}

bool TrtEngine::isInput(const std::string& name) const {
    return engine_->getTensorIOMode(name.c_str()) == nvinfer1::TensorIOMode::kINPUT;
}

bool TrtEngine::setInputDimensions(const nvinfer1::Dims& dims, const std::string& tensor_name) {
    std::string name = tensor_name;
    if (name.empty()) {
        name = engine_->getIOTensorName(0);
    }

    if (!context_->setInputShape(name.c_str(), dims)) {
        std::cerr << "[TrtEngine] setInputShape failed" << std::endl;
        return false;
    }

    for (auto& t : tensors_) {
        if (!t.is_input) {
            Dims out_dims = context_->getTensorShape(t.name.c_str());
            size_t volume = 0;
            if (!calculateVolume(out_dims, volume)) {
                return false;
            }
            size_t bytes = volume * sizeof(float);
            void* ptr = arena_->allocate(bytes);
            if (!ptr) {
                std::cerr << "[TrtEngine] Failed to reallocate output tensor" << std::endl;
                return false;
            }
            t.device_ptr = ptr;
            t.bytes = bytes;
            context_->setTensorAddress(t.name.c_str(), ptr);
        }
    }
    return true;
}

bool TrtEngine::infer(const std::vector<float>& input, std::vector<float>& output,
                      cudaStream_t stream) {
    auto* in_tensor = &tensors_[0];
    CUDA_CHECK(cudaMemcpyAsync(in_tensor->device_ptr, input.data(),
                               input.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    bool success = context_->enqueueV3(stream);
    if (!success) {
        std::cerr << "[TrtEngine] enqueueV3 failed" << std::endl;
        return false;
    }

    TensorInfo* out_tensor = nullptr;
    for (auto& t : tensors_) {
        if (!t.is_input) {
            out_tensor = &t;
            break;
        }
    }
    if (!out_tensor) {
        std::cerr << "[TrtEngine] No output tensor found" << std::endl;
        return false;
    }

    output.resize(out_tensor->bytes / sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(output.data(), out_tensor->device_ptr, out_tensor->bytes,
                               cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

bool TrtEngine::inferFromDevice(const float* d_input, std::vector<float>& output,
                                cudaStream_t stream) {
    auto* in_tensor = &tensors_[0];
    if (d_input != static_cast<float*>(in_tensor->device_ptr)) {
        CUDA_CHECK(cudaMemcpyAsync(in_tensor->device_ptr, d_input,
                                   in_tensor->bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    bool success = context_->enqueueV3(stream);
    if (!success) {
        std::cerr << "[TrtEngine] enqueueV3 (from device) failed" << std::endl;
        return false;
    }

    TensorInfo* out_tensor = nullptr;
    for (auto& t : tensors_) {
        if (!t.is_input) {
            out_tensor = &t;
            break;
        }
    }
    if (!out_tensor) {
        std::cerr << "[TrtEngine] No output tensor found" << std::endl;
        return false;
    }

    output.resize(out_tensor->bytes / sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(output.data(), out_tensor->device_ptr, out_tensor->bytes,
                               cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

bool TrtEngine::inferAsync(const std::vector<float>& input, cudaStream_t stream) {
    auto* in_tensor = &tensors_[0];
    CUDA_CHECK(cudaMemcpyAsync(in_tensor->device_ptr, input.data(),
                               input.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    bool success = context_->enqueueV3(stream);
    if (!success) {
        std::cerr << "[TrtEngine] enqueueV3 (async) failed" << std::endl;
        return false;
    }
    return true;
}

bool TrtEngine::fetchOutput(std::vector<float>& output, cudaStream_t stream) {
    TensorInfo* out_tensor = nullptr;
    for (auto& t : tensors_) {
        if (!t.is_input) {
            out_tensor = &t;
            break;
        }
    }
    if (!out_tensor) return false;

    output.resize(out_tensor->bytes / sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(output.data(), out_tensor->device_ptr, out_tensor->bytes,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

nvinfer1::Dims TrtEngine::getInputDims() const {
    const char* name = engine_->getIOTensorName(0);
    return context_->getTensorShape(name);
}

nvinfer1::Dims TrtEngine::getOutputDims() const {
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
            return context_->getTensorShape(name);
        }
    }
    return nvinfer1::Dims{};
}
