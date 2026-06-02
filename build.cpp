#include <iostream>
#include <fstream>
#include <NvInfer.h>
#include <NvOnnxParser.h> 

using namespace nvinfer1;

class Logger : public ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << "[TRT] " << msg << std::endl;
        }
    }
} gLogger;

int main() {
    IBuilder* builder = createInferBuilder(gLogger);
    const uint32_t flags = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    INetworkDefinition* network = builder->createNetworkV2(flags);
    IBuilderConfig* config = builder->createBuilderConfig();
    config->setFlag(BuilderFlag::kFP16);

    const char* onnx_model_path = "best-finetuned.onnx";
    auto parser = nvonnxparser::createParser(*network, gLogger);
    
    if (!parser->parseFromFile(onnx_model_path, static_cast<int>(ILogger::Severity::kWARNING))) {
        std::cerr << "解析 ONNX 失败！" << std::endl;
        return -1;
    }
    std::cout << "解析 ONNX 成功！网络层数: " << network->getNbLayers() << std::endl;
    IOptimizationProfile* profile = builder->createOptimizationProfile();
    
    profile->setDimensions(network->getInput(0)->getName(), OptProfileSelector::kMIN, Dims4{1, 3, 640, 640});
    profile->setDimensions(network->getInput(0)->getName(), OptProfileSelector::kOPT, Dims4{4, 3, 640, 640});
    profile->setDimensions(network->getInput(0)->getName(), OptProfileSelector::kMAX, Dims4{16, 3, 640, 640});
    
    config->addOptimizationProfile(profile);
    std::cout << "开始构建引擎..." << std::endl;
    
    IHostMemory* serializedModel = builder->buildSerializedNetwork(*network, *config);
    if (!serializedModel) {
        std::cerr << "构建引擎失败！" << std::endl;
        return -1;
    }
    std::cout << "引擎构建成功！" << std::endl;

    std::ofstream outfile("best-finetuned.engine", std::ios::binary);
    outfile.write(reinterpret_cast<const char*>(serializedModel->data()), serializedModel->size());
    outfile.close();
    std::cout << "成功保存为 best-finetuned.engine" << std::endl;

    delete network;
    delete config;
    return 0;
}