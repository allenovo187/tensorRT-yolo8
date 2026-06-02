#pragma once
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <iostream>

struct BlockDesc {
    size_t offset;
    size_t size;
    bool free;
};

class GPUMemoryArena {
    void* pool_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    std::vector<BlockDesc> blocks_;

public:
    explicit GPUMemoryArena(size_t size);
    ~GPUMemoryArena();

    GPUMemoryArena(GPUMemoryArena&&) noexcept;
    GPUMemoryArena& operator=(GPUMemoryArena&&) noexcept;
    GPUMemoryArena(const GPUMemoryArena&) = delete;
    GPUMemoryArena& operator=(const GPUMemoryArena&) = delete;

    void* allocate(size_t size, size_t align = 256);
    void deallocate(void* ptr);
    void reset();

    size_t capacity() const { return capacity_; }
    size_t used() const { return offset_; }
};

class ArenaTrtAllocator : public nvinfer1::IGpuAllocator {
    GPUMemoryArena* arena_;
public:
    explicit ArenaTrtAllocator(GPUMemoryArena* arena) : arena_(arena) {}

    void* allocate(uint64_t size, uint64_t alignment, uint32_t flags) noexcept override {
        return arena_->allocate(static_cast<size_t>(size), static_cast<size_t>(alignment));
    }

    bool deallocate(void* memory) noexcept override {
        return true;
    }
};
