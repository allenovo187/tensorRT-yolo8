#include "arena.h"
#include <cstring>
#include <algorithm>

GPUMemoryArena::GPUMemoryArena(size_t size) : capacity_(size), offset_(0) {
    if (size == 0) {
        throw std::runtime_error("GPUMemoryArena: size cannot be 0");
    }
    cudaError_t err = cudaMalloc(&pool_, size);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("GPUMemoryArena: cudaMalloc failed - ") + cudaGetErrorString(err));
    }
    blocks_.push_back({0, size, true});
}

GPUMemoryArena::~GPUMemoryArena() {
    if (pool_) {
        cudaFree(pool_);
        pool_ = nullptr;
    }
}

GPUMemoryArena::GPUMemoryArena(GPUMemoryArena&& other) noexcept
    : pool_(other.pool_), capacity_(other.capacity_), offset_(other.offset_),
      blocks_(std::move(other.blocks_)) {
    other.pool_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
}

GPUMemoryArena& GPUMemoryArena::operator=(GPUMemoryArena&& other) noexcept {
    if (this != &other) {
        if (pool_) cudaFree(pool_);
        pool_ = other.pool_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        blocks_ = std::move(other.blocks_);
        other.pool_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
    }
    return *this;
}

void* GPUMemoryArena::allocate(size_t size, size_t align) {
    if (size == 0) return nullptr;

    size_t aligned_size = (size + align - 1) / align * align;

    size_t current_addr = reinterpret_cast<size_t>(pool_) + offset_;
    size_t aligned_addr = (current_addr + align - 1) / align * align;
    size_t padding = aligned_addr - current_addr;
    size_t new_offset = offset_ + padding + aligned_size;

    if (new_offset > capacity_) {
        std::cerr << "[Arena] Allocation failed: need " << aligned_size
                  << " bytes, but only " << (capacity_ - offset_) << " bytes remaining" << std::endl;
        return nullptr;
    }

    void* ptr = static_cast<char*>(pool_) + offset_ + padding;
    offset_ = new_offset;

    blocks_.push_back({offset_ - aligned_size, aligned_size, false});

    return ptr;
}

void GPUMemoryArena::deallocate(void* ptr) {
    if (!ptr) return;

    for (auto& block : blocks_) {
        if (static_cast<char*>(pool_) + block.offset == ptr) {
            block.free = true;
            break;
        }
    }
}

void GPUMemoryArena::reset() {
    offset_ = 0;
    blocks_.clear();
    blocks_.push_back({0, capacity_, true});
}
