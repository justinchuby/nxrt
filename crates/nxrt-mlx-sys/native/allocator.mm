#include "mlx/allocator.h"
#include "mlx/mlx.h"
#include "primitive.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#import <objc/runtime.h>
#include <stdexcept>
#include <utility>

@interface NXRTNativeFundingOwner : NSObject {
@private
  void *grant_;
  NxrtMlxRelease release_;
}
- (instancetype)initWithGrant:(void *)grant release:(NxrtMlxRelease)release;
@end
@implementation NXRTNativeFundingOwner
- (instancetype)initWithGrant:(void *)grant release:(NxrtMlxRelease)release {
  self = [super init];
  if (self) {
    grant_ = grant;
    release_ = release;
  }
  return self;
}
- (void)dealloc {
  if (grant_)
    release_(grant_);
}
@end

static char funding_key;
static void message(char *out, size_t n, const char *text) noexcept {
  if (out && n)
    std::snprintf(out, n, "%s", text);
}
class Owner {
public:
  Owner(void *context, NxrtMlxRelease release)
      : context_(context), release_(release) {}
  Owner(Owner &&other) noexcept
      : context_(std::exchange(other.context_, nullptr)),
        release_(other.release_) {}
  Owner(const Owner &) = delete;
  Owner &operator=(const Owner &) = delete;
  void disarm() noexcept { context_ = nullptr; }
  ~Owner() {
    if (context_)
      release_(context_);
  }

private:
  void *context_;
  NxrtMlxRelease release_;
};
using mlx::core::allocator::Buffer;
class BorrowedSource final : public mlx::core::allocator::Allocator {
public:
  BorrowedSource(NXRTNativeFundingOwner *owner, void *buffer)
      : owner_(owner), buffer_(buffer) {}
  Buffer malloc(size_t) override {
    throw std::runtime_error("borrowed source cannot allocate workspace; use "
                             "the operation's explicit Step scope");
  }
  void free(Buffer) override { std::terminate(); }
  size_t size(Buffer buffer) const override {
    if (buffer.ptr() != buffer_)
      throw std::runtime_error(
          "borrowed buffer does not belong to its retained origin");
    return ((__bridge id<MTLBuffer>)buffer.ptr()).length;
  }

private:
  [[maybe_unused]] NXRTNativeFundingOwner *owner_;
  void *buffer_;
};

class Scoped final : public mlx::core::allocator::Allocator {
public:
  Scoped(NxrtMlxAllocator api, Owner owner)
      : api_(api), owner_(std::move(owner)) {}
  Buffer malloc(size_t bytes) override {
    auto ptr = api_.allocate(api_.state, bytes);
    if (bytes && !ptr)
      throw std::runtime_error("Metal scoped arena exhausted; increase the "
                               "explicit whole-operation capacity");
    return Buffer(ptr);
  }
  void free(Buffer buffer) override {
    if (buffer.ptr())
      api_.recycle(api_.state, buffer.ptr());
  }
  size_t size(Buffer buffer) const override {
    return nxrt_mlx_buffer_size(buffer.ptr());
  }

private:
  NxrtMlxAllocator api_;
  Owner owner_;
};

int nxrt_mlx_scope(NxrtMlxAllocator api, void (*call)(void *), void *data,
                   char *error, size_t n) {
  @autoreleasepool {
    Owner owner(api.state, api.release);
    try {
      auto loan = std::make_shared<Scoped>(api, std::move(owner));
      mlx::core::allocator::ScopedAllocator scope(loan);
      call(data);
      return 0;
    } catch (const std::exception &e) {
      message(error, n, e.what());
    } catch (...) {
      message(error, n, "cannot activate the MLX scoped allocator");
    }
    return 4;
  }
}
int nxrt_mlx_heap_layout(size_t requested, size_t *size, size_t *alignment) {
  @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    if (!device || !device.hasUnifiedMemory)
      return 1;
    auto need = [device
        heapBufferSizeAndAlignWithLength:requested
                                 options:
                                     MTLResourceStorageModeShared |
                                     MTLResourceHazardTrackingModeUntracked];
    *size = need.size;
    *alignment = need.align;
    return 0;
  }
}
void *nxrt_mlx_heap(size_t bytes, void *grant, NxrtMlxRelease release,
                    char *error, size_t n) {
  @autoreleasepool {
    Owner guard(grant, release);
    auto funding = [[NXRTNativeFundingOwner alloc] initWithGrant:grant
                                                         release:release];
    if (!funding) {
      message(error, n, "native funding owner allocation failed");
      return nullptr;
    }
    guard.disarm();
    auto descriptor = [[MTLHeapDescriptor alloc] init];
    descriptor.size = bytes;
    descriptor.storageMode = MTLStorageModeShared;
    descriptor.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    auto heap =
        [MTLCreateSystemDefaultDevice() newHeapWithDescriptor:descriptor];
    if (!heap || heap.size > bytes) {
      message(error, n, "Metal refused the admitted arena capacity");
      return nullptr;
    }
    objc_setAssociatedObject(heap, &funding_key, funding,
                             OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return (__bridge_retained void *)heap;
  }
}
void *nxrt_mlx_buffer(void *p, size_t bytes) {
  @autoreleasepool {
    auto heap = (__bridge id<MTLHeap>)p;
    auto buffer =
        [heap newBufferWithLength:bytes
                          options:MTLResourceStorageModeShared |
                                  MTLResourceHazardTrackingModeUntracked];
    if (buffer)
      objc_setAssociatedObject(buffer, &funding_key,
                               objc_getAssociatedObject(heap, &funding_key),
                               OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return (__bridge_retained void *)buffer;
  }
}
size_t nxrt_mlx_buffer_size(void *p) {
  return ((__bridge id<MTLBuffer>)p).length;
}
void nxrt_mlx_release_object(void *p) {
  @autoreleasepool {
    (void)(__bridge_transfer id)p;
  }
}

int nxrt_mlx_borrow(mlx_array array, void *data, size_t length,
                    size_t element_offset, void *owned, NxrtMlxRelease release,
                    char *error, size_t n) {
  @autoreleasepool {
    Owner guard(owned, release);
    try {
      auto &prototype = *static_cast<mlx::core::array *>(array.ctx);
      auto device = MTLCreateSystemDefaultDevice();
      if (!device || !device.hasUnifiedMemory ||
          length > device.maxBufferLength)
        return 1;
      auto owner = [[NXRTNativeFundingOwner alloc] initWithGrant:owned
                                                         release:release];
      if (!owner)
        throw std::bad_alloc();
      guard.disarm();
      auto buffer =
          [device newBufferWithBytesNoCopy:data
                                    length:length
                                   options:MTLResourceStorageModeShared
                               deallocator:nil];
      if (!buffer)
        return 1;
      objc_setAssociatedObject(buffer, &funding_key, owner,
                               OBJC_ASSOCIATION_RETAIN_NONATOMIC);
      // MLX Data and the in-flight MTLBuffer each retain the same original
      // allocation.
      void *raw = (__bridge void *)buffer;
      auto origin = std::make_shared<BorrowedSource>(owner, raw);
      auto deleter = [buffer](Buffer) mutable {
        @autoreleasepool {
          buffer = nil;
        }
      };
      mlx::core::array imported(
          mlx::core::allocator::Data(Buffer(raw), std::move(deleter), origin),
          prototype.shape(), prototype.dtype());
      imported.copy_shared_buffer(imported, imported.strides(),
                                  imported.flags(), imported.size(),
                                  element_offset);
      prototype = std::move(imported);
      return 0;
    } catch (const std::exception &e) {
      message(error, n, e.what());
    } catch (...) {
      message(error, n, "cannot import retained Metal backing");
    }
    return 4;
  }
}
