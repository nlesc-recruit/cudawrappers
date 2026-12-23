#include <array>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <cudawrappers/cu.hpp>

TEST_CASE("Test cu::Device", "[device]") {
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);

  SECTION("Test Device.getName", "[device]") {
    const std::string name = device.getName();
    std::cout << "Device name: " << name << std::endl;
    CHECK(name.size() > 0);
  }

  SECTION("Test Device.getArch", "[device]") {
    const std::string arch = device.getArch();
    std::cout << "Device arch: " << arch << std::endl;
    CHECK(arch.size() > 0);
  }

  SECTION("Test device.totalMem", "[device]") {
    const size_t total_mem = device.totalMem();
    std::cout << "Device total memory: " << (total_mem / (1024 * 1024))
              << " bytes" << std::endl;
    CHECK(total_mem > 0);
  }

  SECTION("Test Device.getOrdinal", "[device]") {
    const int dev_ordinal = device.getOrdinal();
    CHECK(dev_ordinal >= 0);
  }

  SECTION("Test Device.getComputeCapability", "[device]") {
    int major;
    int minor;
    device.getComputeCapability(major, minor);
    CHECK(major >= 0);
    CHECK(minor >= 0);
  }

  SECTION("Test Device.getPCIBusId and Device.getByPCIBusId", "[device]") {
    const std::string pciBusId = device.getPCIBusId();
    CHECK(pciBusId.size() > 0);

    const cu::Device deviceByPci = cu::Device::getByPCIBusId(pciBusId);
    CHECK(deviceByPci.getOrdinal() == device.getOrdinal());
    CHECK(deviceByPci.getName() == device.getName());
  }

#if !defined(__HIP__)
  SECTION("Test Device.getTexture1DLinearMaxWidth", "[device]") {
    const size_t maxWidth =
        device.getTexture1DLinearMaxWidth(CU_AD_FORMAT_UNSIGNED_INT8, 1);
    CHECK(maxWidth > 0);
  }
#endif

  SECTION("Test Device memory pool APIs", "[device]") {
    if (!device.getAttribute(CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)) {
      WARN("Device does not support memory pools");
      return;
    }

    CUmemoryPool pool{};
    device.getDefaultMemPool(pool);
    CHECK(pool != 0);

    device.getMemPool(pool);
    device.setMemPool(pool);
  }

#if !defined(__HIP__)
  SECTION("Test Device.getExecAffinitySupport", "[device]") {
    int pi = 0;
    device.getExecAffinitySupport(pi, CU_EXEC_AFFINITY_TYPE_SM_COUNT);
    CHECK(pi >= 0);
  }

  SECTION("Test Device.getProperties", "[device]") {
    CUdevprop properties;
    device.getProperties(properties);
    CHECK(properties.maxThreadsPerBlock > 0);
    CHECK(properties.clockRate > 0);
  }
#endif
}

TEST_CASE("Test context::getDevice", "[device]") {
  cu::init();

  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);

  SECTION("Test getName from context") {
    CHECK(device.getName() == context.getCurrent().getDevice().getName());
  }
}

TEST_CASE("Test copying cu::DeviceMemory and cu::HostMemory using cu::Stream",
          "[memcpy]") {
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);

  SECTION("Test copying a std::array to the device and back") {
    const std::array<int, 3> src = {1, 2, 3};
    std::array<int, 3> tgt = {0, 0, 0};
    const size_t size = sizeof(src);

    cu::DeviceMemory mem(size);

    cu::Stream stream;
    stream.memcpyHtoDAsync(mem, src.data(), size);
    stream.memcpyDtoHAsync(tgt.data(), mem, size);
    stream.synchronize();

    CHECK(src == tgt);
  }

  SECTION("Test copying a 2D std::array to the device and back") {
    const std::array<std::array<int, 3>, 3> src = {
        {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}};
    std::array<std::array<int, 3>, 3> tgt = {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};
    const size_t width = 3 * sizeof(int);
    const size_t height = 3;
    const size_t pitch = width;

    cu::DeviceMemory mem(pitch * height);

    cu::Stream stream;
    stream.memcpyHtoD2DAsync(mem, pitch, src.data(), pitch, width, height);
    stream.memcpyDtoH2DAsync(tgt.data(), pitch, mem, pitch, width, height);
    stream.synchronize();

    CHECK(src == tgt);
  }

  SECTION("Test copying HostMemory to the device and back") {
    const size_t N = 3;
    const size_t size = N * sizeof(int);
    cu::HostMemory src(size);
    cu::HostMemory tgt(size);

    // Populate the memory with values
    int* const src_ptr = static_cast<int*>(src);
    int* const tgt_ptr = static_cast<int*>(tgt);
    for (int i = 0; i < N; i++) {
      src_ptr[i] = i;
      tgt_ptr[i] = 0;
    }
    cu::DeviceMemory mem(size);

    cu::Stream stream;
    stream.memcpyHtoDAsync(mem, src, size);
    stream.memcpyDtoHAsync(tgt, mem, size);
    stream.synchronize();

    CHECK(!static_cast<bool>(memcmp(src, tgt, size)));
  }

  SECTION("Test copying unmanaged HostMemory to the device and back") {
    const size_t N = 3;
    const size_t size = N * sizeof(int);

    std::vector<int> src_data = {1, 2, 3};
    std::vector<int> tgt_data(N, 0);

    cu::DeviceMemory mem(size);
    cu::Stream stream;

    {
      cu::UnmanagedMemory src(src_data.data(), size);
      cu::UnmanagedMemory tgt(tgt_data.data(), size);

      stream.memcpyHtoDAsync(mem, src, size);
      stream.memcpyDtoHAsync(tgt, mem, size);
      stream.synchronize();
    }

    // HostMemory objects are now destroyed; the underlying data must still be
    // valid.
    CHECK(src_data == tgt_data);
  }

  SECTION("Test copying 2D HostMemory to the device and back") {
    const size_t width = 3 * sizeof(int);
    const size_t height = 3;
    const size_t pitch = width;
    const size_t size = pitch * height;
    cu::HostMemory src(size);
    cu::HostMemory tgt(size);

    // Populate the 2D memory with values
    int* const src_ptr = static_cast<int*>(src);
    int* const tgt_ptr = static_cast<int*>(tgt);
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < 3; ++x) {
        src_ptr[y * 3 + x] = y * 3 + x + 1;
        tgt_ptr[y * 3 + x] = 0;
      }
    }

    cu::DeviceMemory mem(size);
    cu::Stream stream;

    stream.memcpyHtoD2DAsync(mem, pitch, src, pitch, width, height);
    stream.memcpyDtoH2DAsync(tgt, pitch, mem, pitch, width, height);
    stream.synchronize();

    CHECK(static_cast<bool>(memcmp(src, tgt, size)) == 0);
  }
}

TEST_CASE("Test cu::DeviceMemory", "[devicememory]") {
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);

  SECTION("Test zeroing cu::DeviceMemory asynchronously") {
    const size_t N = 3;
    const size_t size = N * sizeof(int);
    cu::HostMemory src(size);
    cu::HostMemory tgt(size);

    // Populate the memory with values
    int* const src_ptr = static_cast<int*>(src);
    int* const tgt_ptr = static_cast<int*>(tgt);
    for (int i = 0; i < N; i++) {
      src_ptr[i] = i;
      tgt_ptr[i] = 0;
    }
    cu::DeviceMemory mem(size);

    cu::Stream stream;
    stream.memcpyHtoDAsync(mem, src, size);
    stream.zero(mem, size);
    stream.memcpyDtoHAsync(tgt, mem, size);
    stream.synchronize();

    CHECK(static_cast<bool>(memcmp(src, tgt, size)));
  }

  SECTION("Test zeroing cu::DeviceMemory synchronously") {
    const size_t N = 3;
    const size_t size = N * sizeof(int);
    cu::HostMemory src(size);
    cu::HostMemory tgt(size);

    // Populate the memory with values
    int* const src_ptr = static_cast<int*>(src);
    int* const tgt_ptr = static_cast<int*>(tgt);
    for (int i = 0; i < N; i++) {
      src_ptr[i] = i;
      tgt_ptr[i] = 0;
    }
    cu::DeviceMemory mem(size);

    cu::Stream stream;
    stream.memcpyHtoDAsync(mem, src, size);
    stream.synchronize();
    mem.zero(size);
    stream.memcpyDtoHAsync(tgt, mem, size);
    stream.synchronize();

    CHECK(static_cast<bool>(memcmp(src, tgt, size)));
  }

  SECTION("Test cuPointerSetAttribute") {
    const size_t size = 256;
    cu::DeviceMemory mem(size);
    unsigned int syncMemOps = 1;

    CHECK_NOTHROW(cu::pointerSetAttribute(
        &syncMemOps, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, mem));
  }

  SECTION("Test cu::DeviceMemory memcpy asynchronously") {
    const size_t N = 3;
    const size_t size = N * sizeof(int);

    std::vector<int> data_in(size);
    std::vector<int> data_out(size);

    for (size_t i = 0; i < N; i++) {
      data_in[i] = i + 1;
      data_out[i] = 0;
    }

    cu::HostMemory src(data_in.data(), size, 0);
    cu::HostMemory tgt(data_out.data(), size, 0);

    cu::DeviceMemory mem(size);
    cu::Stream stream;

    stream.memcpyHtoDAsync(mem, src, size);
    stream.memcpyDtoHAsync(tgt, mem, size);
    stream.synchronize();

    CHECK(data_in == data_out);
  }

  SECTION("Test cu::DeviceMemory with CU_MEMORYTYPE_DEVICE as host pointer") {
    cu::DeviceMemory mem(sizeof(float), CU_MEMORYTYPE_DEVICE, 0);
    const float* ptr;
    CHECK_NOTHROW(ptr = mem);
  }

  SECTION("Test cu::DeviceMemory with CU_MEMORYTYPE_UNIFIED as host pointer") {
    cu::DeviceMemory mem(sizeof(float), CU_MEMORYTYPE_UNIFIED,
                         CU_MEM_ATTACH_GLOBAL);
    float* ptr = mem;
    CHECK_NOTHROW(ptr[0] = 42.f);
  }

  SECTION("Test cu::DeviceMemory with invalid CUmemorytype") {
    const size_t size = 1024;
    CHECK_THROWS(cu::DeviceMemory(size, CU_MEMORYTYPE_ARRAY));
    CHECK_THROWS(cu::DeviceMemory(size, CU_MEMORYTYPE_HOST));
  }

  SECTION("Test cu::DeviceMemory with CU_MEMORYTYPE_DEVICE and flags") {
    const size_t size = 1024;
    CHECK_NOTHROW(cu::DeviceMemory(size, CU_MEMORYTYPE_DEVICE, 0));
    CHECK_THROWS(
        cu::DeviceMemory(size, CU_MEMORYTYPE_DEVICE, CU_MEM_ATTACH_GLOBAL));
    CHECK_THROWS(
        cu::DeviceMemory(size, CU_MEMORYTYPE_DEVICE, CU_MEM_ATTACH_HOST));
  }

  SECTION("Test cu::DeviceMemory offset") {
    const size_t size = 1024;
    const size_t offset = 512;
    const size_t slice_size = 512;
    cu::DeviceMemory mem(size);
    CHECK_NOTHROW(cu::DeviceMemory(mem, offset, slice_size));
  }

  SECTION("Test cu::DeviceMemory invalid offset") {
    const size_t size = 1024;
    const size_t offset = 512;
    const size_t slice_size = 1024;
    cu::DeviceMemory mem(size);
    CHECK_THROWS(cu::DeviceMemory(mem, offset, slice_size));
  }
}

using TestTypes = std::tuple<unsigned char, unsigned short, unsigned int>;
TEMPLATE_LIST_TEST_CASE("Test memset 1D", "[memset]", TestTypes) {
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);

  SECTION("Test memset cu::DeviceMemory asynchronously") {
    const size_t N = 3;
    const size_t size = N * sizeof(TestType);
    cu::HostMemory a(size);
    cu::HostMemory b(size);
    TestType value = 0xAA;

    // Populate the memory with values
    TestType* const a_ptr = static_cast<TestType*>(a);
    TestType* const b_ptr = static_cast<TestType*>(b);
    for (int i = 0; i < N; i++) {
      a_ptr[i] = 0;
      b_ptr[i] = value;
    }
    cu::DeviceMemory mem(size);

    cu::Stream stream;
    stream.memcpyHtoDAsync(mem, a, size);
    stream.memsetAsync(mem, value, N);
    stream.memcpyDtoHAsync(b, mem, size);
    stream.synchronize();

    CHECK(static_cast<bool>(memcmp(a, b, size)));
  }

  SECTION("Test zeroing cu::DeviceMemory synchronously") {
    const size_t N = 3;
    const size_t size = N * sizeof(TestType);
    cu::HostMemory a(size);
    cu::HostMemory b(size);
    TestType value = 0xAA;

    // Populate the memory with values
    TestType* const a_ptr = static_cast<TestType*>(a);
    TestType* const b_ptr = static_cast<TestType*>(b);
    for (int i = 0; i < N; i++) {
      a_ptr[i] = 0;
      b_ptr[i] = value;
    }
    cu::DeviceMemory mem(size);

    cu::Stream stream;
    stream.memcpyHtoDAsync(mem, a, size);
    stream.synchronize();
    mem.memset(value, N);
    stream.memcpyDtoHAsync(b, mem, size);
    stream.synchronize();

    CHECK(static_cast<bool>(memcmp(a, b, size)));
  }
}

using TestTypes = std::tuple<unsigned char, unsigned short, unsigned int>;
TEMPLATE_LIST_TEST_CASE("Test memset 2D", "[memset]", TestTypes) {
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);

  SECTION("Test memset2D cu::DeviceMemory asynchronously") {
    const size_t width = 3;
    const size_t height = 3;
    const size_t pitch = width * sizeof(TestType);
    const size_t size = pitch * height;
    cu::HostMemory a(size);
    cu::HostMemory b(size);
    TestType value = 0xAA;

    // Populate the memory with initial values
    TestType* const a_ptr = static_cast<TestType*>(a);
    TestType* const b_ptr = static_cast<TestType*>(b);
    for (int i = 0; i < width * height; i++) {
      a_ptr[i] = 0;
      b_ptr[i] = value;
    }

    cu::DeviceMemory mem(size);
    cu::Stream stream;

    // Perform the 2D memory operations
    stream.memcpyHtoD2DAsync(mem, pitch, b, pitch, width, height);
    stream.memset2DAsync(mem, value, pitch, width, height);
    stream.memcpyDtoH2DAsync(b, pitch, mem, pitch, width, height);

    CHECK(static_cast<bool>(memcmp(a, b, size)));
  }

  SECTION("Test zeroing cu::DeviceMemory synchronously in 2D") {
    const size_t width = 3;
    const size_t height = 3;
    const size_t pitch = width * sizeof(TestType);
    const size_t size = pitch * height;
    cu::HostMemory a(size);
    cu::HostMemory b(size);
    TestType value = 0xAA;

    // Populate the memory with initial values
    TestType* const a_ptr = static_cast<TestType*>(a);
    TestType* const b_ptr = static_cast<TestType*>(b);
    for (int i = 0; i < width * height; i++) {
      a_ptr[i] = 0;
      b_ptr[i] = value;
    }

    cu::DeviceMemory mem(size);
    cu::Stream stream;

    // Perform the 2D memory operations
    stream.memcpyHtoD2DAsync(mem, pitch, b, pitch, width, height);
    stream.synchronize();
    mem.memset2D(value, pitch, width, height);
    stream.memcpyDtoH2DAsync(b, pitch, mem, pitch, width, height);
    stream.synchronize();

    CHECK(static_cast<bool>(memcmp(a, b, size)));
  }
}

TEST_CASE("Test cu::Event", "[event]") {
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);
  cu::Stream stream;
  cu::Event start;
  cu::Event end;
  constexpr unsigned int record_flags = 0;

  SECTION("Test Event::record(Stream&, unsigned int)") {
    context.setCurrent();
    start.record(stream, record_flags);
    end.record(stream, record_flags);
    stream.synchronize();
    CHECK(end.elapsedTime(start) >= 0.0f);
  }

  SECTION("Test Stream::record(Event&, unsigned int)") {
    context.setCurrent();
    stream.record(start, record_flags);
    stream.record(end, record_flags);
    stream.synchronize();
    CHECK(end.elapsedTime(start) >= 0.0f);
  }
}

#if !defined(__HIP__)
TEST_CASE("Test cu::GreenContext", "[greencontext]") {
  cu::init();

  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);
  context.setCurrent();

  CUdevResource input{};
  device.getDevResource(input, CU_DEV_RESOURCE_TYPE_SM);

  unsigned int nbGroups = 1;
  auto minCount = static_cast<unsigned int>(input.sm.smCount * 0.4f);
  std::array<CUdevResource, 2> resources{};
#if CUDA_VERSION >= 13010
  CHECK_NOTHROW(cu::devSmResourceSplitByCount(&resources[0], &nbGroups, &input,
                                              &resources[1], 0, minCount));
#endif

  CUdevResourceDesc desc{};
  CHECK_NOTHROW(cu::devResourceGenerateDesc(&desc, &resources[0], 1));

  cu::GreenContext greenContext(desc, device, CU_GREEN_CTX_DEFAULT_STREAM);
  cu::Context greenContextBase = greenContext;
  greenContextBase.setCurrent();

  cu::Stream stream = greenContext.createStream(CU_STREAM_NON_BLOCKING, 0);

  const size_t size = 1024;
  cu::DeviceMemory a(size);
  cu::HostMemory b(size);

  CHECK_NOTHROW(cu::memcpyHtoD(a, b, size));
  CHECK_NOTHROW(stream.memcpyHtoDAsync(a, b, size));
  CHECK_NOTHROW(stream.synchronize());
}
#endif

TEST_CASE("Test cu::Stream", "[stream]") {
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);
  cu::Stream stream;

  SECTION("Test memAllocAsync") {
    context.setCurrent();
    const size_t size = 1024;
    cu::DeviceMemory mem = stream.memAllocAsync(size);
    CHECK(mem.size() == size);
    CHECK_NOTHROW(stream.memFreeAsync(mem));
    CHECK_NOTHROW(stream.synchronize());
  }

  SECTION("Test launchHostFunc") {
    int value = 0;
    stream.launchHostFunc(
        +[](void* data) { *static_cast<int*>(data) = 42; }, &value);
    stream.synchronize();
    CHECK(value == 42);
  }
}

#if !defined(__HIP__)

TEST_CASE("Pointer: pointerGetAttribute", "[pointer]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::DeviceMemory devMem(static_cast<size_t>(1024));
  CUdeviceptr ptr = static_cast<CUdeviceptr>(devMem);
  try {
    CUdeviceptr base{};
    cu::pointerGetAttribute(&base, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, ptr);
    CHECK(base > 0);
  } catch (const std::exception& e) {
    WARN("pointerGetAttribute failed: " << e.what());
  }
}

TEST_CASE("Pointer: pointerGetAttributes", "[pointer]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::DeviceMemory devMem(static_cast<size_t>(1024));
  CUdeviceptr ptr = static_cast<CUdeviceptr>(devMem);
  CUpointer_attribute attr = CU_POINTER_ATTRIBUTE_MEMORY_TYPE;
  unsigned int memType = 0;
  void* dataPtr = &memType;
  void** dataArr = &dataPtr;
  cu::pointerGetAttributes(1, &attr, dataArr, ptr);
  CHECK(memType != 0);
}

TEST_CASE("Context: getStreamPriorityRange", "[context][stream]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  int leastPriority{};
  int greatestPriority{};
  context.getStreamPriorityRange(leastPriority, greatestPriority);
  CHECK(leastPriority >= greatestPriority);
}

TEST_CASE("Stream: getFlags and getPriority", "[stream]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::Stream stream(CU_STREAM_DEFAULT);
  unsigned int flags = stream.getFlags();
  CHECK(flags == CU_STREAM_DEFAULT);

  int priority = stream.getPriority();
  CHECK(priority <= 0);
  stream.synchronize();
}

TEST_CASE("Stream: getStreamId", "[stream]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::Stream stream;
  CHECK(stream.getStreamId() > 0);
}

TEST_CASE("Stream: isCapturing", "[stream]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::Stream stream(CU_STREAM_DEFAULT);
  CHECK(stream.isCapturing() == CU_STREAM_CAPTURE_STATUS_NONE);
  stream.synchronize();
}

TEST_CASE("Stream: beginCapture and endCapture", "[stream]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::Stream stream(CU_STREAM_DEFAULT);
  cu::DeviceMemory devMem(static_cast<size_t>(1024));

  stream.beginCapture();
  CHECK(stream.isCapturing() == CU_STREAM_CAPTURE_STATUS_ACTIVE);

  CUdeviceptr ptr = static_cast<CUdeviceptr>(devMem);
  int zero = 0;
  stream.memcpyHtoDAsync(ptr, &zero, sizeof(int));
  CUgraph graph = stream.endCapture();
  CHECK(graph != CUgraph{});
}

TEST_CASE("Stream: writeValue64 and waitValue64", "[stream]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::Stream stream;
  cu::DeviceMemory devMem(static_cast<size_t>(8));
  CUdeviceptr ptr = static_cast<CUdeviceptr>(devMem);

  stream.writeValue64(ptr, 42, 0);
  stream.waitValue64(ptr, 42, CU_STREAM_WAIT_VALUE_GEQ);
  stream.synchronize();

  unsigned long long value = 0;
  stream.memcpyDtoHAsync(&value, ptr, sizeof(value));
  stream.synchronize();
  CHECK(value == 42);
}

TEST_CASE("Stream: memcpyDtoDAsync", "[stream][memcpy]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::Stream stream;
  size_t count = 128;
  std::vector<int> src(count);
  std::iota(src.begin(), src.end(), 0);

  cu::DeviceMemory srcMem(count * sizeof(int));
  cu::DeviceMemory dstMem(count * sizeof(int));

  stream.memcpyHtoDAsync(srcMem, src.data(), count * sizeof(int));
  stream.memcpyDtoDAsync(dstMem, srcMem, count * sizeof(int));
  stream.synchronize();

  std::vector<int> result(count, 0);
  stream.memcpyDtoHAsync(result.data(), dstMem, count * sizeof(int));
  stream.synchronize();
  CHECK(result == src);
}

TEST_CASE("Device: primaryContext operations", "[device][context]") {
  cu::init();
  cu::Device dev(0);

  CUcontext current{};
  cuCtxGetCurrent(&current);
  if (current == nullptr) {
    cu::Context primary = dev.primaryContext();
    CHECK(static_cast<CUcontext>(primary) != nullptr);
    dev.primaryContextRelease();
  }

  int active = -1;
  const unsigned int flags = dev.primaryContextGetFlags(active);
  (void)flags;
  const bool activeFlag = (active == 0 || active == 1);
  CHECK(activeFlag);
}

TEST_CASE("Context: getFlags and resetPersistingL2Cache", "[context]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  CHECK(context.getFlags() == CU_CTX_SCHED_BLOCKING_SYNC);
  try {
    context.resetPersistingL2Cache();
  } catch (const std::exception& e) {
    WARN("resetPersistingL2Cache failed: " << e.what());
  }
}

TEST_CASE("Context: getExecAffinity", "[context]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  try {
    CUexecAffinityParam affinity{};
    context.getExecAffinity(&affinity, CU_EXEC_AFFINITY_TYPE_SM_COUNT);
  } catch (const std::exception& e) {
    WARN("getExecAffinity unsupported here: " << e.what());
  }
}

TEST_CASE("MemPool: create and destroy", "[mempool]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::MemPool pool(dev);
  CUmemoryPool rawPool = pool;
  CHECK(rawPool != CUmemoryPool{});
}

TEST_CASE("MemPool: setAttribute and getAttribute", "[mempool]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::MemPool pool(dev);
  size_t threshold = 0;
  pool.getAttribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold);
  threshold = 1024;
  pool.setAttribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold);
  size_t readback = 0;
  pool.getAttribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &readback);
  CHECK(readback == 1024);
}

TEST_CASE("MemPool: allocFromPoolAsync and reuse", "[mempool]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::MemPool pool(dev);
  CUmemAccessDesc desc{};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = static_cast<int>(dev);
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  pool.setAccess(&desc, 1);
  cu::Stream stream;

  CUdeviceptr ptr = pool.allocFromPoolAsync(1024, stream);
  CHECK(ptr > 0);

  const int marker = 0x5a5a5a;
  stream.memcpyHtoDAsync(ptr, &marker, sizeof(marker));
  stream.synchronize();
  int readback = 0;
  stream.memcpyDtoHAsync(&readback, ptr, sizeof(readback));
  stream.synchronize();
  CHECK(readback == marker);

  pool.trimTo(0);
}

TEST_CASE("DeviceMemory: VMM reserve and granularity", "[memory][vmm]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = static_cast<int>(dev);

  size_t granularity = 0;
  cu::DeviceMemory::allocationGranularity(granularity, prop,
                                          CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  CHECK(granularity > 0);

  size_t size = granularity;
  cu::DeviceMemory va =
      cu::DeviceMemory::addressReserve(size, granularity, 0, 0);
  CHECK(static_cast<CUdeviceptr>(va) > 0);
  cu::DeviceMemory::addressFree(static_cast<CUdeviceptr>(va), size);
}

TEST_CASE("DeviceMemory: getAccess", "[memory][vmm]") {
  cu::init();
  cu::Device dev(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::DeviceMemory devMem(static_cast<size_t>(1024));
  CUmemLocation location{};
  location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  location.id = static_cast<int>(dev);
  try {
    cu::DeviceMemory::getAccess(&location, static_cast<CUdeviceptr>(devMem));
  } catch (const std::exception& e) {
    WARN("getAccess on non-VMM memory: " << e.what());
  }
}

#endif  // !defined(__HIP__)
