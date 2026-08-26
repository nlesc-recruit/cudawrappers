#include <array>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <cudawrappers/cu.hpp>

#if !defined(__HIP__) && !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

// Common CUDA test state: device 0 with a blocking-synchronising context,
// made current unless set_current is false.
struct DeviceFixture {
  explicit DeviceFixture(bool set_current = true)
      : dev(initialise_cuda(0)), context(CU_CTX_SCHED_BLOCKING_SYNC, dev) {
    if (set_current) {
      context.setCurrent();
    }
  }

  DeviceFixture(const DeviceFixture &) = delete;
  DeviceFixture &operator=(const DeviceFixture &) = delete;

  // Returns the ordinal after initialising CUDA, so the member initialiser
  // below guarantees cu::init() runs before the device is created.
  static unsigned int initialise_cuda(unsigned int ordinal) {
    cu::init();
    return ordinal;
  }

  cu::Device dev;
  cu::Context context;
};

// Fills src with 0..n-1 and zeroes tgt.
void fill_counting(int *const src, int *const tgt, const size_t n) {
  for (size_t i = 0; i < n; i++) {
    src[i] = i;
    tgt[i] = 0;
  }
}

// Zeroes a and fills b with value.
template <typename T>
void fill_values(T *const a, T *const b, const size_t n, const T value) {
  for (size_t i = 0; i < n; i++) {
    a[i] = 0;
    b[i] = value;
  }
}

// Round-trips src through mem: copy to the device, run op, copy back to tgt
// and synchronise.
template <class Op>
void round_trip(cu::Stream &stream, cu::DeviceMemory &mem, cu::HostMemory &src,
                cu::HostMemory &tgt, const size_t size, Op &&op) {
  stream.memcpyHtoDAsync(mem, src, size);
  op();
  stream.memcpyDtoHAsync(tgt, mem, size);
  stream.synchronize();
}

// 2D variant of round_trip.
template <class Op>
void round_trip_2d(cu::Stream &stream, cu::DeviceMemory &mem,
                   cu::HostMemory &src, cu::HostMemory &tgt, const size_t pitch,
                   const size_t width, const size_t height, Op &&op) {
  stream.memcpyHtoD2DAsync(mem, pitch, src, pitch, width, height);
  op();
  stream.memcpyDtoH2DAsync(tgt, pitch, mem, pitch, width, height);
  stream.synchronize();
}

// Builds a device read-write access descriptor for the given device.
CUmemAccessDesc read_write_access(const int device_id) {
  CUmemAccessDesc desc{};
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = device_id;
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return desc;
}

// Writes marker to ptr and checks that reading it back returns marker.
void check_marker_round_trip(cu::Stream &stream, CUdeviceptr ptr,
                             const int marker) {
  stream.memcpyHtoDAsync(ptr, &marker, sizeof(marker));
  stream.synchronize();
  int readback = 0;
  stream.memcpyDtoHAsync(&readback, ptr, sizeof(readback));
  stream.synchronize();
  CHECK(readback == marker);
}

// Launches graph_exec and checks that its device copy of source is intact.
void check_graph_launch(cu::Stream &stream, cu::GraphExec &graph_exec,
                        const cu::DeviceMemory &dev_mem, const int source) {
  stream.graphLaunch(graph_exec);
  stream.synchronize();
  int result = 0;
  stream.memcpyDtoHAsync(&result, dev_mem, sizeof(result));
  stream.synchronize();
  CHECK(result == source);
}

}  // namespace

TEST_CASE("Test list all GPUs", "[device]") {
  cu::init();
  const int count = cu::Device::getCount();
  CHECK(count >= 0);
  std::cout << "Number of devices: " << count << std::endl;

  for (int i = 0; i < count; i++) {
    cu::Device device(static_cast<unsigned int>(i));
    std::cout << "Device " << i << ":" << std::endl;
    std::cout << "  Name:         " << device.getName() << std::endl;
    std::cout << "  Arch:         " << device.getArch() << std::endl;
    std::cout << "  Total memory: " << (device.totalMem() / (1024 * 1024))
              << " MiB" << std::endl;

    int major;
    int minor;
    device.getComputeCapability(major, minor);
    std::cout << "  Compute capability: " << major << "." << minor << std::endl;

    std::cout << "  PCI bus ID:   " << device.getPCIBusId() << std::endl;
    std::cout << "  UUID:         " << device.getUuid() << std::endl;
  }

  CHECK(count >= 1);
}

TEST_CASE("Test cu::Device", "[device]") {
  DeviceFixture test(false);

  SECTION("Test Device.getName", "[device]") {
    const std::string name = test.dev.getName();
    std::cout << "Device name: " << name << std::endl;
    CHECK(name.size() > 0);
  }

  SECTION("Test Device.getArch", "[device]") {
    const std::string arch = test.dev.getArch();
    std::cout << "Device arch: " << arch << std::endl;
    CHECK(arch.size() > 0);
  }

  SECTION("Test device.totalMem", "[device]") {
    const size_t total_mem = test.dev.totalMem();
    std::cout << "Device total memory: " << (total_mem / (1024 * 1024))
              << " bytes" << std::endl;
    CHECK(total_mem > 0);
  }

  SECTION("Test Device.getOrdinal", "[device]") {
    const int dev_ordinal = test.dev.getOrdinal();
    CHECK(dev_ordinal >= 0);
  }

  SECTION("Test Device.getComputeCapability", "[device]") {
    int major;
    int minor;
    test.dev.getComputeCapability(major, minor);
    CHECK(major >= 0);
    CHECK(minor >= 0);
  }

  SECTION("Test Device.getPCIBusId and Device.getByPCIBusId", "[device]") {
    const std::string pciBusId = test.dev.getPCIBusId();
    CHECK(pciBusId.size() > 0);

    const cu::Device deviceByPci = cu::Device::getByPCIBusId(pciBusId);
    CHECK(deviceByPci.getOrdinal() == test.dev.getOrdinal());
    CHECK(deviceByPci.getName() == test.dev.getName());
  }

#if defined(CUDA_VERSION)
  SECTION("Test Device.getTexture1DLinearMaxWidth", "[device]") {
    const size_t maxWidth =
        test.dev.getTexture1DLinearMaxWidth(CU_AD_FORMAT_UNSIGNED_INT8, 1);
    CHECK(maxWidth > 0);
  }
#endif

  SECTION("Test Device memory pool APIs", "[device]") {
    if (!test.dev.getAttribute(CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)) {
      WARN("Device does not support memory pools");
      return;
    }

    CUmemoryPool pool{};
    test.dev.getDefaultMemPool(pool);
    CHECK(pool != 0);

    test.dev.getMemPool(pool);
    test.dev.setMemPool(pool);
  }

#if defined(CUDA_VERSION)
  SECTION("Test Device.getExecAffinitySupport", "[device]") {
    int pi = 0;
    test.dev.getExecAffinitySupport(pi, CU_EXEC_AFFINITY_TYPE_SM_COUNT);
    CHECK(pi >= 0);
  }

  SECTION("Test Device.getProperties", "[device]") {
    CUdevprop properties;
    test.dev.getProperties(properties);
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
  DeviceFixture test(false);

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
    fill_counting(static_cast<int *>(src), static_cast<int *>(tgt), N);

    cu::DeviceMemory mem(size);
    cu::Stream stream;
    round_trip(stream, mem, src, tgt, size, []() {});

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
    int *const src_ptr = static_cast<int *>(src);
    int *const tgt_ptr = static_cast<int *>(tgt);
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
  DeviceFixture test(false);

  SECTION("Test zeroing cu::DeviceMemory") {
    const size_t N = 3;
    const size_t size = N * sizeof(int);
    cu::HostMemory src(size);
    cu::HostMemory tgt(size);
    fill_counting(static_cast<int *>(src), static_cast<int *>(tgt), N);

    cu::DeviceMemory mem(size);
    cu::Stream stream;

    SECTION("asynchronously") {
      round_trip(stream, mem, src, tgt, size,
                 [&]() { stream.zero(mem, size); });
      CHECK(static_cast<bool>(memcmp(src, tgt, size)));
    }

    SECTION("synchronously") {
      round_trip(stream, mem, src, tgt, size, [&]() {
        stream.synchronize();
        mem.zero(size);
      });
      CHECK(static_cast<bool>(memcmp(src, tgt, size)));
    }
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
    const float *ptr;
    CHECK_NOTHROW(ptr = mem);
  }

  SECTION("Test cu::DeviceMemory with CU_MEMORYTYPE_UNIFIED as host pointer") {
    cu::DeviceMemory mem(sizeof(float), CU_MEMORYTYPE_UNIFIED,
                         CU_MEM_ATTACH_GLOBAL);
    float *ptr = mem;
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
  DeviceFixture test(false);

  SECTION("Test memset of cu::DeviceMemory") {
    const size_t N = 3;
    const size_t size = N * sizeof(TestType);
    cu::HostMemory a(size);
    cu::HostMemory b(size);
    TestType value = 0xAA;
    fill_values(static_cast<TestType *>(a), static_cast<TestType *>(b), N,
                value);

    cu::DeviceMemory mem(size);
    cu::Stream stream;

    SECTION("asynchronously") {
      round_trip(stream, mem, a, b, size,
                 [&]() { stream.memsetAsync(mem, value, N); });
      CHECK(static_cast<bool>(memcmp(a, b, size)));
    }

    SECTION("synchronously") {
      round_trip(stream, mem, a, b, size, [&]() {
        stream.synchronize();
        mem.memset(value, N);
      });
      CHECK(static_cast<bool>(memcmp(a, b, size)));
    }
  }
}

TEMPLATE_LIST_TEST_CASE("Test memset 2D", "[memset]", TestTypes) {
  DeviceFixture test(false);

  SECTION("Test memset2D of cu::DeviceMemory") {
    const size_t width = 3;
    const size_t height = 3;
    const size_t pitch = width * sizeof(TestType);
    const size_t size = pitch * height;
    cu::HostMemory a(size);
    cu::HostMemory b(size);
    TestType value = 0xAA;
    fill_values(static_cast<TestType *>(a), static_cast<TestType *>(b),
                width * height, value);

    cu::DeviceMemory mem(size);
    cu::Stream stream;

    SECTION("asynchronously") {
      round_trip_2d(stream, mem, b, b, pitch, width, height, [&]() {
        stream.memset2DAsync(mem, value, pitch, width, height);
      });
      CHECK(static_cast<bool>(memcmp(a, b, size)));
    }

    SECTION("synchronously") {
      round_trip_2d(stream, mem, b, b, pitch, width, height, [&]() {
        stream.synchronize();
        mem.memset2D(value, pitch, width, height);
      });
      CHECK(static_cast<bool>(memcmp(a, b, size)));
    }
  }
}

TEST_CASE("Test cu::Event", "[event]") {
  DeviceFixture test(false);
  cu::Stream stream;
  cu::Event start;
  cu::Event end;
  constexpr unsigned int record_flags = 0;

  SECTION("Test Event::record(Stream&, unsigned int)") {
    test.context.setCurrent();
    start.record(stream, record_flags);
    end.record(stream, record_flags);
    stream.synchronize();
    CHECK(end.elapsedTime(start) >= 0.0f);
  }

  SECTION("Test Stream::record(Event&, unsigned int)") {
    test.context.setCurrent();
    stream.record(start, record_flags);
    stream.record(end, record_flags);
    stream.synchronize();
    CHECK(end.elapsedTime(start) >= 0.0f);
  }
}

#if !defined(__HIP__) && defined(CUDA_VERSION)
TEST_CASE("Test cu::GreenContext", "[greencontext]") {
  DeviceFixture test;

  CUdevResource input{};
  test.dev.getDevResource(input, CU_DEV_RESOURCE_TYPE_SM);

  unsigned int nbGroups = 1;
  auto minCount = static_cast<unsigned int>(input.sm.smCount * 0.4f);
  std::array<CUdevResource, 2> resources{};
  CUdevResource *resource = &input;
#if CUDA_VERSION >= 13010
  CHECK_NOTHROW(cu::devSmResourceSplitByCount(&resources[0], &nbGroups, &input,
                                              &resources[1], 0, minCount));
  resource = &resources[0];
#endif

  CUdevResourceDesc desc{};
  CHECK_NOTHROW(cu::devResourceGenerateDesc(&desc, resource, 1));

  cu::GreenContext greenContext(desc, test.dev, CU_GREEN_CTX_DEFAULT_STREAM);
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
  DeviceFixture test(false);
  cu::Stream stream;

  SECTION("Test memAllocAsync") {
    test.context.setCurrent();
    const size_t size = 1024;
    cu::DeviceMemory mem = stream.memAllocAsync(size);
    CHECK(mem.size() == size);
    CHECK_NOTHROW(stream.memFreeAsync(mem));
    CHECK_NOTHROW(stream.synchronize());
  }

  SECTION("Test launchHostFunc") {
    context.setCurrent();
    int value = 0;
    stream.launchHostFunc(
        +[](void *data) { *static_cast<int *>(data) = 42; }, &value);
    stream.synchronize();
    CHECK(value == 42);
  }
}

#if !defined(__HIP__)

TEST_CASE("Pointer: pointerGetAttribute", "[pointer]") {
  DeviceFixture test;

  cu::DeviceMemory devMem(static_cast<size_t>(1024));
  CUdeviceptr ptr = static_cast<CUdeviceptr>(devMem);
  CUdeviceptr base{};
  cu::pointerGetAttribute(&base, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, ptr);
  CHECK(base == ptr);
}

TEST_CASE("Pointer: pointerGetAttributes", "[pointer]") {
  DeviceFixture test;

  cu::DeviceMemory devMem(static_cast<size_t>(1024));
  CUdeviceptr ptr = static_cast<CUdeviceptr>(devMem);
  CUpointer_attribute attr = CU_POINTER_ATTRIBUTE_MEMORY_TYPE;
  unsigned int memType = 0;
  void *dataPtr = &memType;
  void **dataArr = &dataPtr;
  cu::pointerGetAttributes(1, &attr, dataArr, ptr);
  CHECK(memType == static_cast<unsigned int>(CU_MEMORYTYPE_DEVICE));
}

TEST_CASE("Context: getStreamPriorityRange", "[context][stream]") {
  DeviceFixture test;

  int leastPriority{};
  int greatestPriority{};
  cu::Context::getStreamPriorityRange(leastPriority, greatestPriority);
  CHECK(leastPriority >= greatestPriority);
}

TEST_CASE("Stream: getFlags and getPriority", "[stream]") {
  DeviceFixture test;

  cu::Stream stream(CU_STREAM_DEFAULT);
  unsigned int flags = stream.getFlags();
  CHECK(flags == CU_STREAM_DEFAULT);

  int priority = stream.getPriority();
  CHECK(priority <= 0);
  stream.synchronize();
}

TEST_CASE("Stream: getStreamId", "[stream]") {
  DeviceFixture test;

  cu::Stream stream;
  CHECK(stream.getStreamId() > 0);
}

TEST_CASE("Stream: isCapturing", "[stream]") {
  DeviceFixture test;

  cu::Stream stream(CU_STREAM_DEFAULT);
  CHECK(stream.isCapturing() == CU_STREAM_CAPTURE_STATUS_NONE);
  stream.synchronize();
}

TEST_CASE("Stream: beginCapture and endCapture", "[stream]") {
  DeviceFixture test;

  cu::Stream stream(CU_STREAM_DEFAULT);
  cu::DeviceMemory devMem(sizeof(int));

  int source = 42;
  stream.beginCapture();
  CHECK(stream.isCapturing() == CU_STREAM_CAPTURE_STATUS_ACTIVE);

  stream.memcpyHtoDAsync(devMem, &source, sizeof(source));
  CUgraph raw_graph = stream.endCapture();
  CHECK(raw_graph != CUgraph{});
  CHECK(stream.isCapturing() == CU_STREAM_CAPTURE_STATUS_NONE);

  cu::Graph graph(test.context, raw_graph, true);
  cu::GraphExec graph_exec(graph);
  check_graph_launch(stream, graph_exec, devMem, source);
}

TEST_CASE("Stream: beginCaptureToGraph", "[stream]") {
  DeviceFixture test;

  cu::Stream stream(CU_STREAM_DEFAULT);
  cu::DeviceMemory devMem(sizeof(int));
  cu::Graph graph(test.context);

  int source = 7;
  stream.beginCaptureToGraph(graph);
  CHECK(stream.isCapturing() == CU_STREAM_CAPTURE_STATUS_ACTIVE);
  stream.memcpyHtoDAsync(devMem, &source, sizeof(source));
  CUgraph raw_graph = stream.endCapture();
  CHECK(raw_graph == static_cast<CUgraph>(graph));

  cu::GraphExec graph_exec(graph);
  check_graph_launch(stream, graph_exec, devMem, source);
}

TEST_CASE("Stream: updateCaptureDependencies outside capture", "[stream]") {
  DeviceFixture test;

  cu::Stream stream(CU_STREAM_DEFAULT);
  bool threw = false;
  try {
    stream.updateCaptureDependencies(nullptr, 0, 0);
  } catch (const cu::Error &) {
    threw = true;
  }
  CHECK(threw);
}

TEST_CASE("Stream: writeValue64 and waitValue64", "[stream]") {
  DeviceFixture test;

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

TEST_CASE("Stream: attachMemAsync", "[stream][managed]") {
  cu::init();
  cu::Device dev(0);
  if (!dev.getAttribute(CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY)) {
    WARN("Device does not support managed memory");
    return;
  }
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  cu::Stream stream(CU_STREAM_DEFAULT);
  cu::DeviceMemory managed(static_cast<size_t>(4096), CU_MEMORYTYPE_UNIFIED,
                           CU_MEM_ATTACH_GLOBAL);
  CHECK_NOTHROW(stream.attachMemAsync(static_cast<CUdeviceptr>(managed),
                                      managed.size(), CU_MEM_ATTACH_GLOBAL));
  stream.synchronize();
}

TEST_CASE("Stream: memcpyDtoDAsync", "[stream][memcpy]") {
  DeviceFixture test;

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

  int active = -1;
  // The initial value of flags is not read; each branch queries again.
  unsigned int flags;
  dev.primaryContextGetFlags(active);
  CHECK((active == 0 || active == 1));

  const bool was_active = active != 0;
  bool set_flags = false;
  if (!was_active) {
    dev.primaryContextSetFlags(CU_CTX_SCHED_BLOCKING_SYNC);
    flags = dev.primaryContextGetFlags(active);
    CHECK(active == 0);
    CHECK((flags & CU_CTX_SCHED_MASK) == CU_CTX_SCHED_BLOCKING_SYNC);
    set_flags = true;
  }

  cu::Context primary = dev.primaryContext();
  CHECK(static_cast<CUcontext>(primary) != nullptr);
  flags = dev.primaryContextGetFlags(active);
  CHECK(active == 1);
  if (set_flags) {
    CHECK((flags & CU_CTX_SCHED_MASK) == CU_CTX_SCHED_BLOCKING_SYNC);
  }

  dev.primaryContextRelease();
  if (!was_active) {
    dev.primaryContextReset();
    flags = dev.primaryContextGetFlags(active);
    CHECK(active == 0);
  }
}

TEST_CASE("Context: flags and resetPersistingL2Cache", "[context]") {
  DeviceFixture test;

  const unsigned int flags = cu::Context::getFlags();
  CHECK((flags & CU_CTX_SCHED_MASK) == CU_CTX_SCHED_BLOCKING_SYNC);
  CHECK_NOTHROW(cu::Context::setFlags(flags));
  CHECK(cu::Context::getFlags() == flags);
  CHECK_NOTHROW(cu::Context::resetPersistingL2Cache());
}

TEST_CASE("Context: getExecAffinity", "[context]") {
  DeviceFixture test;

  int supported = 0;
  test.dev.getExecAffinitySupport(supported, CU_EXEC_AFFINITY_TYPE_SM_COUNT);
  if (!supported) {
    WARN("Device does not support SM count execution affinity");
    return;
  }

  CUexecAffinityParam affinity{};
  CHECK_NOTHROW(
      cu::Context::getExecAffinity(&affinity, CU_EXEC_AFFINITY_TYPE_SM_COUNT));
  CHECK(affinity.type == CU_EXEC_AFFINITY_TYPE_SM_COUNT);
}

TEST_CASE("MemPool: create and destroy", "[mempool]") {
  DeviceFixture test;

  cu::MemPool pool(test.dev);
  CUmemoryPool rawPool = pool;
  CHECK(rawPool != CUmemoryPool{});

  // The raw handle constructor is non-owning.
  cu::MemPool non_owning(rawPool);
  CHECK(static_cast<CUmemoryPool>(non_owning) == rawPool);
}

TEST_CASE("MemPool: setAttribute and getAttribute", "[mempool]") {
  DeviceFixture test;

  cu::MemPool pool(test.dev);
  size_t threshold = 0;
  pool.getAttribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold);
  threshold = 1024;
  pool.setAttribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold);
  size_t readback = 0;
  pool.getAttribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &readback);
  CHECK(readback == 1024);
}

TEST_CASE("MemPool: access and allocFromPoolAsync", "[mempool]") {
  DeviceFixture test;

  cu::MemPool pool(test.dev);
  const CUmemAccessDesc desc = read_write_access(static_cast<int>(test.dev));
  pool.setAccess(&desc, 1);
  CHECK(pool.getAccess(desc.location) == CU_MEM_ACCESS_FLAGS_PROT_READWRITE);

  cu::Stream stream;

  CUdeviceptr ptr = pool.allocFromPoolAsync(1024, stream);
  CHECK(ptr > 0);

  check_marker_round_trip(stream, ptr, 0x5a5a5a);

  stream.memFreeAsync(ptr);
  stream.synchronize();
  pool.trimTo(0);
}

TEST_CASE("MemPool: shareable handle and pointer export/import", "[mempool]") {
  DeviceFixture test;

  const int supported_handles =
      test.dev.getAttribute(CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES);
  if (!(supported_handles &
        static_cast<int>(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR))) {
    WARN("Device does not support POSIX file descriptor mempool handles");
    return;
  }

  cu::MemPool pool(test.dev, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  const CUmemAccessDesc desc = read_write_access(static_cast<int>(test.dev));
  pool.setAccess(&desc, 1);

  cu::Stream stream;
  CUdeviceptr ptr = pool.allocFromPoolAsync(1024, stream);
  CHECK(ptr > 0);

  int fd = -1;
  pool.exportToShareableHandle(&fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  CHECK(fd >= 0);

  void *os_handle = reinterpret_cast<void *>(static_cast<std::intptr_t>(fd));
  cu::MemPool imported = cu::MemPool::importFromShareableHandle(
      os_handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
#if !defined(_WIN32)
  close(fd);
#endif

  CUmemPoolPtrExportData share_data{};
  pool.exportPointer(share_data, ptr);
  CUdeviceptr imported_ptr = imported.importPointer(share_data);
  CHECK(imported_ptr > 0);

  check_marker_round_trip(stream, ptr, 0x1234);

  stream.memFreeAsync(imported_ptr);
  stream.memFreeAsync(ptr);
  stream.synchronize();
  pool.trimTo(0);
}

TEST_CASE("DeviceMemory: VMM reserve, map, access, and release",
          "[memory][vmm]") {
  DeviceFixture test;

  if (!test.dev.getAttribute(
          CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)) {
    WARN("Device does not support virtual memory management");
    return;
  }

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = static_cast<int>(test.dev);

  size_t granularity = 0;
  cu::DeviceMemory::allocationGranularity(granularity, prop,
                                          CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  REQUIRE(granularity > 0);

  const size_t size = granularity;
  CUmemGenericAllocationHandle handle{};
  cu::checkCudaCall(cuMemCreate(&handle, size, &prop, 0));
  cu::DeviceMemory va =
      cu::DeviceMemory::addressReserve(size, granularity, 0, 0);
  CHECK(static_cast<CUdeviceptr>(va) > 0);

  va.map(size, 0, handle, 0);

  const CUmemAccessDesc desc = read_write_access(static_cast<int>(test.dev));
  va.setAccess(size, &desc, 1);
  CHECK(cu::DeviceMemory::getAccess(&desc.location,
                                    static_cast<CUdeviceptr>(va)) ==
        CU_MEM_ACCESS_FLAGS_PROT_READWRITE);

  cu::Stream stream;
  check_marker_round_trip(stream, static_cast<CUdeviceptr>(va), 0x5a5a);

  CHECK_NOTHROW(cu::DeviceMemory::unmap(static_cast<CUdeviceptr>(va), size));
  CHECK_NOTHROW(cu::DeviceMemory::release(handle));
  CHECK_NOTHROW(
      cu::DeviceMemory::addressFree(static_cast<CUdeviceptr>(va), size));
}

TEST_CASE("DeviceMemory: managed range attributes", "[memory]") {
  cu::init();
  cu::Device dev(0);
  if (!dev.getAttribute(CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY)) {
    WARN("Device does not support managed memory");
    return;
  }
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, dev);
  context.setCurrent();

  const size_t size = 4096;
  cu::DeviceMemory managed(size, CU_MEMORYTYPE_UNIFIED, CU_MEM_ATTACH_GLOBAL);
  int read_mostly = 1;
  CHECK_NOTHROW(managed.getRangeAttribute(CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY,
                                          &read_mostly, sizeof(read_mostly),
                                          size));
  CHECK(read_mostly == 0);

  void *data = &read_mostly;
  size_t data_size = sizeof(read_mostly);
  auto attribute = CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY;
  CHECK_NOTHROW(
      managed.getRangeAttributes(&data, &data_size, &attribute, 1, size));
  CHECK(read_mostly == 0);
}

#endif  // !defined(__HIP__)
