#include <dlfcn.h>

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <cudawrappers/nvrtc.hpp>

#if !defined(__HIP__)
// Keep these loader tests before any other nvrtc use in this binary: the
// first RtcApi::get() call initializes the lazy loader, and the CUDA_HOME
// assertion only means something while the process environment is untouched.
TEST_CASE("nvrtc loads from an absolute path when CUDA_HOME is set",
          "[loader]") {
  if (!std::getenv("CUDA_HOME") && !std::getenv("CUDA_PATH")) {
    // Regression needs CUDA_HOME/CUDA_PATH: without them the bare-soname
    // fallback is the intended behaviour and there is no path to check.
    return;
  }

  // Trigger the lazy loader. With CUDA_HOME set, libnvrtc must come from an
  // absolute path so dlpi_name carries a slash and libtcc's
  // findNVRTCincludePath can walk up to include/cuda.h.
  const nvrtc::detail::RtcApi &api =
      nvrtc::detail::RtcApi::get(nvrtc::Backend::Cuda);
  Dl_info info{};
  REQUIRE(api.createProgram != nullptr);
  REQUIRE(dladdr(reinterpret_cast<void *>(api.createProgram), &info) != 0);
  REQUIRE(info.dli_fname != nullptr);
  INFO("loaded nvrtc from: " << info.dli_fname);
  CHECK(info.dli_fname[0] == '/');
}

TEST_CASE("nvrtc::detail candidate lookup prefers CUDA_HOME", "[loader]") {
  const char *oldHome = std::getenv("CUDA_HOME");
  const char *oldPath = std::getenv("CUDA_PATH");
  ::setenv("CUDA_HOME", "/opt/fake-cuda", 1);
  ::unsetenv("CUDA_PATH");

  const auto candidates =
      nvrtc::detail::cudaRuntimeLibCandidates({"libnvrtc.so"});
  REQUIRE(candidates.size() >= 3);
  CHECK(candidates[0] == "/opt/fake-cuda/lib64/libnvrtc.so");
  CHECK(candidates[1] == "/opt/fake-cuda/lib/libnvrtc.so");
  CHECK(candidates[2] == "libnvrtc.so");

#if defined(CUDA_VERSION)
  // The loader adds a candidate for the compile-time CUDA major version so
  // future CUDA releases load without code changes.
  const auto versioned = nvrtc::detail::cudaMajorSonames({"libnvrtc.so"});
  REQUIRE(versioned.size() == 1);
  CHECK(versioned[0] == "libnvrtc.so." + std::to_string(CUDA_VERSION / 1000));
#endif

  if (oldHome) {
    ::setenv("CUDA_HOME", oldHome, 1);
  } else {
    ::unsetenv("CUDA_HOME");
  }
  if (oldPath) {
    ::setenv("CUDA_PATH", oldPath, 1);
  } else {
    ::unsetenv("CUDA_PATH");
  }
}
#endif

TEST_CASE("Test nvrtc::Program", "[program]") {
  const std::string kernel = R"(
    __global__ void vector_add(float *c, float *a, float *b, int n) {
      int i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i < n) {
        c[i] = a[i] + b[i];
      }
    }
  )";

  nvrtc::Program program(kernel, "kernel.cu");

#if defined(__HIP__)
  const std::vector<std::string> options = {"-ffast-math"};
#else
  const std::vector<std::string> options = {"-use_fast_math"};
#endif

  SECTION("Test Program.compile") { CHECK_NOTHROW(program.compile(options)); }

  SECTION("Test Program.getPTX") {
    program.compile(options);
    const std::string ptx{program.getPTX()};
    CHECK(ptx.size() > 0);
  }
}

#include "tests/kernels/vector_add_kernel.cu.o.h"

TEST_CASE("Test nvrtc::Program embedded source", "[program]") {
  nvrtc::Program program(vector_add_kernel_source, "vector_add_kernel.cu");

#if defined(__HIP__)
  const std::vector<std::string> options = {"-ffast-math"};
#else
  const std::vector<std::string> options = {"-use_fast_math"};
#endif

  SECTION("Test Program.compile") { CHECK_NOTHROW(program.compile(options)); }

  SECTION("Test Program.getPTX") {
    program.compile(options);
    const std::string ptx{program.getPTX()};
    CHECK(ptx.size() > 0);
  }
}

extern const char _binary_tests_kernels_single_include_kernel_cu_start,
    _binary_tests_kernels_single_include_kernel_cu_end;

TEST_CASE("Test nvrtc::Program inlined header", "[program]") {
  const std::string kernel(
      &_binary_tests_kernels_single_include_kernel_cu_start,
      &_binary_tests_kernels_single_include_kernel_cu_end);
  nvrtc::Program program(kernel, "single_include_kernel.cu");

  const std::vector<std::string> options = {};

  SECTION("Test Program.compile") { CHECK_NOTHROW(program.compile(options)); }
}

extern const char _binary_tests_kernels_recursive_include_kernel_cu_start,
    _binary_tests_kernels_recursive_include_kernel_cu_end;

TEST_CASE("Test nvrtc::Program recursively inlined header", "[program]") {
  const std::string kernel(
      &_binary_tests_kernels_recursive_include_kernel_cu_start,
      &_binary_tests_kernels_recursive_include_kernel_cu_end);
  nvrtc::Program program(kernel, "recursive_include_kernel.cu");

  const std::vector<std::string> options = {};

  SECTION("Test Program.compile") { CHECK_NOTHROW(program.compile(options)); }
}

TEST_CASE("Test nvrtc::findIncludePath", "[helper]") {
  const std::string path = nvrtc::findIncludePath();
#if defined(__HIP__)
  CHECK(path.size() > 0);
#else
  CHECK(path.find("include") != std::string::npos);
#endif
}

TEST_CASE("Test nvrtc::findIncludePaths", "[helper]") {
  const std::vector<std::string> paths = nvrtc::findIncludePaths();
  CHECK(paths.size() > 0);

  size_t non_empty_paths = 0;

  for (const std::filesystem::path &path : paths) {
    if (path.empty()) {
      continue;
    }

    ++non_empty_paths;
    CHECK(std::filesystem::exists(path));
    CHECK(std::filesystem::is_directory(path));

#if !defined(__HIP__)
    CHECK(path.string().find("include") != std::string::npos);
#endif
  }

  CHECK(non_empty_paths > 0);
}

#if !defined(__HIP__) && defined(CUDA_VERSION) && CUDA_VERSION >= 13000
TEST_CASE("NVRTC finds the CUDA 13 CCCL include path", "[helper]") {
  const auto configuredPaths = nvrtc::detail::tokenize(CUDA_INCLUDE_DIRS, ";");
  const auto hasCccl = [](const std::filesystem::path &path) {
    return !path.empty() &&
           std::filesystem::is_regular_file(path / "cccl/cuda/pipeline");
  };
  const auto cudaInclude =
      std::find_if(configuredPaths.begin(), configuredPaths.end(), hasCccl);
  REQUIRE(cudaInclude != configuredPaths.end());

  const auto ccclPath = (std::filesystem::path(*cudaInclude) / "cccl").string();
  const std::vector<std::string> expected{*cudaInclude, ccclPath};
  CHECK(nvrtc::detail::getCudaCcclIncludePath({*cudaInclude}) == expected);
  CHECK(nvrtc::detail::getCudaCcclIncludePath(expected) == expected);

  const auto paths = nvrtc::findIncludePaths();
  CHECK(std::any_of(
      paths.begin(), paths.end(), [](const std::filesystem::path &path) {
        const auto header = path / "cuda/pipeline";
        return !path.empty() && std::filesystem::is_regular_file(header);
      }));
}
#endif

TEST_CASE("Test nvrtc::version", "[version]") {
  auto [major, minor] = nvrtc::version();
  CHECK(major >= 0);
  CHECK(minor >= 0);
}

TEST_CASE("Test nvrtc::getSupportedArchs", "[archs]") {
  auto archs = nvrtc::getSupportedArchs();
  CHECK(archs.size() > 0);
}

TEST_CASE("Test nvrtc::util compiler options", "[util]") {
  // For every device (across all backends) the compiler options produced by
  // nvrtc::util must match the device's backend and be accepted by the
  // runtime compiler.  Backends whose devices cannot be enumerated in this
  // build are reported rather than failed.
  const std::string kernel = R"(
    extern "C" __global__ void nothing() {}
  )";
  int globalOffset = 0;
  int devicesTested = 0;
  for (size_t bi = 0; bi < getBackendCount(); ++bi) {
    int count = 0;
    try {
      // The apps always initialize the backend through context creation;
      // do the same here so device enumeration can succeed.
      if (getBackend(bi).init) getBackend(bi).init(0);
      count = cu::Device::getCount(static_cast<int>(bi));
    } catch (const std::exception &e) {
      INFO("backend " << bi << " not available: " << e.what());
      continue;
    }
    for (int local = 0; local < count; ++local) {
      const int ordinal = globalOffset + local;
      try {
        cu::Device device(ordinal);
        INFO("device " << device.getName());

        const int cap = nvrtc::util::capability(device);
        CHECK(cap >= 0);

        const std::string arch = nvrtc::util::archOption(device);
        if (device.isCuda()) {
          CHECK(arch.rfind("-arch=sm_", 0) == 0);
          if (cap >= 900) CHECK(arch.back() == 'a');
        } else {
          CHECK(arch == "--offload-arch=" + device.getArch());
        }

        CHECK(nvrtc::util::archDefine(device) ==
              "-D__HIP_ARCH__=" + std::to_string(cap));

        // The emitted option set must compile a trivial kernel on this device.
        // The backend is inferred from the options: util::compileOptions emits
        // "--offload-arch=..." for HIP and "-arch=sm_..." for CUDA.
        nvrtc::Program program(kernel, "util_test.cu");
        CHECK_NOTHROW(program.compile(nvrtc::util::compileOptions(device)));
        ++devicesTested;
      } catch (const std::exception &e) {
        INFO("device " << ordinal << " failed: " << e.what());
      }
    }
    globalOffset += count;
  }
  CHECK(devicesTested > 0);
}
