# Change Log

All notable changes to this project will be documented in this file. This
project adheres to [Semantic Versioning](http://semver.org/).

## [Unreleased]

### Added

- Added `nvml::Device::{getTemperature, getUtilizationRates, getMemoryInfo}` and
  static `nvml::Device::{getDriverVersion, getNvmlVersion}`
- Added `nvtx::ThreadRange` RAII range marker and `nvtx::mark`
- Added `MemPool` class wrapping CUDA memory pools (create with optional
  shareable handle types, access descriptors, `allocFromPoolAsync`, `trimTo`,
  attributes, and shareable handle/pointer import/export)
- Added `DeviceMemory` virtual memory management helpers (`addressReserve`,
  `addressFree`, `map`, `unmap`, `setAccess`, `getAccess`, granularity and range
  attributes, `release`, shareable handle and pointer import/export,
  `getHandleForAddressRange`)
- Added stream capture (`beginCapture`, `endCapture`, `beginCaptureToGraph`,
  `updateCaptureDependencies`, `isCapturing`), stream memory operations
  (`waitValue64`, `writeValue64`), `attachMemAsync`, `memFreeAsync` overload for
  raw pool allocations, and stream queries (`getFlags`, `getPriority`,
  `getStreamId`)
- Added primary context operations on `Device`, current-context operations on
  `Context` (`getFlags`, `setFlags`, `getExecAffinity`,
  `resetPersistingL2Cache`, `getStreamPriorityRange`), occupancy queries on
  `Function`, free `pointerGetAttribute` and `pointerGetAttributes`, and
  `memGetHandleForAddressRange`

### Changed

- Refactor CUDA and HIP backend loading to use `constexpr` symbol tables, a
  typed `dlsym` helper, and brace initialization.
- The CUDA driver API constants for the headerless build path are generated from
  `cuda.h` by `tools/gen_cudawrappers_constants.py` into
  `cudawrappers_constants.hpp` instead of hand-mirrored in `cu.hpp`. CI
  regenerates the header and fails on drift.

### Fixed

- Test executables are enumerated by `ctest` instead of at build time, so
  building the `nvml` tests no longer requires the NVIDIA driver's
  `libnvidia-ml.so.1` to be present.

- Restore freeing of `cu::DeviceMemory` owned by the allocating constructor.

- Fix CUDA 13 CCCL discovery in `nvrtc::findIncludePaths()` adds `include/cccl`
  when CMake omits it, so NVRTC can find `<cuda/pipeline>`.

- Invalid `cu::DeviceMemory` arguments now throw
  `cu::Error(CUDA_ERROR_INVALID_VALUE)`.

- Load `libnvrtc` from an absolute path resolved from `CUDA_HOME`/`CUDA_PATH`,
  falling back to the bare soname.

## [1.1.0] - 2026-11-25

### Added

- Added an optional CI workflow that runs the tests on a simulated NVIDIA GPU
  (PantheonSim)
- Added `cu::getErrorName`, `cu::pointerSetAttribute`,
  `cu::devResourceGenerateDesc`, `cu::devSmResourceSplit`, and
  `cu::devSmResourceSplitByCount`
- Added
  `cu::Device::{getComputeCapability, getByPCIBusId, getPCIBusId, getTexture1DLinearMaxWidth, getLuid, getExecAffinitySupport, getProperties, getDevResource, getNvSciSyncAttributes, getHostAtomicCapabilities, getP2PAttribute, getP2PAtomicCapabilities, canAccessPeer, registerAsyncNotification, unregisterAsyncNotification}`
  and
  `cu::Device::{getDefaultMemPool, getMemPool, setMemPool, graphMemTrim, getGraphMemAttribute, setGraphMemAttribute}`
- Added `cu::Context::{enablePeerAccess, disablePeerAccess, getDevResource}`
- Added `cu::Context(CUcontext)` constructor for unmanaged wrapping
- Added `cu::Event::record(Stream&, unsigned int)` and
  `cu::Stream::record(Event&, unsigned int)` overloads with flags
- Added `cu::Stream` constructor with ownership flag,
  `cu::Stream::getDevResource`, and `cu::Stream::getGreenCtx`
- Added `cu::GreenContext` class (CUDA-only)
- Added `cuEventRecordWithFlags` HIP mapping

### Changed

- `nvrtc::findIncludePaths` now returns `std::vector<std::filesystem::path>`
  instead of `std::vector<std::string>`
- Peer-access functions of `cu::Device` are now non-static members, with `*this`
  as source device
- `cu::Context::getCurrent` and `cu::Context::popCurrent` are now `static`
- `cu::Context::{enablePeerAccess, disablePeerAccess}` no longer take a peer
  `Context&` argument
- `cu::GreenContext` converts implicitly to an unmanaged `cu::Context`,
  replacing `cu::Context::fromGreenCtx`
- Removed `cu::Context(CUcontext, cu::Device&)` constructor and the private
  `cu::Device&` member, avoiding a dangling reference

## [1.0.0] - 2026-04-29

### Added

- Added `nvrtc::addNameExpression` and `nvrtc::getLoweredName`
- Added header file to ease the use of embedded kernel sources
- Added `CUDAWRAPPERS_COMPONENTS` CMake option
- Added `cu::Stream::launchHostFunc`
- Added support for CUDA 13
- Added `nvrtc::findIncludePaths`
- Added `cu::UnmanagedMemory` class

### Changed

- Reimplementation of `inline_local_includes` with one CMake file
- Changed `cu::Device` constructor to accept `unsigned int` instead of `int`
- Use NVTX 3 for CUDA >= 12.8
- Use CI build to Ubuntu 24.04, CUDA to 12.9 and 13.0, HIP to 6.4
- Preload `libnvrtc-builtins.so` in `nvrtc::Program` constructor
- `nvrtc::findIncludePath` now appends `/include/cccl` to the returned path when
  CUDA ≥ 13.0
- Use `magic_enum` to handle `cufftResult_t` to string translation
- Upgrade C++ standard to C++17
- Make `cu::Context(CUcontext, cu::Device&)` constructor public

## [0.9.0] - 2025-03-18

### Added

- Added HIP compatibility
- Added `cu::Device::getArch()` and `cu::Device::getOrdinal()`
- Added `cu::DeviceMemory` constructor to create non-owning slice of another
  `cu::DeviceMemory` object
- Added `cu::DeviceMemory::memset()`,`cu::DeviceMemory::memset2D()`
- Added `cu::Stream::memsetAsync()` and `cu::Stream::memset2DAsync()`
- Added `cu::Stream::memcpyHtoD2DAsync()`, `cu::Stream::memcpyDtoHD2Async()`,
  and `cu::Stream::memcpyDtoD2DAsync()`
- Added `cufft::FFT1DR2C` and `cufft::FFT1DC2R`
- Added `nvml::Device::getPower()`

### Changed

- `cu::Context::{getCurrent, popCurrent, getDevice}` are no longer static
- Upgrade C++ standard to C++14
- Upgrade Catch2 to version v3.6.0
- `inline_local_includes` is now more robust: it properly handles commented
  includes and respects the location of an include in the original source file
- `target_embed_source` is now more robust: it properly tracks dependencies and
  runs again whenever any of them changes
- Expanded tests to cover the new 2D memory operations and FFT support

### Removed

- Removed the `context` from `nvml::Device` constructors
- Removed the Primary Context related functions from `cu::Device`

## [0.8.0] - 2024-07-05

### Added

- Added `cu::Function::occupancyMaxActiveBlocksPerMultiprocessor()`
- Added `cu::Device::getUUID()`
- Added initial cudawrappers::nvml target
- Added `nvrtc::findIncludePath()`
- Added `nvml::Device::getClock`

### Changed

- `target_embed_source` will now automatically inline local header files

### Removed

- Removed deprecated `cu::Context::setSharedMemConfig`

## [0.7.0] - 2024-03-08

### Added

- Added `cu::Context::getDevice()`
- Added `cu::Module` constructor with `CUjit_option` map argument
- Added `cu::DeviceMemory::size`
- Added `cu::HostMemory::size`
- Added `cu::Function::name`
- Added `cu::Stream::getContext()`
- Added overloaded versions of `cu::Stream::memcpyDtoHAsync` and
  `cu::Stream::memcpyDtoHAsync` that take `CUdeviceptr` as an argument
- Added `cu::Function::setAttribute()`

### Changed

- Fixed the `cu::Module(CUmodule&)` constructor
- Added `cu::Function::getAttribute` is now const
- The `cu::DeviceMemory` constructor now works with `size == 0`

### Fixed

- Fix compatibility with C++20 and C++23
- Fix `cu::HostMemory` constructor for registered memory
- Fix `cu::DeviceMemory` operator `T *()` for managed memory
- Fix `cu::Stream::memAllocAsync` returns `cu::DeviceMemory` with initialized
  size

## [0.6.0] - 2023-10-06

### Changed

- Made the library header only
- Improved CMake configuration
- Moved asynchronous `::zero` from `cu::Device` to `cu::Stream`
- Replaced `include_cuda_code` helper with `target_embed_source`
- Changed some arguments from native to wrapped type

## [0.5.0] - 2023-09-25

### Added

- cufft wrappers for 1D and 2D complex-to-complex FFTs
- `cu::HostMemory` constructor for pre-allocated memory
- `cu::DeviceMemory` constructor for managed memory
- `cu::Stream::cuMemPrefetchAsync` for pre-fetching of managed memory
- `cu::Stream::memAllocAsync` and `cu::Stream::memFreeAsync`
- `cu::Context::getFreeMemory` and `cu::Context::getTotalMemory`

### Changed

- The `vector_add example` has now become a test
- Added `lib` prefix to shared libraries

### Removed

- `getDevice` function of `cu::Context`, use `cu::Device` constructor instead

## [0.4.0] - 2023-06-23

### Added

- CTest for testing
- nvtx library
- bump2version

### Changed

- Miscellaneous improvements to CMake and CI

### Removed

- `cu::Source` class. Use `nvrtc::Program` instead.
- Commented out code that was not used (anymore)

## [0.3.0] - 2022-03-08

### Added

- API documentation

### Changed

- Fixed build issues of `vector_add` example in `tests`
- Improved, linter rules

### Removed

- Moved usage examples to separate repositories

## [0.2.0] - 2022-03-02

### Added

- Several best practices were implemented, such as citation file, user and
  developer documentation, linters, formatters, pre-commit hooks, GitHub
  workflows, badges, and issue and pull request templates.

### Changed

- The name of the repository and the library are now `cudawrappers`.
- The folder structure has changed to better separate header and source files.

## [0.1.0] - 2022-02-14

### Added

- First release with existing code.
