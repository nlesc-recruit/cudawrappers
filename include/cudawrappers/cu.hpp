#if !defined CU_WRAPPER_H
#define CU_WRAPPER_H

#include <array>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(__HIP__)
#include <cuda_runtime.h>

#include <cuda.h>
#else
#include <hip/hip_runtime.h>

#include <cudawrappers/macros.hpp>
#endif

namespace cu {
class Error : public std::exception {
 public:
  explicit Error(CUresult result) : _result(result) {}

  const char *what() const noexcept {
    const char *str{};
    return cuGetErrorString(_result, &str) != CUDA_ERROR_INVALID_VALUE
               ? str
               : "unknown error";
  }

  operator CUresult() const { return _result; }

 private:
  CUresult _result;
};

inline void checkCudaCall(CUresult result) {
  if (result != CUDA_SUCCESS) throw Error(result);
}

inline void init(unsigned flags = 0) { checkCudaCall(cuInit(flags)); }

inline int driverGetVersion() {
  int version{};
  checkCudaCall(cuDriverGetVersion(&version));
  return version;
}

inline const char *getErrorName(CUresult result) {
  const char *str;
  checkCudaCall(cuGetErrorName(result, &str));
  return str;
}

inline void memcpyHtoD(CUdeviceptr dst, const void *src, size_t size) {
#if defined(__HIP__) && HIP_VERSION_MAJOR < 7
  // const_cast is a temp fix for https://github.com/ROCm/ROCm/issues/2977
  checkCudaCall(cuMemcpyHtoD(dst, const_cast<void *>(src), size));
#else
  checkCudaCall(cuMemcpyHtoD(dst, src, size));
#endif
}

inline void memcpyDtoH(void *dst, CUdeviceptr src, size_t size) {
  checkCudaCall(cuMemcpyDtoH(dst, src, size));
}

inline void pointerSetAttribute(const void *value,
                                CUpointer_attribute attribute,
                                CUdeviceptr ptr) {
  checkCudaCall(cuPointerSetAttribute(value, attribute, ptr));
}

#if !defined(__HIP__)
inline void devResourceGenerateDesc(CUdevResourceDesc *phDesc,
                                    CUdevResource *resources,
                                    unsigned int nbResources) {
  checkCudaCall(cuDevResourceGenerateDesc(phDesc, resources, nbResources));
}

#if CUDA_VERSION >= 13010
inline void devSmResourceSplit(
    CUdevResource *result, unsigned int nbGroups, const CUdevResource *input,
    CUdevResource *remainder, unsigned int flags,
    CU_DEV_SM_RESOURCE_GROUP_PARAMS *groupParams = nullptr) {
  checkCudaCall(cuDevSmResourceSplit(result, nbGroups, input, remainder, flags,
                                     groupParams));
}

inline void devSmResourceSplitByCount(
    CUdevResource *result, unsigned int *nbGroups, const CUdevResource *input,
    CUdevResource *remaining, unsigned int useFlags, unsigned int minCount) {
  checkCudaCall(cuDevSmResourceSplitByCount(result, nbGroups, input, remaining,
                                            useFlags, minCount));
}
#endif
#endif

class Context;
class Stream;
class Event;
class GreenContext;

template <typename T>
class Wrapper {
 public:
  // conversion to C-style T

  operator T() const { return _obj; }

  operator T() { return _obj; }

  bool operator==(const Wrapper<T> &other) { return _obj == other._obj; }

  bool operator!=(const Wrapper<T> &other) { return _obj != other._obj; }

 protected:
  Wrapper() = default;

  Wrapper(const Wrapper<T> &other) : _obj(other._obj), manager(other.manager) {}

  Wrapper(Wrapper<T> &&other)
      : _obj(other._obj), manager(std::move(other.manager)) {
    other._obj = 0;
  }

  explicit Wrapper(T &obj) : _obj(obj) {}

  template <CUmemorytype... AllowedMemoryTypes>
  inline void checkPointerAccess(const CUdeviceptr &pointer) const {
    CUmemorytype memoryType;
#if defined(__HIP__)
    // There is also a hipPointerGetAttribute to get a single attribute,
    // but it is in beta as of rocm 6.3 and gives the wrong
    // result for managed memory.
    hipPointerAttribute_t attrs;
    checkCudaCall(cuPointerGetAttributes(&attrs, pointer));
    memoryType = attrs.type;
#else
    checkCudaCall(cuPointerGetAttribute(
        &memoryType, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, pointer));
#endif

    // Check if the memoryType is one of the allowed memory types
    for (auto allowedType : {AllowedMemoryTypes...}) {
      if (memoryType == allowedType) {
        return;
      }
    }

    throw std::runtime_error(
        "Invalid memory type: allowed types are not matched.");
  }

  T _obj{};
  std::shared_ptr<T> manager;
};

class Device : public Wrapper<CUdevice> {
 public:
  // Device Management

  explicit Device(unsigned int ordinal) : _ordinal(ordinal) {
    checkCudaCall(cuDeviceGet(&_obj, ordinal));
#if defined(__HIP__)
    // The device is not set through context management in HIP,
    // so it is set explicitly here.
    checkCudaCall(hipSetDevice(ordinal));
#endif
  }

  explicit Device(CUdevice device) : Wrapper<CUdevice>(device), _ordinal(-1) {
    int count = 0;
    checkCudaCall(cuDeviceGetCount(&count));

    for (int ordinal = 0; ordinal < count; ordinal++) {
      CUdevice current_device;
      checkCudaCall(cuDeviceGet(&current_device, ordinal));
      if (current_device == device) {
        _ordinal = ordinal;
        break;
      }
    }
  }

  int getAttribute(CUdevice_attribute attribute) const {
    int value{};
    checkCudaCall(cuDeviceGetAttribute(&value, attribute, _obj));
    return value;
  }

  template <CUdevice_attribute attribute>
  int getAttribute() const {
    return getAttribute(attribute);
  }

  static int getCount() {
    int nrDevices{};
    checkCudaCall(cuDeviceGetCount(&nrDevices));
    return nrDevices;
  }

  std::string getName() const {
    const size_t max_device_name_length{64};
    std::array<char, max_device_name_length> name{};
    checkCudaCall(cuDeviceGetName(name.data(), name.size(), _obj));
    return {name.data()};
  }

  std::string getUuid() const {
    CUuuid uuid;
    checkCudaCall(cuDeviceGetUuid(&uuid, _obj));

    // Convert a CUuuid to CUDA's string representation.
    // The CUuuid contains an array of 16 bytes, the UUID has
    // the form 'GPU-XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXX', with every
    // X being an alphanumeric character.
    std::stringstream result;
    result << "GPU";

    for (int i = 0; i < 16; ++i) {
      if (i == 0 || i == 4 || i == 6 || i == 8 || i == 10) {
        result << "-";
      }
      result << std::hex << std::setfill('0') << std::setw(2)
             << static_cast<unsigned>(
                    static_cast<unsigned char>(uuid.bytes[i]));
    }

    return result.str();
  }

  std::string getArch() const {
#if defined(__HIP_PLATFORM_AMD__)
    hipDeviceProp_t prop;
    checkCudaCall(hipGetDeviceProperties(&prop, _ordinal));
    return prop.gcnArchName;
#else
    const int major =
        getAttribute<CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR>();
    const int minor =
        getAttribute<CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR>();
    return "sm_" + std::to_string(10 * major + minor);
#endif
  }

  void getComputeCapability(int &major, int &minor) const {
    major = getAttribute<CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR>();
    minor = getAttribute<CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR>();
  }

  static Device getByPCIBusId(const std::string &pciBusId) {
    CUdevice device{};
    checkCudaCall(cuDeviceGetByPCIBusId(&device, pciBusId.c_str()));
    return Device(device);
  }

  std::string getPCIBusId() const {
    const size_t pciBusIdLength{64};
    std::array<char, pciBusIdLength> pciBusId{};
    checkCudaCall(cuDeviceGetPCIBusId(pciBusId.data(), pciBusId.size(), _obj));
    return std::string(pciBusId.data());
  }

#if !defined(__HIP__)
  size_t getTexture1DLinearMaxWidth(CUarray_format format,
                                    unsigned numChannels) const {
    size_t maxWidth{};
    checkCudaCall(cuDeviceGetTexture1DLinearMaxWidth(&maxWidth, format,
                                                     numChannels, _obj));
    return maxWidth;
  }
#endif

  void getDefaultMemPool(CUmemoryPool &pool) const {
    checkCudaCall(cuDeviceGetDefaultMemPool(&pool, _obj));
  }

  void getMemPool(CUmemoryPool &pool) const {
    checkCudaCall(cuDeviceGetMemPool(&pool, _obj));
  }

  void setMemPool(CUmemoryPool pool) const {
    checkCudaCall(cuDeviceSetMemPool(_obj, pool));
  }

#if !defined(__HIP__)
  void graphMemTrim() const { checkCudaCall(cuDeviceGraphMemTrim(_obj)); }

  void getGraphMemAttribute(CUgraphMem_attribute attr, void *value) const {
    checkCudaCall(cuDeviceGetGraphMemAttribute(_obj, attr, value));
  }

  void setGraphMemAttribute(CUgraphMem_attribute attr, void *value) const {
    checkCudaCall(cuDeviceSetGraphMemAttribute(_obj, attr, value));
  }

  std::array<unsigned char, 8> getLuid(unsigned int &deviceNodeMask) const {
    std::array<unsigned char, 8> luid{};
    checkCudaCall(cuDeviceGetLuid(reinterpret_cast<char *>(luid.data()),
                                  &deviceNodeMask, _obj));
    return luid;
  }

  void getExecAffinitySupport(int &pi, CUexecAffinityType type) const {
    checkCudaCall(cuDeviceGetExecAffinitySupport(&pi, type, _obj));
  }

  void getProperties(CUdevprop &prop) const {
    prop.maxThreadsPerBlock =
        getAttribute<CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK>();
    prop.maxThreadsDim[0] = getAttribute<CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X>();
    prop.maxThreadsDim[1] = getAttribute<CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y>();
    prop.maxThreadsDim[2] = getAttribute<CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z>();
    prop.maxGridSize[0] = getAttribute<CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X>();
    prop.maxGridSize[1] = getAttribute<CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y>();
    prop.maxGridSize[2] = getAttribute<CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z>();
    prop.sharedMemPerBlock =
        getAttribute<CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK>();
    prop.totalConstantMemory =
        getAttribute<CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY>();
    prop.SIMDWidth = getAttribute<CU_DEVICE_ATTRIBUTE_WARP_SIZE>();
    prop.memPitch = getAttribute<CU_DEVICE_ATTRIBUTE_MAX_PITCH>();
    prop.regsPerBlock =
        getAttribute<CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK>();
    prop.clockRate = getAttribute<CU_DEVICE_ATTRIBUTE_CLOCK_RATE>();
    prop.textureAlign = getAttribute<CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT>();
  }

  void getDevResource(CUdevResource &resource, CUdevResourceType type) const {
    checkCudaCall(cuDeviceGetDevResource(_obj, &resource, type));
  }

  void getNvSciSyncAttributes(void *nvSciSyncAttrList, int flags) const {
    checkCudaCall(
        cuDeviceGetNvSciSyncAttributes(nvSciSyncAttrList, _obj, flags));
  }

#if !defined(__HIP__) && CUDA_VERSION >= 13000
  void getHostAtomicCapabilities(unsigned int *capabilities,
                                 const CUatomicOperation *operations,
                                 unsigned int count) const {
    checkCudaCall(cuDeviceGetHostAtomicCapabilities(capabilities, operations,
                                                    count, _obj));
  }
#endif

  int getP2PAttribute(CUdevice_P2PAttribute attrib,
                      const Device &dstDevice) const {
    int value{};
    checkCudaCall(cuDeviceGetP2PAttribute(&value, attrib, _obj, dstDevice));
    return value;
  }

#if !defined(__HIP__) && CUDA_VERSION >= 13000
  void getP2PAtomicCapabilities(unsigned int *capabilities,
                                const CUatomicOperation *operations,
                                unsigned int count,
                                const Device &dstDevice) const {
    checkCudaCall(cuDeviceGetP2PAtomicCapabilities(capabilities, operations,
                                                   count, _obj, dstDevice));
  }
#endif

  void registerAsyncNotification(CUasyncCallback callbackFunc, void *userData,
                                 CUasyncCallbackHandle *callback) const {
    checkCudaCall(cuDeviceRegisterAsyncNotification(_obj, callbackFunc,
                                                    userData, callback));
  }

  void unregisterAsyncNotification(CUasyncCallbackHandle callback) const {
    checkCudaCall(cuDeviceUnregisterAsyncNotification(_obj, callback));
  }
#endif

  bool canAccessPeer(const Device &peerDevice) const {
    int canAccess{};
    checkCudaCall(cuDeviceCanAccessPeer(&canAccess, _obj, peerDevice));
    return static_cast<bool>(canAccess);
  }

  size_t totalMem() const {
    size_t size{};
    checkCudaCall(cuDeviceTotalMem(&size, _obj));
    return size;
  }

  int getOrdinal() const { return _ordinal; }

#if !defined(__HIP__)
  Context primaryContext() const;
  void primaryContextRelease() const;
  void primaryContextReset() const;
  unsigned int primaryContextGetFlags(int &active) const;
  void primaryContextSetFlags(unsigned int flags) const;
#endif

 private:
  int _ordinal;
};

class Context : public Wrapper<CUcontext> {
 public:
  // Context Management

  Context(int flags, Device &device)
#if defined(__HIP__)
      : _device(device)
#endif
  {
#if !defined(__HIP__)
#if CUDA_VERSION >= 13000
    CUctxCreateParams ctxCreateParams{0};
    checkCudaCall(cuCtxCreate(&_obj, &ctxCreateParams, flags, device));
#else
    checkCudaCall(cuCtxCreate(&_obj, flags, device));
#endif
    manager =
        std::shared_ptr<CUcontext>(new CUcontext(_obj), [](CUcontext *ptr) {
          if (*ptr) cuCtxDestroy(*ptr);
          delete ptr;
        });
#endif
  }

  // cppcheck-suppress noExplicitConstructor
  Context(CUcontext context) : Wrapper<CUcontext>(context) {}

  unsigned getApiVersion() const {
    unsigned version{};
#if !defined(__HIP__)
    checkCudaCall(cuCtxGetApiVersion(_obj, &version));
#endif
    return version;
  }

  static CUfunc_cache getCacheConfig() {
    CUfunc_cache config{};
#if !defined(__HIP__)
    checkCudaCall(cuCtxGetCacheConfig(&config));
#endif
    return config;
  }

  static void setCacheConfig(CUfunc_cache config) {
#if !defined(__HIP__)
    checkCudaCall(cuCtxSetCacheConfig(config));
#endif
  }

  static Context getCurrent() {
    CUcontext context{};
#if !defined(__HIP__)
    checkCudaCall(cuCtxGetCurrent(&context));
#endif
    return Context(context);
  }

  void setCurrent() const {
#if !defined(__HIP__)
    checkCudaCall(cuCtxSetCurrent(_obj));
#endif
  }

  static Context popCurrent() {
    CUcontext context{};
#if !defined(__HIP__)
    checkCudaCall(cuCtxPopCurrent(&context));
#endif
    return Context(context);
  }

  void pushCurrent() {
#if !defined(__HIP__)
    checkCudaCall(cuCtxPushCurrent(_obj));
#endif
  }

  void enablePeerAccess(unsigned int flags = 0) {
#if !defined(__HIP__)
    checkCudaCall(cuCtxEnablePeerAccess(_obj, flags));
#endif
  }

  void disablePeerAccess() {
#if !defined(__HIP__)
    checkCudaCall(cuCtxDisablePeerAccess(_obj));
#endif
  }

#if !defined(__HIP__) && CUDA_VERSION >= 13010
  void getDevResource(CUdevResource &resource, CUdevResourceType type) const {
    checkCudaCall(cuCtxGetDevResource(_obj, &resource, type));
  }
#endif

  Device getDevice() {
    CUdevice device;
#if !defined(__HIP__)
    checkCudaCall(cuCtxGetDevice(&device));
#else
    device = _device;
#endif
    return Device(device);
  }

  static size_t getLimit(CUlimit limit) {
    size_t value{};
    checkCudaCall(cuCtxGetLimit(&value, limit));
    return value;
  }

  template <CUlimit limit>
  static size_t getLimit() {
    return getLimit(limit);
  }

  static void setLimit(CUlimit limit, size_t value) {
    checkCudaCall(cuCtxSetLimit(limit, value));
  }

  template <CUlimit limit>
  static void setLimit(size_t value) {
    setLimit(limit, value);
  }

  size_t getFreeMemory() const {
    size_t free;
    size_t total;
    checkCudaCall(cuMemGetInfo(&free, &total));
    return free;
  }

  size_t getTotalMemory() const {
    size_t free;
    size_t total;
    checkCudaCall(cuMemGetInfo(&free, &total));
    return total;
  }

  static void synchronize() {
#if !defined(__HIP__)
    checkCudaCall(cuCtxSynchronize());
#endif
  }

#if !defined(__HIP__)
  // These driver calls have no CUcontext parameter and operate on the current
  // context, which is not necessarily the context wrapped by this object.
  static unsigned int getFlags();
  static void setFlags(unsigned int flags);
  static void getExecAffinity(CUexecAffinityParam *pExecAffinity,
                              CUexecAffinityType type);
  static void resetPersistingL2Cache();
  static void getStreamPriorityRange(int &leastPriority, int &greatestPriority);
#endif

 private:
#if defined(__HIP__)
  CUdevice _device;
#endif
};

class HostMemory : public Wrapper<void *> {
 public:
  explicit HostMemory(size_t size, unsigned int flags = 0) : _size(size) {
    checkCudaCall(cuMemHostAlloc(&_obj, size, flags));
    manager = std::shared_ptr<void *>(new (void *)(_obj), [](void **ptr) {
      checkCudaCall(cuMemFreeHost(*ptr));
      delete ptr;
    });
  }

  explicit HostMemory(void *ptr, size_t size, unsigned int flags = 0)
      : _size(size) {
    _obj = ptr;
    if (size) {
      checkCudaCall(cuMemHostRegister(_obj, size, flags));
      manager = std::shared_ptr<void *>(new (void *)(_obj), [](void **ptr) {
        checkCudaCall(cuMemHostUnregister(*ptr));
      });
    }
  }

  template <typename T>
  operator T *() {
    return static_cast<T *>(_obj);
  }

  size_t size() const { return _size; }

 protected:
  size_t _size;
};

class UnmanagedMemory : public HostMemory {
 public:
  UnmanagedMemory(void *ptr, size_t size) : HostMemory(ptr, 0, 0) {
    _obj = ptr;
    _size = size;
  }
};

#if !defined(__HIP__)
class MemPool : public Wrapper<CUmemoryPool> {
 public:
  explicit MemPool(const Device &device, CUmemAllocationHandleType handleTypes =
                                             CU_MEM_HANDLE_TYPE_NONE);
  // Wraps a raw handle without taking ownership.
  explicit MemPool(CUmemoryPool pool);
  void setAttribute(CUmemPool_attribute attr, const void *value);
  void getAttribute(CUmemPool_attribute attr, void *value) const;
  CUdeviceptr allocFromPoolAsync(size_t size, const Stream &stream);
  void trimTo(size_t minBytesToKeep) const;
  void setAccess(const CUmemAccessDesc *map, size_t count);
  CUmemAccess_flags getAccess(const CUmemLocation &location) const;
  void exportToShareableHandle(void *handle,
                               CUmemAllocationHandleType handleType,
                               unsigned long long flags = 0) const;
  void exportPointer(CUmemPoolPtrExportData &shareData, CUdeviceptr ptr) const;
  CUdeviceptr importPointer(const CUmemPoolPtrExportData &shareData);
  static MemPool importFromShareableHandle(void *handle,
                                           CUmemAllocationHandleType handleType,
                                           unsigned long long flags = 0);

 private:
  void attachManager();
};
#endif

class Array : public Wrapper<CUarray> {
 public:
  Array(unsigned width, CUarray_format format, unsigned numChannels) {
    create2DArray(width, 0, format, numChannels);
  }

  Array(unsigned width, unsigned height, CUarray_format format,
        unsigned numChannels) {
    create2DArray(width, height, format, numChannels);
  }

  Array(unsigned width, unsigned height, unsigned depth, CUarray_format format,
        unsigned numChannels) {
    CUDA_ARRAY3D_DESCRIPTOR descriptor;
    descriptor.Width = width;
    descriptor.Height = height;
    descriptor.Depth = depth;
    descriptor.Format = format;
    descriptor.NumChannels = numChannels;
    descriptor.Flags = 0;
    checkCudaCall(cuArray3DCreate(&_obj, &descriptor));
    createManager();
  }

  explicit Array(CUarray &array) : Wrapper(array) {}

 private:
  void create2DArray(unsigned width, unsigned height, CUarray_format format,
                     unsigned numChannels) {
    CUDA_ARRAY_DESCRIPTOR descriptor;
    descriptor.Width = width;
    descriptor.Height = height;
    descriptor.Format = format;
    descriptor.NumChannels = numChannels;
    checkCudaCall(cuArrayCreate(&_obj, &descriptor));
    createManager();
  }

  void createManager() {
    manager = std::shared_ptr<CUarray>(new CUarray(_obj), [](CUarray *ptr) {
      checkCudaCall(cuArrayDestroy(*ptr));
      delete ptr;
    });
  }
};

class Module : public Wrapper<CUmodule> {
 public:
  explicit Module(const char *file_name) {
#if defined TEGRA_QUIRKS  // cuModuleLoad broken on Jetson TX1
    std::ifstream file(file_name);
    std::string program((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
    checkCudaCall(cuModuleLoadData(&_obj, program.c_str()));
#else
    checkCudaCall(cuModuleLoad(&_obj, file_name));
#endif
    manager = std::shared_ptr<CUmodule>(new CUmodule(_obj), [](CUmodule *ptr) {
      checkCudaCall(cuModuleUnload(*ptr));
      delete ptr;
    });
  }

  explicit Module(const void *data) {
    checkCudaCall(cuModuleLoadData(&_obj, data));
    manager = std::shared_ptr<CUmodule>(new CUmodule(_obj), [](CUmodule *ptr) {
      checkCudaCall(cuModuleUnload(*ptr));
      delete ptr;
    });
  }

  typedef std::map<CUjit_option, void *> optionmap_t;
  explicit Module(const void *image, Module::optionmap_t &options) {
    std::vector<CUjit_option> keys;
    std::vector<void *> values;

    for (const auto &i : options) {
      keys.push_back(i.first);
      values.push_back(i.second);
    }

    checkCudaCall(cuModuleLoadDataEx(&_obj, image, options.size(), keys.data(),
                                     values.data()));

    for (size_t i = 0; i < keys.size(); ++i) {
      options[keys[i]] = values[i];
    }
  }

  explicit Module(CUmodule &module) : Wrapper(module) {}

  CUdeviceptr getGlobal(const char *name) const {
    CUdeviceptr deviceptr{};
    checkCudaCall(cuModuleGetGlobal(&deviceptr, nullptr, _obj, name));
    return deviceptr;
  }
};

class Function : public Wrapper<CUfunction> {
 public:
  Function(const Module &module, const char *name) : _name(name) {
    checkCudaCall(cuModuleGetFunction(&_obj, module, name));
  }

  explicit Function(CUfunction &function) : Wrapper(function), _name("") {}

#if defined(__HIP__)
  int getAttribute(hipFunction_attribute attribute) const {
    int value{};
    checkCudaCall(cuFuncGetAttribute(&value, attribute, _obj));
    return value;
  }
#else
  int getAttribute(CUfunction_attribute attribute) const {
    int value{};
    checkCudaCall(cuFuncGetAttribute(&value, attribute, _obj));
    return value;
  }
#endif

  void setAttribute(CUfunction_attribute attribute, int value) {
    checkCudaCall(cuFuncSetAttribute(_obj, attribute, value));
  }

  int occupancyMaxActiveBlocksPerMultiprocessor(int blockSize,
                                                size_t dynamicSMemSize) {
    int numBlocks;
    checkCudaCall(cuOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocks, _obj, blockSize, dynamicSMemSize));
    return numBlocks;
  }

  void setCacheConfig(CUfunc_cache config) {
    checkCudaCall(cuFuncSetCacheConfig(_obj, config));
  }

  const char *name() const { return _name; }

#if !defined(__HIP__)
  int occupancyMaxActiveBlocksPerMultiprocessorWithFlags(int blockSize,
                                                         size_t dynamicSMemSize,
                                                         unsigned int flags);
  size_t occupancyAvailableDynamicSMemPerBlock(int numBlocks,
                                               int blockSize) const;
#endif

 private:
  const char *_name;
};

class Event : public Wrapper<CUevent> {
 public:
  explicit Event(unsigned int flags = CU_EVENT_DEFAULT) {
    checkCudaCall(cuEventCreate(&_obj, flags));
    manager = std::shared_ptr<CUevent>(new CUevent(_obj), [](CUevent *ptr) {
      checkCudaCall(cuEventDestroy(*ptr));
      delete ptr;
    });
  }

  explicit Event(CUevent &event) : Wrapper(event) {}

  float elapsedTime(const Event &start) const {
    float ms{};
    checkCudaCall(cuEventElapsedTime(&ms, start, _obj));
    return ms;
  }

  void query() const {
    checkCudaCall(cuEventQuery(_obj));  // unsuccessful result throws cu::Error
  }

  void record() { checkCudaCall(cuEventRecord(_obj, 0)); }

  void record(Stream &);
  void record(Stream &stream, unsigned int flags);

  void synchronize() { checkCudaCall(cuEventSynchronize(_obj)); }
};

class DeviceMemory : public Wrapper<CUdeviceptr> {
 public:
  explicit DeviceMemory(size_t size, CUmemorytype type = CU_MEMORYTYPE_DEVICE,
                        unsigned int flags = 0)
      : _size(size) {
    if (size == 0) {
      _obj = 0;
      return;
    } else if (type == CU_MEMORYTYPE_DEVICE && !flags) {
      checkCudaCall(cuMemAlloc(&_obj, size));
    } else if (type == CU_MEMORYTYPE_UNIFIED) {
      checkCudaCall(cuMemAllocManaged(&_obj, size, flags));
    } else {
      throw Error(CUDA_ERROR_INVALID_VALUE);
    }
    manager = std::shared_ptr<CUdeviceptr>(new CUdeviceptr(_obj),
                                           [](CUdeviceptr *ptr) {
                                             checkCudaCall(cuMemFree(*ptr));
                                             delete ptr;
                                           });
  }

  explicit DeviceMemory(CUdeviceptr ptr) : Wrapper(ptr), _size(0) {}

  explicit DeviceMemory(CUdeviceptr ptr, size_t size)
      : Wrapper(ptr), _size(size) {}

  explicit DeviceMemory(const HostMemory &hostMemory)
      : _size(hostMemory.size()) {
    checkCudaCall(cuMemHostGetDevicePointer(&_obj, hostMemory, 0));
  }

  explicit DeviceMemory(const DeviceMemory &other, size_t offset, size_t size)
      : _size(size) {
    if (size + offset > other.size()) {
      throw Error(CUDA_ERROR_INVALID_VALUE);
    }
    _obj = reinterpret_cast<CUdeviceptr>(reinterpret_cast<char *>(other._obj) +
                                         offset);
  }

  void memset(unsigned char value, size_t size) {
    checkCudaCall(cuMemsetD8(_obj, value, size));
  }

  void memset(unsigned short value, size_t size) {
    checkCudaCall(cuMemsetD16(_obj, value, size));
  }

  void memset(unsigned int value, size_t size) {
    checkCudaCall(cuMemsetD32(_obj, value, size));
  }

  void memset2D(unsigned char value, size_t pitch, size_t width,
                size_t height) {
#if defined(__HIP__)
    checkCudaCall(hipMemset2D(_obj, pitch, value, width, height));
#else
    checkCudaCall(cuMemsetD2D8(_obj, pitch, value, width, height));
#endif
  }

  void memset2D(unsigned short value, size_t pitch, size_t width,
                size_t height) {
#if defined(__HIP__)
    checkCudaCall(hipMemset2D(_obj, pitch, value, width, height));
#else
    checkCudaCall(cuMemsetD2D16(_obj, pitch, value, width, height));
#endif
  }

  void memset2D(unsigned int value, size_t pitch, size_t width, size_t height) {
#if defined(__HIP__)
    checkCudaCall(hipMemset2D(_obj, pitch, value, width, height));
#else
    checkCudaCall(cuMemsetD2D32(_obj, pitch, value, width, height));
#endif
  }

  void zero(size_t size) { memset(static_cast<unsigned char>(0), size); }

  const void *parameter()
      const  // used to construct parameter list for launchKernel();
  {
    return &_obj;
  }

  template <typename T>
  operator T *() {
    checkPointerAccess<CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_UNIFIED>(_obj);
    return reinterpret_cast<T *>(_obj);
  }

  template <typename T>
  operator T *() const {
    checkPointerAccess<CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_UNIFIED>(_obj);
    return reinterpret_cast<T const *>(_obj);
  }

  size_t size() const { return _size; }

#if !defined(__HIP__)
  // Virtual memory management helpers. Address ranges, mappings, and generic
  // allocation handles returned by or passed to these methods are non-owning;
  // callers must pair addressReserve with addressFree, map with unmap, and
  // release imported handles with release().
  void getHandleForAddressRange(void *handle, CUmemRangeHandleType handleType,
                                unsigned long long flags = 0) const;
  static void exportToShareableHandle(void *shareableHandle,
                                      CUmemGenericAllocationHandle handle,
                                      CUmemAllocationHandleType handleType,
                                      unsigned long long flags = 0);
  static CUmemGenericAllocationHandle importFromShareableHandle(
      void *osHandle, CUmemAllocationHandleType handleType);
  static void release(CUmemGenericAllocationHandle handle);
  static DeviceMemory addressReserve(size_t size, size_t alignment,
                                     CUdeviceptr address = 0,
                                     unsigned long long flags = 0);
  static void addressFree(CUdeviceptr address, size_t size);
  void map(size_t size, size_t offset, CUmemGenericAllocationHandle handle,
           unsigned long long flags = 0);
  static void unmap(CUdeviceptr address, size_t size);
  void setAccess(size_t size, const CUmemAccessDesc *accessDesc, size_t count);
  static unsigned long long getAccess(const CUmemLocation *location,
                                      CUdeviceptr address);
  static void allocationGranularity(size_t &granularity,
                                    const CUmemAllocationProp &prop,
                                    CUmemAllocationGranularity_flags option);
  void getRangeAttribute(CUmem_range_attribute attribute, void *data,
                         size_t dataSize, size_t count) const;
  void getRangeAttributes(void **data, size_t *dataSizes,
                          CUmem_range_attribute *attributes,
                          size_t numAttributes, size_t count) const;
#endif

 private:
  size_t _size;
};

constexpr unsigned int CU_GRAPH_DEFAULT = 0;

class GraphNode : public Wrapper<CUgraphNode> {
 public:
  GraphNode() = default;
  // cppcheck-suppress noExplicitConstructor
  GraphNode(CUgraphNode &node) : Wrapper(node) {};

  CUgraphNode *getNode() { return &_obj; };
};

class GraphKernelNodeParams : public Wrapper<CUDA_KERNEL_NODE_PARAMS> {
 public:
  GraphKernelNodeParams(const Function &function, unsigned gridDimX,
                        unsigned gridDimY, unsigned gridDimZ,
                        unsigned blockDimX, unsigned blockDimY,
                        unsigned blockDimZ, unsigned sharedMemBytes,
                        const std::vector<const void *> &params) {
    _obj.func = function;
#if defined(__HIP__)
    _obj.blockDim = {blockDimX, blockDimY, blockDimZ};
    _obj.gridDim = {gridDimX, gridDimY, gridDimZ};
#else
    _obj.blockDimX = blockDimX;
    _obj.blockDimY = blockDimY;
    _obj.blockDimZ = blockDimZ;
    _obj.gridDimX = gridDimX;
    _obj.gridDimY = gridDimY;
    _obj.gridDimZ = gridDimZ;
#endif
    _obj.sharedMemBytes = sharedMemBytes;
    _obj.kernelParams = const_cast<void **>(params.data());
    _obj.extra = nullptr;
  }
};

class GraphHostNodeParams : public Wrapper<CUDA_HOST_NODE_PARAMS> {
 public:
  GraphHostNodeParams(void (*fn)(void *), void *data) {
    _obj.fn = fn;
    _obj.userData = data;
  }
};

class GraphDevMemAllocNodeParams : public Wrapper<CUDA_MEM_ALLOC_NODE_PARAMS> {
 public:
  GraphDevMemAllocNodeParams(const Device &dev, size_t size) {
    _obj.bytesize = size;
    _obj.poolProps.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
    _obj.poolProps.location.id = dev.getOrdinal();
    _obj.poolProps.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  }

  const CUdeviceptr &getDevPtr() { return _obj.dptr; }

  const void *parameter() { return DeviceMemory(_obj.dptr).parameter(); }

  const DeviceMemory getDeviceMemory() {
    return DeviceMemory(_obj.dptr, _obj.bytesize);
  }
};

class GraphMemCopyToDeviceNodeParams : public Wrapper<CUDA_MEMCPY3D> {
 public:
  GraphMemCopyToDeviceNodeParams(const CUdeviceptr &dst, const void *src,
                                 size_t element_size, size_t size_x,
                                 size_t size_y, size_t size_z,
                                 size_t pitch = 0) {
    _obj = {0};

#if defined(__HIP__)
    if (pitch == 0) {
      pitch = size_x * element_size;
    }
    _obj.srcPtr = make_hipPitchedPtr(const_cast<void *>(src),
                                     element_size * size_x, size_x, size_y);
    _obj.dstPtr =
        make_hipPitchedPtr(const_cast<void *>(dst), pitch, size_x, size_y);

    _obj.extent = make_hipExtent(size_x * element_size, size_y, size_z);
    _obj.kind = hipMemcpyHostToDevice;
#else
    _obj.srcMemoryType = CU_MEMORYTYPE_HOST;
    _obj.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    _obj.srcHost = src;
    _obj.dstDevice = dst;
    _obj.srcXInBytes = 0;
    _obj.srcY = 0;
    _obj.srcZ = 0;
    _obj.dstXInBytes = 0;
    _obj.dstY = 0;
    _obj.dstZ = 0;

    _obj.WidthInBytes = size_x * element_size;
    _obj.Height = size_y;
    _obj.Depth = size_z;
#endif
  }
};

class GraphMemCopyToHostNodeParams : public Wrapper<CUDA_MEMCPY3D> {
 public:
  GraphMemCopyToHostNodeParams(void *dst, const CUdeviceptr &src,
                               size_t element_size, size_t size_x,
                               size_t size_y, size_t size_z, size_t pitch = 0) {
    _obj = {0};

#if defined(__HIP__)
    if (pitch == 0) {
      pitch = size_x * element_size;
    }
    _obj.srcPtr =
        make_hipPitchedPtr(const_cast<void *>(src), pitch, size_x, size_y);
    _obj.dstPtr = make_hipPitchedPtr(const_cast<void *>(dst),
                                     element_size * size_x, size_x, size_y);

    _obj.extent = make_hipExtent(size_x * element_size, size_y, size_z);
    _obj.kind = hipMemcpyDeviceToHost;
#else
    _obj.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    _obj.dstMemoryType = CU_MEMORYTYPE_HOST;
    _obj.srcDevice = src;
    _obj.dstHost = dst;
    _obj.srcXInBytes = 0;
    _obj.srcY = 0;
    _obj.srcZ = 0;
    _obj.dstXInBytes = 0;
    _obj.dstY = 0;
    _obj.dstZ = 0;
    _obj.WidthInBytes = size_x;
    _obj.Height = size_y;
    _obj.Depth = size_z;
#endif
  }
};

class Graph : public Wrapper<CUgraph> {
 public:
  explicit Graph(cu::Context &context, CUgraph &graph)
      : Wrapper(graph), _context(context) {};

  explicit Graph(cu::Context &context, CUgraph graph, bool takeOwnership)
      : Wrapper(graph), _context(context) {
    if (takeOwnership) {
      manager = std::shared_ptr<CUgraph>(new CUgraph(_obj), [](CUgraph *ptr) {
        checkCudaCall(cuGraphDestroy(*ptr));
        delete ptr;
      });
    }
  }

  explicit Graph(cu::Context &context, unsigned int flags = CU_GRAPH_DEFAULT)
      : _context(context) {
    checkCudaCall(cuGraphCreate(&_obj, flags));
    manager = std::shared_ptr<CUgraph>(new CUgraph(_obj), [](CUgraph *ptr) {
      checkCudaCall(cuGraphDestroy(*ptr));
      delete ptr;
    });
  }

  void addKernelNode(GraphNode &node,
                     const std::vector<CUgraphNode> &dependencies,
                     GraphKernelNodeParams &params) {
    checkCudaCall(cuGraphAddKernelNode(
        node.getNode(), _obj, dependencies.data(), dependencies.size(),
        reinterpret_cast<CUDA_KERNEL_NODE_PARAMS *>(&params)));
  }

  void addHostNode(GraphNode &node,
                   const std::vector<CUgraphNode> &dependencies,
                   GraphHostNodeParams &params) {
    checkCudaCall(cuGraphAddHostNode(
        node.getNode(), _obj, dependencies.data(), dependencies.size(),
        reinterpret_cast<CUDA_HOST_NODE_PARAMS *>(&params)));
  }

  void addDevMemFreeNode(GraphNode &node,
                         const std::vector<CUgraphNode> &dependencies,
                         const CUdeviceptr &devPtr) {
    checkCudaCall(cuGraphAddMemFreeNode(node.getNode(), _obj,
                                        dependencies.data(),
                                        dependencies.size(), devPtr));
  }

  void addMemAllocNode(GraphNode &node,
                       const std::vector<CUgraphNode> &dependencies,
                       GraphDevMemAllocNodeParams &params) {
    checkCudaCall(cuGraphAddMemAllocNode(
        node.getNode(), _obj, dependencies.data(), dependencies.size(),
        reinterpret_cast<CUDA_MEM_ALLOC_NODE_PARAMS *>(&params)));
  }

  void addMemCpyNode(GraphNode &node,
                     const std::vector<CUgraphNode> &dependencies,
                     GraphMemCopyToDeviceNodeParams &params) {
#if defined(__HIP__)
    hipMemcpy3DParms par_ = params;

    checkCudaCall(hipGraphAddMemcpyNode(
        node.getNode(), _obj, dependencies.data(), dependencies.size(), &par_));

#else
    checkCudaCall(cuGraphAddMemcpyNode(
        node.getNode(), _obj, dependencies.data(), dependencies.size(),
        reinterpret_cast<CUDA_MEMCPY3D *>(&params), _context));
#endif
  }

  void addMemCpyNode(GraphNode &node,
                     const std::vector<CUgraphNode> &dependencies,
                     GraphMemCopyToHostNodeParams &params) {
#if defined(__HIP__)
    hipMemcpy3DParms par_ = params;

    checkCudaCall(hipGraphAddMemcpyNode(
        node.getNode(), _obj, dependencies.data(), dependencies.size(), &par_));

#else
    checkCudaCall(cuGraphAddMemcpyNode(
        node.getNode(), _obj, dependencies.data(), dependencies.size(),
        reinterpret_cast<CUDA_MEMCPY3D *>(&params), _context));
#endif
  }

  void debugDotPrint(
      const std::string &path,
      CUgraphDebugDot_flags flags =
          CUgraphDebugDot_flags::CU_GRAPH_DEBUG_DOT_FLAGS_VERBOSE) {
    checkCudaCall(cuGraphDebugDotPrint(_obj, path.c_str(), flags));
  }

  CUgraphExec instantiateWithFlags(unsigned int flags = CU_GRAPH_DEFAULT) {
    CUgraphExec graph_instance;
    cu::checkCudaCall(
        cuGraphInstantiateWithFlags(&graph_instance, _obj, flags));
    return graph_instance;
  }

 private:
  cu::Context _context;
};

class GraphExec : public Wrapper<CUgraphExec> {
 public:
  explicit GraphExec(CUgraphExec &graph_exec) : Wrapper(graph_exec) {}
  explicit GraphExec(GraphExec &graph_exec) = default;

  explicit GraphExec(const Graph &graph,
                     unsigned int flags = CU_GRAPH_DEFAULT) {
    checkCudaCall(cuGraphInstantiateWithFlags(&_obj, graph, flags));
  }
};

class Stream : public Wrapper<CUstream> {
  friend class Event;

 public:
  explicit Stream(unsigned int flags = CU_STREAM_DEFAULT) {
    checkCudaCall(cuStreamCreate(&_obj, flags));
    manager = std::shared_ptr<CUstream>(new CUstream(_obj), [](CUstream *ptr) {
      checkCudaCall(cuStreamDestroy(*ptr));
      delete ptr;
    });
  }

  explicit Stream(CUstream stream) : Wrapper<CUstream>(stream) {}

  Stream(CUstream stream, bool takeOwnership) : Wrapper<CUstream>(stream) {
    if (takeOwnership) {
      manager =
          std::shared_ptr<CUstream>(new CUstream(stream), [](CUstream *ptr) {
            checkCudaCall(cuStreamDestroy(*ptr));
            delete ptr;
          });
    }
  }

  DeviceMemory memAllocAsync(size_t size) {
    CUdeviceptr ptr;
    checkCudaCall(cuMemAllocAsync(&ptr, size, _obj));
    return DeviceMemory(ptr, size);
  }

  void memFreeAsync(DeviceMemory &devMem) {
    checkCudaCall(cuMemFreeAsync(devMem, _obj));
  }

#if !defined(__HIP__)
  void memFreeAsync(CUdeviceptr devPtr) {
    checkCudaCall(cuMemFreeAsync(devPtr, _obj));
  }
#endif

  void memcpyHtoHAsync(void *dstPtr, const void *srcPtr, size_t size) {
#if defined(__HIP__)
    checkCudaCall(hipMemcpyAsync(dstPtr, srcPtr, size, hipMemcpyDefault, _obj));
#else
    checkCudaCall(cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(dstPtr),
                                reinterpret_cast<CUdeviceptr>(srcPtr), size,
                                _obj));
#endif
  }

  void memcpyHtoDAsync(DeviceMemory &devPtr, const void *hostPtr, size_t size) {
#if defined(__HIP__) && HIP_VERSION_MAJOR < 7
    checkCudaCall(
        hipMemcpyHtoDAsync(devPtr, const_cast<void *>(hostPtr), size, _obj));
#else
    checkCudaCall(cuMemcpyHtoDAsync(devPtr, hostPtr, size, _obj));
#endif
  }

  void memcpyHtoD2DAsync(const DeviceMemory &devPtr, size_t dpitch,
                         const void *hostPtr, size_t spitch, size_t width,
                         size_t height) {
#if defined(__HIP__)
    checkCudaCall(hipMemcpy2DAsync(devPtr, dpitch, hostPtr, spitch, width,
                                   height, hipMemcpyHostToDevice, _obj));
#else
    // Initialize the CUDA_MEMCPY2D structure
    CUDA_MEMCPY2D copyParams = {0};

    // Set width and height for the 2D copy
    copyParams.WidthInBytes = width;
    copyParams.Height = height;

    // Set the destination (dst)
    copyParams.dstXInBytes = 0;
    copyParams.dstY = 0;
    copyParams.dstPitch = dpitch;

    // Set the source (src)
    copyParams.srcXInBytes = 0;
    copyParams.srcY = 0;
    copyParams.srcPitch = spitch;

    copyParams.srcMemoryType = CU_MEMORYTYPE_HOST;
    copyParams.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copyParams.srcHost = hostPtr;
    copyParams.dstDevice = devPtr;

    // Call the driver API function cuMemcpy2DAsync
    checkCudaCall(cuMemcpy2DAsync(&copyParams, _obj));
#endif
  }

  void memcpyDtoH2DAsync(void *hostPtr, size_t dpitch,
                         const DeviceMemory &devPtr, size_t spitch,
                         size_t width, size_t height) {
#if defined(__HIP__)
    checkCudaCall(hipMemcpy2DAsync(hostPtr, dpitch, devPtr, spitch, width,
                                   height, hipMemcpyDeviceToHost, _obj));
#else
    // Initialize the CUDA_MEMCPY2D structure
    CUDA_MEMCPY2D copyParams = {0};

    // Set width and height for the 2D copy
    copyParams.WidthInBytes = width;
    copyParams.Height = height;

    // Set the destination (dst)
    copyParams.dstXInBytes = 0;
    copyParams.dstY = 0;
    copyParams.dstPitch = dpitch;

    // Set the source (src)
    copyParams.srcXInBytes = 0;
    copyParams.srcY = 0;
    copyParams.srcPitch = spitch;

    copyParams.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copyParams.dstMemoryType = CU_MEMORYTYPE_HOST;
    copyParams.srcDevice = devPtr;
    copyParams.dstHost = hostPtr;

    // Call the driver API function cuMemcpy2DAsync
    checkCudaCall(cuMemcpy2DAsync(&copyParams, _obj));
#endif
  }

  void memcpyHtoDAsync(CUdeviceptr devPtr, const void *hostPtr, size_t size) {
#if defined(__HIP__)
    checkCudaCall(
        hipMemcpyHtoDAsync(devPtr, const_cast<void *>(hostPtr), size, _obj));
#else
    checkCudaCall(cuMemcpyHtoDAsync(devPtr, hostPtr, size, _obj));
#endif
  }

  void memcpyDtoHAsync(void *hostPtr, const DeviceMemory &devPtr, size_t size) {
    checkCudaCall(cuMemcpyDtoHAsync(hostPtr, devPtr, size, _obj));
  }

  void memcpyDtoHAsync(void *hostPtr, CUdeviceptr devPtr, size_t size) {
    checkCudaCall(cuMemcpyDtoHAsync(hostPtr, devPtr, size, _obj));
  }

  void memcpyDtoDAsync(DeviceMemory &dstPtr, DeviceMemory &srcPtr,
                       size_t size) {
#if defined(__HIP__)
    checkCudaCall(hipMemcpyAsync(dstPtr, srcPtr, size, hipMemcpyDefault, _obj));
#else
    checkCudaCall(cuMemcpyAsync(dstPtr, srcPtr, size, _obj));
#endif
  }

  void memPrefetchAsync(DeviceMemory &devPtr, size_t size) {
#if CUDA_VERSION >= 13000
    CUmemLocation memLocation;
    memLocation.type = CU_MEM_LOCATION_TYPE_HOST;
    memLocation.id = 0;
    checkCudaCall(cuMemPrefetchAsync(devPtr, size, memLocation, 0, _obj));
#else
    checkCudaCall(cuMemPrefetchAsync(devPtr, size, CU_DEVICE_CPU, _obj));
#endif
  }

  void memPrefetchAsync(DeviceMemory &devPtr, size_t size, Device &dstDevice) {
#if CUDA_VERSION >= 13000
    CUmemLocation memLocation;
    memLocation.type = CU_MEM_LOCATION_TYPE_DEVICE;
    memLocation.id = 0;
    checkCudaCall(cuMemPrefetchAsync(devPtr, size, memLocation, 0, _obj));
#else
    checkCudaCall(cuMemPrefetchAsync(devPtr, size, dstDevice, _obj));
#endif
  }

  void memsetAsync(DeviceMemory &devPtr, unsigned char value, size_t size) {
    checkCudaCall(cuMemsetD8Async(devPtr, value, size, _obj));
  }

  void memsetAsync(DeviceMemory &devPtr, unsigned short value, size_t size) {
    checkCudaCall(cuMemsetD16Async(devPtr, value, size, _obj));
  }

  void memsetAsync(DeviceMemory &devPtr, unsigned int value, size_t size) {
    checkCudaCall(cuMemsetD32Async(devPtr, value, size, _obj));
  }

  void memset2DAsync(DeviceMemory &devPtr, unsigned char value, size_t pitch,
                     size_t width, size_t height) {
#if defined(__HIP__)
    checkCudaCall(hipMemset2DAsync(devPtr, pitch, value, width, height, _obj));
#else
    checkCudaCall(cuMemsetD2D8Async(devPtr, pitch, value, width, height, _obj));
#endif
  }

  void memset2DAsync(DeviceMemory &devPtr, unsigned short value, size_t pitch,
                     size_t width, size_t height) {
#if defined(__HIP__)
    checkCudaCall(hipMemset2DAsync(devPtr, pitch, value, width, height, _obj));
#else
    checkCudaCall(
        cuMemsetD2D16Async(devPtr, pitch, value, width, height, _obj));
#endif
  }

  void memset2DAsync(DeviceMemory &devPtr, unsigned int value, size_t pitch,
                     size_t width, size_t height) {
#if defined(__HIP__)
    checkCudaCall(hipMemset2DAsync(devPtr, pitch, value, width, height, _obj));
#else
    checkCudaCall(
        cuMemsetD2D32Async(devPtr, pitch, value, width, height, _obj));
#endif
  }

  void zero(DeviceMemory &devPtr, size_t size) {
    memsetAsync(devPtr, static_cast<unsigned char>(0), size);
  }

  void zero2D(DeviceMemory &devPtr, size_t pitch, size_t width, size_t height) {
    memset2DAsync(devPtr, static_cast<unsigned char>(0), pitch, width, height);
  }

  void launchKernel(Function &function, unsigned gridX, unsigned gridY,
                    unsigned gridZ, unsigned blockX, unsigned blockY,
                    unsigned blockZ, unsigned sharedMemBytes,
                    const std::vector<const void *> &parameters) {
    checkCudaCall(cuLaunchKernel(function, gridX, gridY, gridZ, blockX, blockY,
                                 blockZ, sharedMemBytes, _obj,
                                 const_cast<void **>(&parameters[0]), nullptr));
  }

#if CUDART_VERSION >= 9000
  void launchCooperativeKernel(Function &function, unsigned gridX,
                               unsigned gridY, unsigned gridZ, unsigned blockX,
                               unsigned blockY, unsigned blockZ,
                               unsigned sharedMemBytes,
                               const std::vector<const void *> &parameters) {
    checkCudaCall(cuLaunchCooperativeKernel(
        function, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes,
        _obj, const_cast<void **>(&parameters[0])));
  }
#endif

  void graphLaunch(GraphExec &graph) {
    checkCudaCall(cuGraphLaunch(graph, _obj));
  }

  void query() {
    checkCudaCall(cuStreamQuery(_obj));  // unsuccessful result throws cu::Error
  }

  void synchronize() { checkCudaCall(cuStreamSynchronize(_obj)); }

  void wait(Event &event) { checkCudaCall(cuStreamWaitEvent(_obj, event, 0)); }

#if !defined(__HIP__) && CUDA_VERSION >= 13010
  void getDevResource(CUdevResource &resource, CUdevResourceType type) const {
    checkCudaCall(cuStreamGetDevResource(_obj, &resource, type));
  }
#endif

#if !defined(__HIP__)
  CUgreenCtx getGreenCtx() const {
    CUgreenCtx greenCtx;
    checkCudaCall(cuStreamGetGreenCtx(_obj, &greenCtx));
    return greenCtx;
  }
#endif

  void addCallback(CUstreamCallback callback, void *userData,
                   unsigned int flags = 0) {
    checkCudaCall(cuStreamAddCallback(_obj, callback, userData, flags));
  }

  void launchHostFunc(CUhostFn fn, void *userData = nullptr) {
    checkCudaCall(cuLaunchHostFunc(_obj, fn, userData));
  }

  void record(Event &event) { checkCudaCall(cuEventRecord(event, _obj)); }

  void record(Event &event, unsigned int flags) {
    checkCudaCall(cuEventRecordWithFlags(event, _obj, flags));
  }

#if !defined(__HIP__)
  void batchMemOp(unsigned count, CUstreamBatchMemOpParams *paramArray,
                  unsigned flags) {
    checkCudaCall(cuStreamBatchMemOp(_obj, count, paramArray, flags));
  }
#endif

  void waitValue32(CUdeviceptr addr, cuuint32_t value, unsigned flags) const {
    checkCudaCall(cuStreamWaitValue32(_obj, addr, value, flags));
  }

  void writeValue32(CUdeviceptr addr, cuuint32_t value, unsigned flags) {
    checkCudaCall(cuStreamWriteValue32(_obj, addr, value, flags));
  }
#if !defined(__HIP__)
  void beginCapture(CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_GLOBAL);
  // For capture started with beginCapture, returns a new graph handle owned by
  // the caller (destroy with cuGraphDestroy or adopt with Graph). For capture
  // started with beginCaptureToGraph, returns the existing graph handle without
  // transferring ownership.
  CUgraph endCapture();
  CUstreamCaptureStatus isCapturing() const;
  unsigned int getFlags() const;
  int getPriority() const;
  void waitValue64(CUdeviceptr addr, cuuint64_t value, unsigned flags) const;
  void writeValue64(CUdeviceptr addr, cuuint64_t value, unsigned flags);
  void attachMemAsync(CUdeviceptr address, size_t length = 0,
                      unsigned int flags = 0);
  void beginCaptureToGraph(
      Graph &graph, CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_GLOBAL);
  void updateCaptureDependencies(CUgraphNode *dependencies,
                                 size_t numDependencies,
                                 unsigned int flags = 0);
  unsigned long long getStreamId() const;
#endif
};

#if !defined(__HIP__)
class GreenContext : public Wrapper<CUgreenCtx> {
 public:
  GreenContext(CUdevResourceDesc desc, Device &device,
               unsigned int flags = CU_GREEN_CTX_DEFAULT_STREAM) {
    checkCudaCall(cuGreenCtxCreate(&_obj, desc, device, flags));
    manager =
        std::shared_ptr<CUgreenCtx>(new CUgreenCtx(_obj), [](CUgreenCtx *ptr) {
          if (*ptr) cuGreenCtxDestroy(*ptr);
          delete ptr;
        });
  }

  void getDevResource(CUdevResource &resource, CUdevResourceType type) const {
    checkCudaCall(cuGreenCtxGetDevResource(_obj, &resource, type));
  }

#if CUDA_VERSION >= 13000
  unsigned long long getId() const {
    unsigned long long id{};
    checkCudaCall(cuGreenCtxGetId(_obj, &id));
    return id;
  }
#endif

  Stream createStream(unsigned int flags = 0, int priority = 0) const {
    CUstream stream;
    checkCudaCall(cuGreenCtxStreamCreate(&stream, _obj, flags, priority));
    return Stream(stream, true);
  }

  void recordEvent(Event &event) const {
    checkCudaCall(cuGreenCtxRecordEvent(_obj, static_cast<CUevent>(event)));
  }

  void waitEvent(Event &event) const {
    checkCudaCall(cuGreenCtxWaitEvent(_obj, static_cast<CUevent>(event)));
  }

  operator Context() {
    CUcontext context{};
    checkCudaCall(cuCtxFromGreenCtx(&context, _obj));
    return Context(context);
  }
};

#endif

inline void Event::record(Stream &stream) {
  checkCudaCall(cuEventRecord(_obj, stream._obj));
}

inline void Event::record(Stream &stream, unsigned int flags) {
  checkCudaCall(cuEventRecordWithFlags(_obj, stream._obj, flags));
}

#if !defined(__HIP__)

// --- CUDA driver API additions (split from amd-port) ---

inline void memGetHandleForAddressRange(void *handle, CUdeviceptr dptr,
                                        size_t size,
                                        CUmemRangeHandleType handleType,
                                        unsigned long long flags) {
  checkCudaCall(
      cuMemGetHandleForAddressRange(handle, dptr, size, handleType, flags));
}

inline void pointerGetAttribute(void *data, CUpointer_attribute attribute,
                                CUdeviceptr ptr) {
  checkCudaCall(cuPointerGetAttribute(data, attribute, ptr));
}

inline void pointerGetAttributes(unsigned int numAttributes,
                                 CUpointer_attribute *attributes, void **data,
                                 CUdeviceptr ptr) {
  checkCudaCall(cuPointerGetAttributes(numAttributes, attributes, data, ptr));
}

inline void Context::getStreamPriorityRange(int &leastPriority,
                                            int &greatestPriority) {
  checkCudaCall(cuCtxGetStreamPriorityRange(&leastPriority, &greatestPriority));
}

inline Context Device::primaryContext() const {
  CUcontext ctx{};
  checkCudaCall(cuDevicePrimaryCtxRetain(&ctx, _obj));
  return Context(ctx);
}

inline void Device::primaryContextRelease() const {
  checkCudaCall(cuDevicePrimaryCtxRelease(_obj));
}

inline void Device::primaryContextReset() const {
  checkCudaCall(cuDevicePrimaryCtxReset(_obj));
}

inline unsigned int Device::primaryContextGetFlags(int &active) const {
  unsigned int flags{};
  checkCudaCall(cuDevicePrimaryCtxGetState(_obj, &flags, &active));
  return flags;
}

inline void Device::primaryContextSetFlags(unsigned int flags) const {
  checkCudaCall(cuDevicePrimaryCtxSetFlags(_obj, flags));
}

inline unsigned int Context::getFlags() {
  unsigned int flags{};
  checkCudaCall(cuCtxGetFlags(&flags));
  return flags;
}

inline void Context::setFlags(unsigned int flags) {
  checkCudaCall(cuCtxSetFlags(flags));
}

inline void Context::getExecAffinity(CUexecAffinityParam *pExecAffinity,
                                     CUexecAffinityType type) {
  checkCudaCall(cuCtxGetExecAffinity(pExecAffinity, type));
}

inline void Context::resetPersistingL2Cache() {
  checkCudaCall(cuCtxResetPersistingL2Cache());
}

inline int Function::occupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int blockSize, size_t dynamicSMemSize, unsigned int flags) {
  int numBlocks{};
  checkCudaCall(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
      &numBlocks, _obj, blockSize, dynamicSMemSize, flags));
  return numBlocks;
}

inline size_t Function::occupancyAvailableDynamicSMemPerBlock(
    int numBlocks, int blockSize) const {
  size_t dynamicSmemSize{};
  checkCudaCall(cuOccupancyAvailableDynamicSMemPerBlock(&dynamicSmemSize, _obj,
                                                        numBlocks, blockSize));
  return dynamicSmemSize;
}

inline void DeviceMemory::getHandleForAddressRange(
    void *handle, CUmemRangeHandleType handleType,
    unsigned long long flags) const {
  checkCudaCall(
      cuMemGetHandleForAddressRange(handle, _obj, _size, handleType, flags));
}

inline void DeviceMemory::exportToShareableHandle(
    void *shareableHandle, CUmemGenericAllocationHandle handle,
    CUmemAllocationHandleType handleType, unsigned long long flags) {
  checkCudaCall(
      cuMemExportToShareableHandle(shareableHandle, handle, handleType, flags));
}

inline CUmemGenericAllocationHandle DeviceMemory::importFromShareableHandle(
    void *osHandle, CUmemAllocationHandleType handleType) {
  CUmemGenericAllocationHandle handle{};
  checkCudaCall(cuMemImportFromShareableHandle(&handle, osHandle, handleType));
  return handle;
}

inline void DeviceMemory::release(CUmemGenericAllocationHandle handle) {
  checkCudaCall(cuMemRelease(handle));
}

inline DeviceMemory DeviceMemory::addressReserve(size_t size, size_t alignment,
                                                 CUdeviceptr address,
                                                 unsigned long long flags) {
  CUdeviceptr ptr{};
  checkCudaCall(cuMemAddressReserve(&ptr, size, alignment, address, flags));
  return DeviceMemory(ptr, size);
}

inline void DeviceMemory::addressFree(CUdeviceptr address, size_t size) {
  checkCudaCall(cuMemAddressFree(address, size));
}

inline void DeviceMemory::map(size_t size, size_t offset,
                              CUmemGenericAllocationHandle handle,
                              unsigned long long flags) {
  checkCudaCall(cuMemMap(_obj, size, offset, handle, flags));
}

inline void DeviceMemory::unmap(CUdeviceptr address, size_t size) {
  checkCudaCall(cuMemUnmap(address, size));
}

inline void DeviceMemory::setAccess(size_t size,
                                    const CUmemAccessDesc *accessDesc,
                                    size_t count) {
  checkCudaCall(cuMemSetAccess(_obj, size, accessDesc, count));
}

inline unsigned long long DeviceMemory::getAccess(const CUmemLocation *location,
                                                  CUdeviceptr address) {
  unsigned long long flags{};
  checkCudaCall(cuMemGetAccess(&flags, location, address));
  return flags;
}

inline void DeviceMemory::allocationGranularity(
    size_t &granularity, const CUmemAllocationProp &prop,
    CUmemAllocationGranularity_flags option) {
  checkCudaCall(cuMemGetAllocationGranularity(&granularity, &prop, option));
}

inline void DeviceMemory::getRangeAttribute(CUmem_range_attribute attribute,
                                            void *data, size_t dataSize,
                                            size_t count) const {
  checkCudaCall(cuMemRangeGetAttribute(data, dataSize, attribute, _obj, count));
}

inline void DeviceMemory::getRangeAttributes(void **data, size_t *dataSizes,
                                             CUmem_range_attribute *attributes,
                                             size_t numAttributes,
                                             size_t count) const {
  checkCudaCall(cuMemRangeGetAttributes(data, dataSizes, attributes,
                                        numAttributes, _obj, count));
}

inline MemPool::MemPool(const Device &device,
                        CUmemAllocationHandleType handleTypes) {
  CUmemPoolProps props{};
  props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  props.handleTypes = handleTypes;
  props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  props.location.id = static_cast<int>(device);
  checkCudaCall(cuMemPoolCreate(&_obj, &props));
  attachManager();
}

inline MemPool::MemPool(CUmemoryPool pool) : Wrapper<CUmemoryPool>(pool) {}

inline void MemPool::attachManager() {
  manager = std::shared_ptr<CUmemoryPool>(
      new CUmemoryPool(_obj), [](CUmemoryPool *ptr) {
        checkCudaCall(cuMemPoolDestroy(*ptr));
        delete ptr;
      });
}

inline void MemPool::setAttribute(CUmemPool_attribute attr, const void *value) {
  checkCudaCall(cuMemPoolSetAttribute(_obj, attr, const_cast<void *>(value)));
}

inline void MemPool::getAttribute(CUmemPool_attribute attr, void *value) const {
  checkCudaCall(cuMemPoolGetAttribute(_obj, attr, value));
}

inline CUdeviceptr MemPool::allocFromPoolAsync(size_t size,
                                               const Stream &stream) {
  CUdeviceptr ptr{};
  checkCudaCall(
      cuMemAllocFromPoolAsync(&ptr, size, _obj, static_cast<CUstream>(stream)));
  return ptr;
}

inline void MemPool::trimTo(size_t minBytesToKeep) const {
  checkCudaCall(cuMemPoolTrimTo(_obj, minBytesToKeep));
}

inline void MemPool::setAccess(const CUmemAccessDesc *map, size_t count) {
  checkCudaCall(cuMemPoolSetAccess(_obj, map, count));
}

inline CUmemAccess_flags MemPool::getAccess(
    const CUmemLocation &location) const {
  CUmemAccess_flags flags{};
  checkCudaCall(
      cuMemPoolGetAccess(&flags, _obj, const_cast<CUmemLocation *>(&location)));
  return flags;
}

inline void MemPool::exportToShareableHandle(
    void *handle, CUmemAllocationHandleType handleType,
    unsigned long long flags) const {
  checkCudaCall(
      cuMemPoolExportToShareableHandle(handle, _obj, handleType, flags));
}

inline void MemPool::exportPointer(CUmemPoolPtrExportData &shareData,
                                   CUdeviceptr ptr) const {
  checkCudaCall(cuMemPoolExportPointer(&shareData, ptr));
}

inline CUdeviceptr MemPool::importPointer(
    const CUmemPoolPtrExportData &shareData) {
  CUdeviceptr ptr{};
  checkCudaCall(cuMemPoolImportPointer(
      &ptr, _obj, const_cast<CUmemPoolPtrExportData *>(&shareData)));
  return ptr;
}

inline MemPool MemPool::importFromShareableHandle(
    void *handle, CUmemAllocationHandleType handleType,
    unsigned long long flags) {
  CUmemoryPool pool{};
  checkCudaCall(
      cuMemPoolImportFromShareableHandle(&pool, handle, handleType, flags));
  MemPool imported(pool);
  imported.attachManager();
  return imported;
}

inline void Stream::beginCapture(CUstreamCaptureMode mode) {
  checkCudaCall(cuStreamBeginCapture(_obj, mode));
}

inline CUgraph Stream::endCapture() {
  CUgraph graph{};
  checkCudaCall(cuStreamEndCapture(_obj, &graph));
  return graph;
}

inline CUstreamCaptureStatus Stream::isCapturing() const {
  CUstreamCaptureStatus status{};
  checkCudaCall(cuStreamIsCapturing(_obj, &status));
  return status;
}

inline unsigned int Stream::getFlags() const {
  unsigned int flags{};
  checkCudaCall(cuStreamGetFlags(_obj, &flags));
  return flags;
}

inline int Stream::getPriority() const {
  int priority{};
  checkCudaCall(cuStreamGetPriority(_obj, &priority));
  return priority;
}

inline void Stream::waitValue64(CUdeviceptr addr, cuuint64_t value,
                                unsigned flags) const {
  checkCudaCall(cuStreamWaitValue64(_obj, addr, value, flags));
}

inline void Stream::writeValue64(CUdeviceptr addr, cuuint64_t value,
                                 unsigned flags) {
  checkCudaCall(cuStreamWriteValue64(_obj, addr, value, flags));
}

inline void Stream::attachMemAsync(CUdeviceptr address, size_t length,
                                   unsigned int flags) {
  checkCudaCall(cuStreamAttachMemAsync(_obj, address, length, flags));
}

inline void Stream::beginCaptureToGraph(Graph &graph,
                                        CUstreamCaptureMode mode) {
  checkCudaCall(cuStreamBeginCaptureToGraph(_obj, static_cast<CUgraph>(graph),
                                            nullptr, nullptr, 0, mode));
}

inline void Stream::updateCaptureDependencies(CUgraphNode *dependencies,
                                              size_t numDependencies,
                                              unsigned int flags) {
#if CUDA_VERSION >= 13000
  checkCudaCall(cuStreamUpdateCaptureDependencies(_obj, dependencies, nullptr,
                                                  numDependencies, flags));
#else
  checkCudaCall(cuStreamUpdateCaptureDependencies(_obj, dependencies,
                                                  numDependencies, flags));
#endif
}

inline unsigned long long Stream::getStreamId() const {
  unsigned long long streamId{};
  checkCudaCall(cuStreamGetId(_obj, &streamId));
  return streamId;
}

#endif  // !defined(__HIP__)

}  // namespace cu

#endif
