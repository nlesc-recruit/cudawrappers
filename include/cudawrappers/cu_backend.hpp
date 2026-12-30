#if !defined CU_BACKEND_H
#define CU_BACKEND_H

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <type_traits>
#include <unordered_map>
#include <vector>

typedef int CUresult_b;
typedef int CUdevice_b;
typedef void* CUcontext_b;
typedef void* CUmodule_b;
typedef void* CUfunction_b;
typedef void* CUstream_b;
typedef void* CUevent_b;
typedef unsigned long long CUdeviceptr_b;
typedef void* CUmemoryPool_b;
typedef void* CUgraph_b;
typedef void* CUgraphExec_b;
typedef void* CUgraphNode_b;

struct CUuuid_b {
  char bytes[16];
};

struct CUdevprop_b {
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int sharedMemPerBlock;
  int totalConstantMemory;
  int SIMDWidth;
  int memPitch;
  int regsPerBlock;
  int clockRate;
  int textureAlign;
};

struct CUmemPoolProps_b {
  int type;
  int location;
  void* handle;
  unsigned long long reserved;
};

struct CUDA_MEMCPY2D_b {
  unsigned int srcXInBytes;
  unsigned int srcY;
  unsigned int srcZ;
  unsigned int srcLOD;
  int srcMemoryType;
  const void* srcHost;
  CUdeviceptr_b srcDevice;
  void* srcArray;
  unsigned int srcPitch;
  unsigned int srcHeight;
  unsigned int dstXInBytes;
  unsigned int dstY;
  unsigned int dstZ;
  unsigned int dstLOD;
  int dstMemoryType;
  void* dstHost;
  CUdeviceptr_b dstDevice;
  void* dstArray;
  unsigned int dstPitch;
  unsigned int dstHeight;
  unsigned int WidthInBytes;
  unsigned int Height;
  unsigned int Depth;
};

struct CUDA_MEMCPY3D_b {
  unsigned int srcXInBytes;
  unsigned int srcY;
  unsigned int srcZ;
  unsigned int srcLOD;
  int srcMemoryType;
  const void* srcHost;
  CUdeviceptr_b srcDevice;
  void* srcArray;
  unsigned int srcPitch;
  unsigned int srcHeight;
  unsigned int dstXInBytes;
  unsigned int dstY;
  unsigned int dstZ;
  unsigned int dstLOD;
  int dstMemoryType;
  void* dstHost;
  CUdeviceptr_b dstDevice;
  void* dstArray;
  unsigned int dstPitch;
  unsigned int dstHeight;
  unsigned int WidthInBytes;
  unsigned int Height;
  unsigned int Depth;
};

struct CUDA_KERNEL_NODE_PARAMS_b {
  CUfunction_b fn;
  unsigned int gridDimX;
  unsigned int gridDimY;
  unsigned int gridDimZ;
  unsigned int blockDimX;
  unsigned int blockDimY;
  unsigned int blockDimZ;
  unsigned int sharedMemBytes;
  void** kernelParams;
  void** extra;
};

struct CUDA_HOST_NODE_PARAMS_b {
  void (*fn)(void*);
  void* userData;
};

struct CUDA_MEM_ALLOC_NODE_PARAMS_b {
  char _opaque[48];
};

typedef void (*CUhostFn_b)(void*);
typedef void (*CUstreamCallback_b)(CUstream_b, CUresult_b, void*);

struct Backend {
  void* lib;

  CUresult_b (*init)(unsigned int);
  CUresult_b (*driverGetVersion)(int*);
  CUresult_b (*getErrorString)(CUresult_b, const char**);
  CUresult_b (*getErrorName)(CUresult_b, const char**);

  CUresult_b (*deviceGetCount)(int*);
  CUresult_b (*deviceGet)(CUdevice_b*, int);
  CUresult_b (*deviceGetAttribute)(int*, int, CUdevice_b);
  CUresult_b (*deviceGetName)(char*, int, CUdevice_b);
  CUresult_b (*deviceGetArchName)(char*, int, CUdevice_b);
  CUresult_b (*deviceGetUuid)(CUuuid_b*, CUdevice_b);
  CUresult_b (*deviceGetPCIBusId)(char*, int, CUdevice_b);
  CUresult_b (*deviceGetByPCIBusId)(CUdevice_b*, const char*);
  CUresult_b (*deviceTotalMem)(size_t*, CUdevice_b);
  CUresult_b (*deviceGetDefaultMemPool)(CUmemoryPool_b*, CUdevice_b);
  CUresult_b (*deviceGetMemPool)(CUmemoryPool_b*, CUdevice_b);
  CUresult_b (*deviceSetMemPool)(CUdevice_b, CUmemoryPool_b);
  CUresult_b (*deviceGetLuid)(char*, unsigned int*, CUdevice_b);
  CUresult_b (*deviceGetP2PAttribute)(int*, int, CUdevice_b, CUdevice_b);
  CUresult_b (*deviceGetHostAtomicCapabilities)(unsigned int*, const void*,
                                                unsigned int, CUdevice_b);
  CUresult_b (*deviceGetP2PAtomicCapabilities)(unsigned int*, const void*,
                                               unsigned int, CUdevice_b,
                                               CUdevice_b);
  CUresult_b (*deviceRegisterAsyncNotification)(CUdevice_b, void*, void*,
                                                void*);
  CUresult_b (*deviceUnregisterAsyncNotification)(CUdevice_b, void*);
  CUresult_b (*deviceCanAccessPeer)(int*, CUdevice_b, CUdevice_b);
  CUresult_b (*deviceGetTexture1DLinearMaxWidth)(size_t*, int, unsigned int,
                                                 CUdevice_b);
  CUresult_b (*deviceGraphMemTrim)(CUdevice_b);
  CUresult_b (*deviceGetGraphMemAttribute)(CUdevice_b, int, void*);
  CUresult_b (*deviceSetGraphMemAttribute)(CUdevice_b, int, void*);
  CUresult_b (*deviceGetExecAffinitySupport)(int*, int, CUdevice_b);
  CUresult_b (*deviceGetDevResource)(CUdevice_b, void*, int);
  CUresult_b (*deviceGetNvSciSyncAttributes)(void*, CUdevice_b, int);

  CUresult_b (*ctxCreate)(CUcontext_b*, unsigned int, CUdevice_b);
  CUresult_b (*ctxDestroy)(CUcontext_b);
  CUresult_b (*ctxGetApiVersion)(CUcontext_b, unsigned int*);
  CUresult_b (*ctxGetCacheConfig)(int*);
  CUresult_b (*ctxSetCacheConfig)(int);
  CUresult_b (*ctxGetCurrent)(CUcontext_b*);
  CUresult_b (*ctxSetCurrent)(CUcontext_b);
  CUresult_b (*ctxPopCurrent)(CUcontext_b*);
  CUresult_b (*ctxPushCurrent)(CUcontext_b);
  CUresult_b (*ctxEnablePeerAccess)(CUcontext_b, unsigned int);
  CUresult_b (*ctxDisablePeerAccess)(CUcontext_b);
  CUresult_b (*ctxGetDevice)(CUdevice_b*);
  CUresult_b (*ctxGetLimit)(size_t*, int);
  CUresult_b (*ctxSetLimit)(int, size_t);
  CUresult_b (*ctxSynchronize)();
  CUresult_b (*ctxGetFlags)(unsigned int*);
  CUresult_b (*ctxSetFlags)(unsigned int);
  CUresult_b (*ctxGetSharedMemConfig)(int*);
  CUresult_b (*ctxSetSharedMemConfig)(int);
  CUresult_b (*ctxGetExecAffinity)(void*, int);
  CUresult_b (*ctxGetId)(CUcontext_b, unsigned long long*);
  CUresult_b (*ctxResetPersistingL2Cache)();
  CUresult_b (*ctxRecordEvent)(CUcontext_b, CUevent_b);
  CUresult_b (*ctxWaitEvent)(CUcontext_b, CUevent_b);
  CUresult_b (*devicePrimaryCtxRetain)(CUcontext_b*, CUdevice_b);
  CUresult_b (*devicePrimaryCtxRelease)(CUdevice_b);
  CUresult_b (*devicePrimaryCtxReset)(CUdevice_b);
  CUresult_b (*devicePrimaryCtxGetState)(CUdevice_b, unsigned int*, int*);
  CUresult_b (*devicePrimaryCtxSetFlags)(CUdevice_b, unsigned int);
  CUresult_b (*ctxGetDevResource)(CUcontext_b, void*, int);
  CUresult_b (*ctxFromGreenCtx)(CUcontext_b*, void*);

  CUresult_b (*memAlloc)(CUdeviceptr_b*, size_t);
  CUresult_b (*memAllocManaged)(CUdeviceptr_b*, size_t, unsigned int);
  CUresult_b (*memAllocAsync)(CUdeviceptr_b*, size_t, CUstream_b);
  CUresult_b (*memFree)(CUdeviceptr_b);
  CUresult_b (*memFreeAsync)(CUdeviceptr_b, CUstream_b);
  CUresult_b (*memHostAlloc)(void**, size_t, unsigned int);
  CUresult_b (*memHostFree)(void*);
  CUresult_b (*memHostRegister)(void*, size_t, unsigned long long);
  CUresult_b (*memHostUnregister)(void*);
  CUresult_b (*memHostGetDevicePointer)(void**, void*, unsigned int);
  CUresult_b (*memGetInfo)(size_t*, size_t*);
  CUresult_b (*memPrefetchAsync)(const void*, size_t, int, CUstream_b);
  CUresult_b (*memGetHandleForAddressRange)(void*, CUdeviceptr_b, size_t, int,
                                            unsigned long long);
  CUresult_b (*memAddressReserve)(CUdeviceptr_b*, size_t, size_t, CUdeviceptr_b,
                                  unsigned long long);
  CUresult_b (*memAddressFree)(CUdeviceptr_b, size_t);
  CUresult_b (*memCreate)(void*, size_t, const void*, unsigned long long);
  CUresult_b (*memRelease)(void*);
  CUresult_b (*memMap)(CUdeviceptr_b, size_t, size_t, void*,
                       unsigned long long);
  CUresult_b (*memUnmap)(CUdeviceptr_b, size_t);
  CUresult_b (*memSetAccess)(CUdeviceptr_b, size_t, const void*, size_t);
  CUresult_b (*memGetAccess)(unsigned long long*, const void*, CUdeviceptr_b);
  CUresult_b (*memGetAllocationGranularity)(size_t*, const void*, int);
  CUresult_b (*memGetAllocationPropertiesFromHandle)(void*, void*);
  CUresult_b (*memRetainAllocationHandle)(void**, void*);
  CUresult_b (*memRangeGetAttribute)(void*, size_t, int, CUdeviceptr_b, size_t);
  CUresult_b (*memRangeGetAttributes)(void**, size_t*, int*, size_t,
                                      CUdeviceptr_b, size_t);
  CUresult_b (*memExportToShareableHandle)(void*, void*, int,
                                           unsigned long long);
  CUresult_b (*memImportFromShareableHandle)(void**, void*, int);

  CUresult_b (*memcpyHtoD)(CUdeviceptr_b, const void*, size_t);
  CUresult_b (*memcpyDtoH)(void*, CUdeviceptr_b, size_t);
  CUresult_b (*memcpyAsync)(CUdeviceptr_b, const void*, size_t, CUstream_b);
  CUresult_b (*memcpyHtoDAsync)(CUdeviceptr_b, const void*, size_t, CUstream_b);
  CUresult_b (*memcpyDtoHAsync)(void*, CUdeviceptr_b, size_t, CUstream_b);
  CUresult_b (*memcpy2DAsync)(void*, size_t, const void*, size_t, size_t,
                              size_t, int, CUstream_b);

  CUresult_b (*memsetD8)(CUdeviceptr_b, unsigned char, size_t);
  CUresult_b (*memsetD16)(CUdeviceptr_b, unsigned short, size_t);
  CUresult_b (*memsetD32)(CUdeviceptr_b, unsigned int, size_t);
  CUresult_b (*memsetD2D8)(CUdeviceptr_b, size_t, unsigned char, size_t,
                           size_t);
  CUresult_b (*memsetD2D16)(CUdeviceptr_b, size_t, unsigned short, size_t,
                            size_t);
  CUresult_b (*memsetD2D32)(CUdeviceptr_b, size_t, unsigned int, size_t,
                            size_t);
  CUresult_b (*memsetD8Async)(CUdeviceptr_b, unsigned char, size_t, CUstream_b);
  CUresult_b (*memsetD16Async)(CUdeviceptr_b, unsigned short, size_t,
                               CUstream_b);
  CUresult_b (*memsetD32Async)(CUdeviceptr_b, unsigned int, size_t, CUstream_b);
  CUresult_b (*memsetD2D8Async)(CUdeviceptr_b, size_t, unsigned char, size_t,
                                size_t, CUstream_b);
  CUresult_b (*memsetD2D16Async)(CUdeviceptr_b, size_t, unsigned short, size_t,
                                 size_t, CUstream_b);
  CUresult_b (*memsetD2D32Async)(CUdeviceptr_b, size_t, unsigned int, size_t,
                                 size_t, CUstream_b);

  CUresult_b (*pointerSetAttribute)(const void*, int, CUdeviceptr_b);
  CUresult_b (*pointerGetAttribute)(void*, int, CUdeviceptr_b);
  CUresult_b (*pointerGetAttributes)(unsigned int, const int*, void**,
                                     CUdeviceptr_b);

  CUresult_b (*arrayCreate)(void**, void*);
  CUresult_b (*array3DCreate)(void**, void*);
  CUresult_b (*arrayDestroy)(void*);

  CUresult_b (*streamCreate)(CUstream_b*, unsigned int);
  CUresult_b (*streamCreateWithPriority)(CUstream_b*, unsigned int, int);
  CUresult_b (*streamDestroy)(CUstream_b);
  CUresult_b (*streamSynchronize)(CUstream_b);
  CUresult_b (*streamQuery)(CUstream_b);
  CUresult_b (*streamWaitEvent)(CUstream_b, CUevent_b);
  CUresult_b (*streamGetFlags)(CUstream_b, unsigned int*);
  CUresult_b (*streamGetPriority)(CUstream_b, int*);
  CUresult_b (*streamAddCallback)(CUstream_b, CUstreamCallback_b, void*,
                                  unsigned int);
  CUresult_b (*streamLaunchHostFunc)(CUstream_b, CUhostFn_b, void*);
  CUresult_b (*streamRecordEvent)(CUstream_b, CUevent_b);
  CUresult_b (*streamWaitValue32)(CUstream_b, CUdeviceptr_b, unsigned int,
                                  unsigned int);
  CUresult_b (*streamWriteValue32)(CUstream_b, CUdeviceptr_b, unsigned int,
                                   unsigned int);
  CUresult_b (*streamWaitValue64)(CUstream_b, CUdeviceptr_b, unsigned long long,
                                  unsigned int);
  CUresult_b (*streamWriteValue64)(CUstream_b, CUdeviceptr_b,
                                   unsigned long long, unsigned int);
  CUresult_b (*streamBatchMemOp)(CUstream_b, unsigned int, void*, unsigned int);
  CUresult_b (*streamGetDevice)(CUdevice_b*, CUstream_b);
  CUresult_b (*streamGetId)(unsigned long long*, CUstream_b);
  CUresult_b (*streamGetCtx)(CUcontext_b*, CUstream_b);
  CUresult_b (*streamGetDevResource)(CUstream_b, void*, int);
  CUresult_b (*streamGetGreenCtx)(CUstream_b, void**);

  CUresult_b (*eventCreate)(CUevent_b*, unsigned int);
  CUresult_b (*eventDestroy)(CUevent_b);
  CUresult_b (*eventRecord)(CUevent_b, CUevent_b);
  CUresult_b (*eventRecordWithFlags)(CUevent_b, CUevent_b, unsigned int);
  CUresult_b (*eventSynchronize)(CUevent_b);
  CUresult_b (*eventElapsedTime)(float*, CUevent_b, CUevent_b);
  CUresult_b (*eventQuery)(CUevent_b);

  CUresult_b (*moduleLoad)(CUmodule_b*, const char*);
  CUresult_b (*moduleLoadData)(CUmodule_b*, const void*);
  CUresult_b (*moduleLoadDataEx)(CUmodule_b*, const void*, unsigned int, int*,
                                 void**);
  CUresult_b (*moduleUnload)(CUmodule_b);
  CUresult_b (*moduleGetFunction)(CUfunction_b*, CUmodule_b, const char*);
  CUresult_b (*moduleGetGlobal)(CUdeviceptr_b*, size_t*, CUmodule_b,
                                const char*);

  CUresult_b (*funcGetAttribute)(int*, int, CUfunction_b);
  CUresult_b (*funcSetAttribute)(const void*, int, int);
  CUresult_b (*funcSetCacheConfig)(const void*, int);
  CUresult_b (*funcSetSharedMemConfig)(const void*, int);
  CUresult_b (*occupancyMaxActiveBlocksPerMultiprocessor)(int*, CUfunction_b,
                                                          int, size_t);
  CUresult_b (*occupancyMaxActiveBlocksPerMultiprocessorWithFlags)(
      int*, CUfunction_b, int, size_t, unsigned int);
  CUresult_b (*occupancyAvailableDynamicSMemPerBlock)(size_t*, CUfunction_b,
                                                      int, int);

  CUresult_b (*graphCreate)(CUgraph_b*, unsigned int);
  CUresult_b (*graphDestroy)(CUgraph_b);
  CUresult_b (*graphInstantiate)(CUgraphExec_b*, CUgraph_b, unsigned int);
  CUresult_b (*graphLaunch)(CUgraphExec_b, CUstream_b);
  CUresult_b (*graphDestroyExec)(CUgraphExec_b);
  CUresult_b (*graphDebugDotPrint)(CUgraph_b, const char*, unsigned int);

  CUresult_b (*graphAddKernelNode)(CUgraphNode_b*, CUgraph_b,
                                   const CUgraphNode_b*, size_t,
                                   const CUDA_KERNEL_NODE_PARAMS_b*);
  CUresult_b (*graphAddHostNode)(CUgraphNode_b*, CUgraph_b,
                                 const CUgraphNode_b*, size_t,
                                 const CUDA_HOST_NODE_PARAMS_b*);
  CUresult_b (*graphAddMemFreeNode)(CUgraphNode_b*, CUgraph_b,
                                    const CUgraphNode_b*, size_t,
                                    CUdeviceptr_b);
  CUresult_b (*graphAddMemAllocNode)(CUgraphNode_b*, CUgraph_b,
                                     const CUgraphNode_b*, size_t,
                                     CUDA_MEM_ALLOC_NODE_PARAMS_b*);
  CUresult_b (*graphAddMemcpyNode)(CUgraphNode_b*, CUgraph_b,
                                   const CUgraphNode_b*, size_t,
                                   const CUDA_MEMCPY3D_b*, CUcontext_b);

  CUresult_b (*launchKernel)(void*, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int,
                             unsigned int, CUstream_b, void**, void**);
  CUresult_b (*launchCooperativeKernel)(void*, unsigned int, unsigned int,
                                        unsigned int, unsigned int,
                                        unsigned int, unsigned int,
                                        unsigned int, CUstream_b, void**);

  CUresult_b (*getExportTable)(void*, const CUuuid_b*);

  CUresult_b (*greenCtxCreate)(void**, void*, CUdevice_b, unsigned int);
  CUresult_b (*greenCtxDestroy)(void*);
  CUresult_b (*greenCtxGetDevResource)(void*, void*, int);
  CUresult_b (*greenCtxGetId)(void*, unsigned long long*);
  CUresult_b (*greenCtxStreamCreate)(CUstream_b*, void*, unsigned int, int);
  CUresult_b (*greenCtxRecordEvent)(void*, CUevent_b);
  CUresult_b (*greenCtxWaitEvent)(void*, CUevent_b);

  CUresult_b (*devResourceGenerateDesc)(void**, void*, unsigned int);
  CUresult_b (*devSmResourceSplitByCount)(void*, unsigned int*, const void*,
                                          void*, unsigned int, unsigned int);

  CUresult_b (*streamBeginCapture)(CUstream_b, unsigned int);
  CUresult_b (*streamEndCapture)(CUstream_b, CUgraph_b*);
  CUresult_b (*streamIsCapturing)(CUstream_b, int*);
  CUresult_b (*streamBeginCaptureToGraph)(CUstream_b, CUgraph_b,
                                          const CUgraphNode_b*, const void*,
                                          size_t, unsigned int);

  CUresult_b (*occupancyMaxPotentialBlockSize)(int*, int*, void*, size_t, int,
                                               int);

  CUresult_b (*memPoolCreate)(void**, const void*);
  CUresult_b (*memPoolDestroy)(void*);
  CUresult_b (*memPoolSetAttribute)(void*, int, const void*);
  CUresult_b (*memPoolGetAttribute)(void*, int, void*);
  CUresult_b (*memAllocFromPoolAsync)(CUdeviceptr_b*, size_t, void*,
                                      CUstream_b);
  CUresult_b (*memPoolExportToShareableHandle)(void*, void*, int,
                                               unsigned long long);
  CUresult_b (*memPoolImportFromShareableHandle)(void**, void*, int,
                                                 unsigned long long);
  CUresult_b (*memPoolExportPointer)(void*, CUdeviceptr_b);
  CUresult_b (*memPoolImportPointer)(CUdeviceptr_b*, void*, void*);
  CUresult_b (*memPoolTrimTo)(void*, size_t);
  CUresult_b (*memPoolGetAccess)(int*, void*, const void*);
  CUresult_b (*memPoolSetAccess)(void*, const void*, size_t);

  CUresult_b (*streamAttachMemAsync)(CUstream_b, CUdeviceptr_b, size_t,
                                     unsigned int);
  CUresult_b (*streamUpdateCaptureDependencies)(CUstream_b, CUgraphNode_b*,
                                                size_t, unsigned int);

  CUresult_b (*memAdvise)(const void*, size_t, int, int);

  CUresult_b (*deviceGetStreamPriorityRange)(int*, int*);

  int is_cuda;
};

// --- Backend loader declarations ---
inline Backend loadCudaBackend();
inline Backend loadHipBackend();

// --- Backend management (inline, header-only) ---

inline std::vector<Backend>& getBackends() {
  static std::vector<Backend> backends;
  static bool loaded = false;
  if (!loaded) {
    loaded = true;

    Backend cuda = loadCudaBackend();
    if (cuda.lib && cuda.init) {
      backends.push_back(cuda);
    } else if (cuda.lib) {
      dlclose(cuda.lib);
    }

    Backend hip = loadHipBackend();
    if (hip.lib && hip.init) {
      backends.push_back(hip);
    } else if (hip.lib) {
      dlclose(hip.lib);
    }
  }
  return backends;
}

inline size_t getBackendCount() { return getBackends().size(); }

// Resolve a backend by flavor. API-adapter wrappers (arg-order/arity fixes)
// must dlsym against the library of their OWN flavor: the no-index "front()"
// choice is only correct in single-backend builds and silently resolves
// against the wrong library in dual-backend (CUDA;HIP) builds.
inline Backend& getFlavorBackend(bool cuda) {
  auto it =
      std::find_if(getBackends().begin(), getBackends().end(),
                   [cuda](const Backend& b) { return b.is_cuda == cuda; });
  if (it != getBackends().end()) return *it;
  static Backend empty{};
  return empty;
}

inline Backend& getBackend() {
  static Backend empty{};
  auto& backends = getBackends();
  if (!backends.empty()) {
    return backends.front();
  }
  return empty;
}

namespace cudawrappers::detail {

class CuBackendLoader {
 private:
  friend auto ::loadCudaBackend() -> Backend;
  friend auto ::loadHipBackend() -> Backend;

  template <typename Fn>
  static Fn loadSymbol(void* lib, const char* name) {
    static_assert(
        std::is_pointer_v<Fn> && std::is_function_v<std::remove_pointer_t<Fn>>,
        "loadSymbol requires a function pointer type");
    return reinterpret_cast<Fn>(dlsym(lib, name));
  }

  template <typename Fn>
  static void bindSymbol(void* lib, Fn& fn, const char* name) {
    fn = loadSymbol<Fn>(lib, name);
  }

  struct BackendSymbol {
    const char* name;
    void (*bind)(Backend&, const char*);
  };

  // Use one table entry type without losing each member's signature.
  template <auto Member>
  static constexpr BackendSymbol symbol(const char* name) {
    return {name, [](Backend& backend, const char* symbolName) {
              bindSymbol(backend.lib, backend.*Member, symbolName);
            }};
  }

  static Backend loadCuda();
  static int cudaMemcpy2DAsyncWrapper(void* dst, size_t dpitch, const void* src,
                                      size_t spitch, size_t width,
                                      size_t height, int kind, void* stream);
  static int cuEventRecordWrapper(void* stream, void* event);
  static int cuStreamWaitEventWrapper(void* stream, void* event);

  static Backend loadHip();
  static int cudaToHipDeviceAttribute(int cudaAttr);
  static int hipEventRecordWrapper(void* stream, void* event);
  static int hipStreamWaitEventWrapper(void* stream, void* event);
  static int hipLaunchCooperativeKernelWrapper(
      void* f, unsigned int gridDimX, unsigned int gridDimY,
      unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
      unsigned int blockDimZ, unsigned int sharedMemBytes, void* stream,
      void** kernelParams, void** extra);
};

// --- CUDA backend (loaded entirely via dlsym, no CUDA headers needed) ---

#if !defined(__HIP__) && __has_include(<cuda.h>)

inline int CuBackendLoader::cudaMemcpy2DAsyncWrapper(
    void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
    size_t height, int kind, void* stream) {
  Backend& b = getFlavorBackend(true);
  if (!b.lib) return 1;
  // Layout-compatible with CUDA_MEMCPY2D from cuda.h (must match exactly).
  struct CUDA_MEMCPY2D_compat {
    size_t srcXInBytes;
    size_t srcY;
    int srcMemoryType;
    const void* srcHost;
    unsigned long long srcDevice;
    void* srcArray;
    size_t srcPitch;
    size_t dstXInBytes;
    size_t dstY;
    int dstMemoryType;
    void* dstHost;
    unsigned long long dstDevice;
    void* dstArray;
    size_t dstPitch;
    size_t WidthInBytes;
    size_t Height;
  } copyParams{};
  copyParams.WidthInBytes = width;
  copyParams.Height = height;
  copyParams.srcPitch = spitch;
  copyParams.dstPitch = dpitch;
  if (kind == 1) {
    copyParams.srcMemoryType = 1;
    copyParams.srcHost = src;
    copyParams.dstMemoryType = 2;
    copyParams.dstDevice = reinterpret_cast<unsigned long long>(dst);
  } else {
    copyParams.srcMemoryType = 2;
    copyParams.srcDevice = reinterpret_cast<unsigned long long>(src);
    copyParams.dstMemoryType = 1;
    copyParams.dstHost = dst;
  }
  using Fn = CUresult_b (*)(const void*, void*);
  static Fn fn = loadSymbol<Fn>(b.lib, "cuMemcpy2DAsync_v2");
  if (!fn) return 1;
  return fn(&copyParams, stream);
}

inline int CuBackendLoader::cuEventRecordWrapper(void* stream, void* event) {
  Backend& b = getFlavorBackend(true);
  if (!b.lib) return 1;
  using Fn = CUresult_b (*)(void*, void*);
  static Fn fn = loadSymbol<Fn>(b.lib, "cuEventRecord");
  if (!fn) return 1;
  return fn(event, stream);
}

inline int CuBackendLoader::cuStreamWaitEventWrapper(void* stream,
                                                     void* event) {
  Backend& b = getFlavorBackend(true);
  if (!b.lib) return 1;
  using Fn = CUresult_b (*)(void*, void*, unsigned int);
  static Fn fn = loadSymbol<Fn>(b.lib, "cuStreamWaitEvent");
  if (!fn) return 1;
  return fn(stream, event, 0);
}

inline Backend CuBackendLoader::loadCuda() {
  Backend b{};

  b.lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
  if (!b.lib) {
    b.lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_GLOBAL);
  }
  if (!b.lib) {
    return b;
  }

  static constexpr auto symbols = std::array{
      symbol<&Backend::init>("cuInit"),
      symbol<&Backend::driverGetVersion>("cuDriverGetVersion"),
      symbol<&Backend::getErrorString>("cuGetErrorString"),
      symbol<&Backend::getErrorName>("cuGetErrorName"),
      symbol<&Backend::deviceGetCount>("cuDeviceGetCount"),
      symbol<&Backend::deviceGet>("cuDeviceGet"),
      symbol<&Backend::deviceGetAttribute>("cuDeviceGetAttribute"),
      symbol<&Backend::deviceGetName>("cuDeviceGetName"),
      symbol<&Backend::deviceGetUuid>("cuDeviceGetUuid"),
      symbol<&Backend::deviceGetPCIBusId>("cuDeviceGetPCIBusId"),
      symbol<&Backend::deviceGetByPCIBusId>("cuDeviceGetByPCIBusId"),
      symbol<&Backend::deviceTotalMem>("cuDeviceTotalMem_v2"),
      symbol<&Backend::deviceGetDefaultMemPool>("cuDeviceGetDefaultMemPool"),
      symbol<&Backend::deviceGetMemPool>("cuDeviceGetMemPool"),
      symbol<&Backend::deviceSetMemPool>("cuDeviceSetMemPool"),
      symbol<&Backend::deviceGetLuid>("cuDeviceGetLuid"),
      symbol<&Backend::deviceGetP2PAttribute>("cuDeviceGetP2PAttribute"),
      symbol<&Backend::deviceGetHostAtomicCapabilities>(
          "cuDeviceGetHostAtomicCapabilities"),
      symbol<&Backend::deviceGetP2PAtomicCapabilities>(
          "cuDeviceGetP2PAtomicCapabilities"),
      symbol<&Backend::deviceRegisterAsyncNotification>(
          "cuDeviceRegisterAsyncNotification"),
      symbol<&Backend::deviceUnregisterAsyncNotification>(
          "cuDeviceUnregisterAsyncNotification"),
      symbol<&Backend::deviceCanAccessPeer>("cuDeviceCanAccessPeer"),
      symbol<&Backend::deviceGetTexture1DLinearMaxWidth>(
          "cuDeviceGetTexture1DLinearMaxWidth"),
      symbol<&Backend::deviceGraphMemTrim>("cuDeviceGraphMemTrim"),
      symbol<&Backend::deviceGetGraphMemAttribute>(
          "cuDeviceGetGraphMemAttribute"),
      symbol<&Backend::deviceSetGraphMemAttribute>(
          "cuDeviceSetGraphMemAttribute"),
      symbol<&Backend::deviceGetExecAffinitySupport>(
          "cuDeviceGetExecAffinitySupport"),
      symbol<&Backend::deviceGetDevResource>("cuDeviceGetDevResource"),
      symbol<&Backend::deviceGetNvSciSyncAttributes>(
          "cuDeviceGetNvSciSyncAttributes"),

      symbol<&Backend::ctxCreate>("cuCtxCreate_v2"),
      symbol<&Backend::ctxDestroy>("cuCtxDestroy"),
      symbol<&Backend::ctxGetApiVersion>("cuCtxGetApiVersion"),
      symbol<&Backend::ctxGetCacheConfig>("cuCtxGetCacheConfig"),
      symbol<&Backend::ctxSetCacheConfig>("cuCtxSetCacheConfig"),
      symbol<&Backend::ctxGetCurrent>("cuCtxGetCurrent"),
      symbol<&Backend::ctxSetCurrent>("cuCtxSetCurrent"),
      symbol<&Backend::ctxPopCurrent>("cuCtxPopCurrent"),
      symbol<&Backend::ctxPushCurrent>("cuCtxPushCurrent"),
      symbol<&Backend::ctxEnablePeerAccess>("cuCtxEnablePeerAccess"),
      symbol<&Backend::ctxDisablePeerAccess>("cuCtxDisablePeerAccess"),
      symbol<&Backend::ctxGetDevice>("cuCtxGetDevice"),
      symbol<&Backend::ctxGetFlags>("cuCtxGetFlags"),
      symbol<&Backend::ctxSetFlags>("cuCtxSetFlags"),
      symbol<&Backend::ctxGetExecAffinity>("cuCtxGetExecAffinity"),
      symbol<&Backend::ctxGetId>("cuCtxGetId"),
      symbol<&Backend::ctxResetPersistingL2Cache>(
          "cuCtxResetPersistingL2Cache"),
      symbol<&Backend::ctxRecordEvent>("cuCtxRecordEvent"),
      symbol<&Backend::ctxWaitEvent>("cuCtxWaitEvent"),
      symbol<&Backend::ctxGetSharedMemConfig>("cuCtxGetSharedMemConfig"),
      symbol<&Backend::ctxSetSharedMemConfig>("cuCtxSetSharedMemConfig"),
      symbol<&Backend::devicePrimaryCtxRetain>("cuDevicePrimaryCtxRetain"),
      symbol<&Backend::devicePrimaryCtxRelease>("cuDevicePrimaryCtxRelease"),
      symbol<&Backend::devicePrimaryCtxReset>("cuDevicePrimaryCtxReset"),
      symbol<&Backend::devicePrimaryCtxGetState>("cuDevicePrimaryCtxGetState"),
      symbol<&Backend::devicePrimaryCtxSetFlags>("cuDevicePrimaryCtxSetFlags"),
      symbol<&Backend::streamAttachMemAsync>("cuStreamAttachMemAsync"),
      symbol<&Backend::streamWaitValue32>("cuStreamWaitValue32_v2"),
      symbol<&Backend::streamWriteValue32>("cuStreamWriteValue32_v2"),
      symbol<&Backend::streamWaitValue64>("cuStreamWaitValue64_v2"),
      symbol<&Backend::streamWriteValue64>("cuStreamWriteValue64_v2"),
      symbol<&Backend::streamBatchMemOp>("cuStreamBatchMemOp_v2"),
      symbol<&Backend::streamGetDevice>("cuStreamGetDevice"),
      symbol<&Backend::streamGetId>("cuStreamGetId"),
      symbol<&Backend::streamGetCtx>("cuStreamGetCtx"),
      symbol<&Backend::memPoolTrimTo>("cuMemPoolTrimTo"),
      symbol<&Backend::memPoolGetAccess>("cuMemPoolGetAccess"),
      symbol<&Backend::memPoolSetAccess>("cuMemPoolSetAccess"),
      symbol<&Backend::ctxGetLimit>("cuCtxGetLimit"),
      symbol<&Backend::ctxSetLimit>("cuCtxSetLimit"),
      symbol<&Backend::ctxSynchronize>("cuCtxSynchronize"),
      symbol<&Backend::ctxGetDevResource>("cuCtxGetDevResource"),
      symbol<&Backend::ctxFromGreenCtx>("cuCtxFromGreenCtx"),

      symbol<&Backend::memAlloc>("cuMemAlloc_v2"),
      symbol<&Backend::memAllocManaged>("cuMemAllocManaged"),
      symbol<&Backend::memAllocAsync>("cuMemAllocAsync"),
      symbol<&Backend::memFree>("cuMemFree_v2"),
      symbol<&Backend::memFreeAsync>("cuMemFreeAsync"),
      symbol<&Backend::memHostAlloc>("cuMemHostAlloc"),
      symbol<&Backend::memHostFree>("cuMemFreeHost"),
      symbol<&Backend::memHostRegister>("cuMemHostRegister_v2"),
      symbol<&Backend::memHostUnregister>("cuMemHostUnregister"),
      symbol<&Backend::memHostGetDevicePointer>("cuMemHostGetDevicePointer_v2"),
      symbol<&Backend::memGetInfo>("cuMemGetInfo_v2"),
      symbol<&Backend::memPrefetchAsync>("cuMemPrefetchAsync"),
      symbol<&Backend::memGetHandleForAddressRange>(
          "cuMemGetHandleForAddressRange"),
      symbol<&Backend::memAddressReserve>("cuMemAddressReserve"),
      symbol<&Backend::memAddressFree>("cuMemAddressFree"),
      symbol<&Backend::memCreate>("cuMemCreate"),
      symbol<&Backend::memRelease>("cuMemRelease"),
      symbol<&Backend::memMap>("cuMemMap"),
      symbol<&Backend::memUnmap>("cuMemUnmap"),
      symbol<&Backend::memSetAccess>("cuMemSetAccess"),
      symbol<&Backend::memGetAccess>("cuMemGetAccess"),
      symbol<&Backend::memGetAllocationGranularity>(
          "cuMemGetAllocationGranularity"),
      symbol<&Backend::memGetAllocationPropertiesFromHandle>(
          "cuMemGetAllocationPropertiesFromHandle"),
      symbol<&Backend::memRetainAllocationHandle>(
          "cuMemRetainAllocationHandle"),
      symbol<&Backend::memRangeGetAttribute>("cuMemRangeGetAttribute"),
      symbol<&Backend::memRangeGetAttributes>("cuMemRangeGetAttributes"),
      symbol<&Backend::memExportToShareableHandle>(
          "cuMemExportToShareableHandle"),
      symbol<&Backend::memImportFromShareableHandle>(
          "cuMemImportFromShareableHandle"),

      symbol<&Backend::memcpyHtoD>("cuMemcpyHtoD_v2"),
      symbol<&Backend::memcpyDtoH>("cuMemcpyDtoH_v2"),
      symbol<&Backend::memcpyAsync>("cuMemcpyAsync"),
      symbol<&Backend::memcpyHtoDAsync>("cuMemcpyHtoDAsync_v2"),
      symbol<&Backend::memcpyDtoHAsync>("cuMemcpyDtoHAsync_v2"),

      symbol<&Backend::memsetD8>("cuMemsetD8_v2"),
      symbol<&Backend::memsetD16>("cuMemsetD16_v2"),
      symbol<&Backend::memsetD32>("cuMemsetD32_v2"),
      symbol<&Backend::memsetD2D8>("cuMemsetD2D8_v2"),
      symbol<&Backend::memsetD2D16>("cuMemsetD2D16_v2"),
      symbol<&Backend::memsetD2D32>("cuMemsetD2D32_v2"),
      symbol<&Backend::memsetD8Async>("cuMemsetD8Async"),
      symbol<&Backend::memsetD16Async>("cuMemsetD16Async"),
      symbol<&Backend::memsetD32Async>("cuMemsetD32Async"),
      symbol<&Backend::memsetD2D8Async>("cuMemsetD2D8Async"),
      symbol<&Backend::memsetD2D16Async>("cuMemsetD2D16Async"),
      symbol<&Backend::memsetD2D32Async>("cuMemsetD2D32Async"),

      symbol<&Backend::pointerSetAttribute>("cuPointerSetAttribute"),
      symbol<&Backend::pointerGetAttribute>("cuPointerGetAttribute"),
      symbol<&Backend::pointerGetAttributes>("cuPointerGetAttributes"),

      symbol<&Backend::arrayCreate>("cuArrayCreate_v2"),
      symbol<&Backend::array3DCreate>("cuArray3DCreate_v2"),
      symbol<&Backend::arrayDestroy>("cuArrayDestroy"),

      symbol<&Backend::streamCreate>("cuStreamCreate"),
      symbol<&Backend::streamCreateWithPriority>("cuStreamCreateWithPriority"),
      symbol<&Backend::streamDestroy>("cuStreamDestroy"),
      symbol<&Backend::streamSynchronize>("cuStreamSynchronize"),
      symbol<&Backend::streamQuery>("cuStreamQuery"),
      symbol<&Backend::streamGetFlags>("cuStreamGetFlags"),
      symbol<&Backend::streamGetPriority>("cuStreamGetPriority"),
      symbol<&Backend::streamGetDevResource>("cuStreamGetDevResource"),
      symbol<&Backend::streamGetGreenCtx>("cuStreamGetGreenCtx"),

      symbol<&Backend::eventCreate>("cuEventCreate"),
      symbol<&Backend::eventDestroy>("cuEventDestroy"),
      symbol<&Backend::eventRecord>("cuEventRecord"),
      symbol<&Backend::eventRecordWithFlags>("cuEventRecordWithFlags"),
      symbol<&Backend::eventSynchronize>("cuEventSynchronize"),
      symbol<&Backend::eventElapsedTime>("cuEventElapsedTime"),
      symbol<&Backend::eventQuery>("cuEventQuery"),
      symbol<&Backend::streamAddCallback>("cuStreamAddCallback"),
      symbol<&Backend::streamLaunchHostFunc>("cuLaunchHostFunc"),

      symbol<&Backend::moduleLoad>("cuModuleLoad"),
      symbol<&Backend::moduleLoadData>("cuModuleLoadData"),
      symbol<&Backend::moduleLoadDataEx>("cuModuleLoadDataEx"),
      symbol<&Backend::moduleUnload>("cuModuleUnload"),
      symbol<&Backend::moduleGetFunction>("cuModuleGetFunction"),
      symbol<&Backend::moduleGetGlobal>("cuModuleGetGlobal_v2"),

      symbol<&Backend::funcGetAttribute>("cuFuncGetAttribute"),
      symbol<&Backend::funcSetAttribute>("cuFuncSetAttribute"),
      symbol<&Backend::funcSetCacheConfig>("cuFuncSetCacheConfig"),
      symbol<&Backend::funcSetSharedMemConfig>("cuFuncSetSharedMemConfig"),
      symbol<&Backend::occupancyMaxActiveBlocksPerMultiprocessor>(
          "cuOccupancyMaxActiveBlocksPerMultiprocessor"),
      symbol<&Backend::occupancyMaxActiveBlocksPerMultiprocessorWithFlags>(
          "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags"),
      symbol<&Backend::occupancyAvailableDynamicSMemPerBlock>(
          "cuOccupancyAvailableDynamicSMemPerBlock"),

      symbol<&Backend::graphCreate>("cuGraphCreate"),
      symbol<&Backend::graphDestroy>("cuGraphDestroy"),
      symbol<&Backend::graphInstantiate>("cuGraphInstantiateWithFlags"),
      symbol<&Backend::graphLaunch>("cuGraphLaunch"),
      symbol<&Backend::graphDestroyExec>("cuGraphExecDestroy"),
      symbol<&Backend::graphDebugDotPrint>("cuGraphDebugDotPrint"),
      symbol<&Backend::graphAddKernelNode>("cuGraphAddKernelNode"),
      symbol<&Backend::graphAddHostNode>("cuGraphAddHostNode"),
      symbol<&Backend::graphAddMemFreeNode>("cuGraphAddMemFreeNode"),
      symbol<&Backend::graphAddMemAllocNode>("cuGraphAddMemAllocNode"),
      symbol<&Backend::graphAddMemcpyNode>("cuGraphAddMemcpyNode"),

      symbol<&Backend::launchKernel>("cuLaunchKernel"),
      symbol<&Backend::launchCooperativeKernel>("cuLaunchCooperativeKernel"),

      symbol<&Backend::getExportTable>("cuGetExportTable"),

      symbol<&Backend::greenCtxCreate>("cuGreenCtxCreate"),
      symbol<&Backend::greenCtxDestroy>("cuGreenCtxDestroy"),
      symbol<&Backend::greenCtxGetDevResource>("cuGreenCtxGetDevResource"),
      symbol<&Backend::greenCtxGetId>("cuGreenCtxGetId"),
      symbol<&Backend::greenCtxStreamCreate>("cuGreenCtxStreamCreate"),
      symbol<&Backend::greenCtxRecordEvent>("cuGreenCtxRecordEvent"),
      symbol<&Backend::greenCtxWaitEvent>("cuGreenCtxWaitEvent"),

      symbol<&Backend::devResourceGenerateDesc>("cuDevResourceGenerateDesc"),
      symbol<&Backend::devSmResourceSplitByCount>(
          "cuDevSmResourceSplitByCount"),

      symbol<&Backend::streamBeginCapture>("cuStreamBeginCapture"),
      symbol<&Backend::streamEndCapture>("cuStreamEndCapture"),
      symbol<&Backend::streamIsCapturing>("cuStreamIsCapturing"),
      symbol<&Backend::streamBeginCaptureToGraph>(
          "cuStreamBeginCaptureToGraph"),
      symbol<&Backend::streamUpdateCaptureDependencies>(
          "cuStreamUpdateCaptureDependencies"),

      symbol<&Backend::occupancyMaxPotentialBlockSize>(
          "cuOccupancyMaxPotentialBlockSize"),

      symbol<&Backend::memPoolCreate>("cuMemPoolCreate"),
      symbol<&Backend::memPoolDestroy>("cuMemPoolDestroy"),
      symbol<&Backend::memPoolSetAttribute>("cuMemPoolSetAttribute"),
      symbol<&Backend::memPoolGetAttribute>("cuMemPoolGetAttribute"),
      symbol<&Backend::memAllocFromPoolAsync>("cuMemAllocFromPoolAsync"),
      symbol<&Backend::memPoolExportToShareableHandle>(
          "cuMemPoolExportToShareableHandle"),
      symbol<&Backend::memPoolImportFromShareableHandle>(
          "cuMemPoolImportFromShareableHandle"),
      symbol<&Backend::memPoolExportPointer>("cuMemPoolExportPointer"),
      symbol<&Backend::memPoolImportPointer>("cuMemPoolImportPointer"),

      symbol<&Backend::memAdvise>("cuMemAdvise"),
      symbol<&Backend::deviceGetStreamPriorityRange>(
          "cuCtxGetStreamPriorityRange"),
  };
  for (const auto& entry : symbols) {
    entry.bind(b, entry.name);
  }

  if (!b.ctxCreate) {
    bindSymbol(b.lib, b.ctxCreate, "cuCtxCreate");
  }
  b.memcpy2DAsync = reinterpret_cast<decltype(Backend::memcpy2DAsync)>(
      cudaMemcpy2DAsyncWrapper);
  b.streamWaitEvent = cuStreamWaitEventWrapper;
  b.streamRecordEvent = cuEventRecordWrapper;

  {
    struct ArchNameHelper {
      static CUresult_b getArchName(char* name, int maxLen, CUdevice_b device) {
        Backend& bb = getFlavorBackend(true);
        auto getAttr = loadSymbol<decltype(Backend::deviceGetAttribute)>(
            bb.lib, "cuDeviceGetAttribute");
        if (!getAttr) return 500;
        int major = 0, minor = 0;
        CUresult_b r1 = getAttr(&major, 75, device);
        CUresult_b r2 = getAttr(&minor, 76, device);
        if (r1 != 0 || r2 != 0) return r1 ? r1 : r2;
        int written = snprintf(name, maxLen, "sm_%d", 10 * major + minor);
        if (written < 0 || written >= maxLen) return 500;
        return 0;
      }
    };
    b.deviceGetArchName = ArchNameHelper::getArchName;
  }

  b.is_cuda = 1;
  return b;
}

#else  // CUDA not available or HIP

inline Backend CuBackendLoader::loadCuda() { return {}; }

#endif  // __has_include(<cuda.h>) && !defined(__HIP__)

// --- CUDA-to-HIP attribute mapping ---

inline int CuBackendLoader::cudaToHipDeviceAttribute(int cudaAttr) {
  // Correct mapping from CUdevice_attribute (cuda.h) to hipDeviceAttribute_t
  // CUDA enum values (cuda.h) vs HIP enum values (hip_runtime_api.h) differ
  switch (cudaAttr) {
    case 1:
      return 56;  // MAX_THREADS_PER_BLOCK →
                  // hipDeviceAttributeMaxThreadsPerBlock
    case 2:
      return 26;  // MAX_BLOCK_DIM_X → hipDeviceAttributeMaxBlockDimX
    case 3:
      return 27;  // MAX_BLOCK_DIM_Y → hipDeviceAttributeMaxBlockDimY
    case 4:
      return 28;  // MAX_BLOCK_DIM_Z → hipDeviceAttributeMaxBlockDimZ
    case 5:
      return 29;  // MAX_GRID_DIM_X → hipDeviceAttributeMaxGridDimX
    case 6:
      return 30;  // MAX_GRID_DIM_Y → hipDeviceAttributeMaxGridDimY
    case 7:
      return 31;  // MAX_GRID_DIM_Z → hipDeviceAttributeMaxGridDimZ
    case 8:
      return 74;  // MAX_SHARED_MEMORY_PER_BLOCK →
                  // hipDeviceAttributeMaxSharedMemoryPerBlock
    case 9:
      return 83;  // TOTAL_CONSTANT_MEMORY →
                  // hipDeviceAttributeTotalConstantMemory
    case 10:
      return 87;  // WARP_SIZE → hipDeviceAttributeWarpSize
    case 11:
      return 58;  // MAX_PITCH → hipDeviceAttributeMaxPitch
    case 12:
      return 71;  // MAX_REGISTERS_PER_BLOCK →
                  // hipDeviceAttributeMaxRegistersPerBlock
    case 13:
      return 5;  // CLOCK_RATE → hipDeviceAttributeClockRate
    case 14:
      return 81;  // TEXTURE_ALIGNMENT → hipDeviceAttributeTextureAlignment
    case 15:
      return 12;  // GPU_OVERLAP (deprecated) → hipDeviceAttributeDeviceOverlap
    case 16:
      return 63;  // MULTIPROCESSOR_COUNT →
                  // hipDeviceAttributeMultiprocessorCount
    case 17:
      return 18;  // KERNEL_EXEC_TIMEOUT → hipDeviceAttributeKernelExecTimeout
    case 18:
      return 16;  // INTEGRATED → hipDeviceAttributeIntegrated
    case 19:
      return 3;  // CAN_MAP_HOST_MEMORY → hipDeviceAttributeCanMapHostMemory
    case 20:
      return 6;  // COMPUTE_MODE → hipDeviceAttributeComputeMode
    case 30:
      return 79;  // SURFACE_ALIGNMENT → hipDeviceAttributeSurfaceAlignment
    case 31:
      return 8;  // CONCURRENT_KERNELS → hipDeviceAttributeConcurrentKernels
    case 32:
      return 0;  // ECC_ENABLED → hipDeviceAttributeEccEnabled
    case 33:
      return 67;  // PCI_BUS_ID → hipDeviceAttributePciBusId
    case 34:
      return 68;  // PCI_DEVICE_ID → hipDeviceAttributePciDeviceId
    case 35:
      return 80;  // TCC_DRIVER → hipDeviceAttributeTccDriver
    case 36:
      return 60;  // MEMORY_CLOCK_RATE → hipDeviceAttributeMemoryClockRate
    case 37:
      return 59;  // GLOBAL_MEMORY_BUS_WIDTH → hipDeviceAttributeMemoryBusWidth
    case 38:
      return 19;  // L2_CACHE_SIZE → hipDeviceAttributeL2CacheSize
    case 39:
      return 57;  // MAX_THREADS_PER_MULTIPROCESSOR →
                  // hipDeviceAttributeMaxThreadsPerMultiProcessor
    case 40:
      return 2;  // ASYNC_ENGINE_COUNT → hipDeviceAttributeAsyncEngineCount
    case 41:
      return 85;  // UNIFIED_ADDRESSING → hipDeviceAttributeUnifiedAddressing
    case 44:
      return 45;  // CAN_TEX2D_GATHER → hipDeviceAttributeMaxTexture2DGather
                  // (deprecated)
    case 50:
      return 69;  // PCI_DOMAIN_ID → hipDeviceAttributePciDomainId
    case 51:
      return 82;  // TEXTURE_PITCH_ALIGNMENT →
                  // hipDeviceAttributeTexturePitchAlignment
    case 68:
      return 7;  // COMPUTE_PREEMPTION_SUPPORTED →
                 // hipDeviceAttributeComputePreemptionSupported
    case 75:
      return 23;  // COMPUTE_CAPABILITY_MAJOR →
                  // hipDeviceAttributeComputeCapabilityMajor
    case 76:
      return 61;  // COMPUTE_CAPABILITY_MINOR →
                  // hipDeviceAttributeComputeCapabilityMinor
    case 78:
      return 78;  // STREAM_PRIORITIES_SUPPORTED →
                  // hipDeviceAttributeStreamPrioritiesSupported
    case 81:
      return 76;  // MAX_SHARED_MEMORY_PER_MULTIPROCESSOR →
                  // hipDeviceAttributeSharedMemPerMultiprocessor
    case 82:
      return 72;  // MAX_REGISTERS_PER_MULTIPROCESSOR →
                  // hipDeviceAttributeMaxRegistersPerMultiprocessor
    case 83:
      return 24;  // MANAGED_MEMORY → hipDeviceAttributeManagedMemory
    case 84:
      return 17;  // MULTI_GPU_BOARD → hipDeviceAttributeIsMultiGpuBoard
    case 85:
      return 62;  // MULTI_GPU_BOARD_GROUP_ID →
                  // hipDeviceAttributeMultiGpuBoardGroupID
    case 86:
      return 15;  // HOST_NATIVE_ATOMIC_SUPPORTED →
                  // hipDeviceAttributeHostNativeAtomicSupported
    case 87:
      return 77;  // SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO →
                  // hipDeviceAttributeSingleToDoublePrecisionPerfRatio
    case 88:
      return 65;  // PAGEABLE_MEMORY_ACCESS →
                  // hipDeviceAttributePageableMemoryAccess
    case 89:
      return 9;  // CONCURRENT_MANAGED_ACCESS →
                 // hipDeviceAttributeConcurrentManagedAccess
    case 90:
      return 7;  // COMPUTE_PREEMPTION_SUPPORTED →
                 // hipDeviceAttributeComputePreemptionSupported
    case 91:
      return 4;  // CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM →
                 // hipDeviceAttributeCanUseHostPointerForRegisteredMem
    case 95:
      return 10;  // COOPERATIVE_LAUNCH → hipDeviceAttributeCooperativeLaunch
    case 96:
      return 11;  // COOPERATIVE_MULTI_DEVICE_LAUNCH →
                  // hipDeviceAttributeCooperativeMultiDeviceLaunch
    case 97:
      return 75;  // MAX_SHARED_MEMORY_PER_BLOCK_OPTIN →
                  // hipDeviceAttributeSharedMemPerBlockOptin
    case 99:
      return 90;  // HOST_REGISTER_SUPPORTED →
                  // hipDeviceAttributeHostRegisterSupported
    case 100:
      return 66;  // PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES →
                  // hipDeviceAttributePageableMemoryAccessUsesHostPageTables
    case 101:
      return 13;  // DIRECT_MANAGED_MEM_ACCESS_FROM_HOST →
                  // hipDeviceAttributeDirectManagedMemAccessFromHost
    case 103:
      return 91;  // HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED →
                  // hipDeviceAttributeMemoryPoolSupportedHandleTypes
    case 106:
      return 25;  // MAX_BLOCKS_PER_MULTIPROCESSOR →
                  // hipDeviceAttributeMaxBlocksPerMultiProcessor
    case 111:
      return 73;  // RESERVED_SHARED_MEMORY_PER_BLOCK →
                  // hipDeviceAttributeReservedSharedMemPerBlock
    case 115:
      return 88;  // MEMORY_POOLS_SUPPORTED →
                  // hipDeviceAttributeMemoryPoolsSupported
    default:
      return cudaAttr;  // pass through as-is for unknown attributes
  }
}

// --- HIP dlsym-based wrappers (header-free) ---
inline int CuBackendLoader::hipEventRecordWrapper(void* stream, void* event) {
  const Backend& b = getFlavorBackend(false);
  if (!b.lib) return 1;
  using Fn = int (*)(void*, void*);
  static Fn fn = loadSymbol<Fn>(b.lib, "hipEventRecord");
  if (!fn) return 1;
  return fn(event, stream);
}

// hipStreamWaitEvent takes a trailing flags argument that has no CUDA
// counterpart; bind it through a wrapper so that the argument is always zero.
// Passing an uninitialized value here crashes the ROCm runtime (it enables a
// graph-capture code path in hipStreamWaitEvent).
inline int CuBackendLoader::hipStreamWaitEventWrapper(void* stream,
                                                      void* event) {
  const Backend& b = getFlavorBackend(false);
  if (!b.lib) return 1;
  using Fn = int (*)(void*, void*, unsigned int);
  static Fn fn = loadSymbol<Fn>(b.lib, "hipStreamWaitEvent");
  if (!fn) return 1;
  return fn(stream, event, 0);
}

// hipModuleLaunchCooperativeKernel lacks the trailing extra argument of its
// CUDA counterpart; bind it through a wrapper to prevent the remaining
// arguments from shifting.
inline int CuBackendLoader::hipLaunchCooperativeKernelWrapper(
    void* f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, void* stream,
    void** kernelParams, void** /* extra */) {
  const Backend& b = getFlavorBackend(false);
  if (!b.lib) return 1;
  using Fn =
      int (*)(void*, unsigned int, unsigned int, unsigned int, unsigned int,
              unsigned int, unsigned int, unsigned int, void*, void**);
  static Fn fn = loadSymbol<Fn>(b.lib, "hipModuleLaunchCooperativeKernel");
  if (!fn) return 1;
  return fn(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
            sharedMemBytes, stream, kernelParams);
}

// --- HIP backend loader (uses dlsym, works without HIP headers) ---

inline Backend CuBackendLoader::loadHip() {
  Backend b{};

  b.lib = dlopen("libamdhip64.so", RTLD_LAZY | RTLD_GLOBAL);
  if (!b.lib) {
    b.lib = dlopen("libamdhip64.so.5", RTLD_LAZY | RTLD_GLOBAL);
  }
  if (!b.lib) {
    return b;
  }

  static constexpr auto symbols = std::array{
      symbol<&Backend::init>("hipInit"),
      symbol<&Backend::driverGetVersion>("hipDriverGetVersion"),
      symbol<&Backend::getErrorString>("hipDrvGetErrorString"),
      symbol<&Backend::getErrorName>("hipDrvGetErrorName"),
      symbol<&Backend::deviceGetCount>("hipGetDeviceCount"),
      symbol<&Backend::deviceGet>("hipDeviceGet"),
      symbol<&Backend::deviceGetName>("hipDeviceGetName"),
      symbol<&Backend::deviceGetUuid>("hipDeviceGetUuid"),
      symbol<&Backend::deviceGetPCIBusId>("hipDeviceGetPCIBusId"),
      symbol<&Backend::deviceGetByPCIBusId>("hipDeviceGetByPCIBusId"),
      symbol<&Backend::deviceTotalMem>("hipDeviceTotalMem"),
      symbol<&Backend::deviceGetDefaultMemPool>("hipDeviceGetDefaultMemPool"),
      symbol<&Backend::deviceGetMemPool>("hipDeviceGetMemPool"),
      symbol<&Backend::deviceSetMemPool>("hipDeviceSetMemPool"),
      symbol<&Backend::deviceGetLuid>("hipDeviceGetLuid"),
      symbol<&Backend::deviceGetP2PAttribute>("hipDeviceGetP2PAttribute"),
      symbol<&Backend::deviceCanAccessPeer>("hipDeviceCanAccessPeer"),
      symbol<&Backend::deviceGetTexture1DLinearMaxWidth>(
          "hipDeviceGetTexture1DLinearMaxWidth"),
      symbol<&Backend::deviceGraphMemTrim>("hipDeviceGraphMemTrim"),
      symbol<&Backend::deviceGetGraphMemAttribute>(
          "hipDeviceGetGraphMemAttribute"),
      symbol<&Backend::deviceSetGraphMemAttribute>(
          "hipDeviceSetGraphMemAttribute"),
      symbol<&Backend::deviceGetExecAffinitySupport>(
          "hipDeviceGetExecAffinitySupport"),

      symbol<&Backend::ctxGetCurrent>("hipCtxGetCurrent"),
      symbol<&Backend::ctxPopCurrent>("hipCtxPopCurrent"),
      symbol<&Backend::ctxPushCurrent>("hipCtxPushCurrent"),
      symbol<&Backend::ctxEnablePeerAccess>("hipCtxEnablePeerAccess"),
      symbol<&Backend::ctxDisablePeerAccess>("hipCtxDisablePeerAccess"),
      symbol<&Backend::ctxGetDevice>("hipCtxGetDevice"),
      symbol<&Backend::ctxGetFlags>("hipCtxGetFlags"),
      symbol<&Backend::ctxGetSharedMemConfig>("hipCtxGetSharedMemConfig"),
      symbol<&Backend::ctxSetSharedMemConfig>("hipCtxSetSharedMemConfig"),
      symbol<&Backend::devicePrimaryCtxRetain>("hipDevicePrimaryCtxRetain"),
      symbol<&Backend::devicePrimaryCtxRelease>("hipDevicePrimaryCtxRelease"),
      symbol<&Backend::devicePrimaryCtxReset>("hipDevicePrimaryCtxReset"),
      symbol<&Backend::devicePrimaryCtxGetState>("hipDevicePrimaryCtxGetState"),
      symbol<&Backend::devicePrimaryCtxSetFlags>("hipDevicePrimaryCtxSetFlags"),
      symbol<&Backend::streamAttachMemAsync>("hipStreamAttachMemAsync"),
      symbol<&Backend::streamWaitValue32>("hipStreamWaitValue32"),
      symbol<&Backend::streamWriteValue32>("hipStreamWriteValue32"),
      symbol<&Backend::streamWaitValue64>("hipStreamWaitValue64"),
      symbol<&Backend::streamWriteValue64>("hipStreamWriteValue64"),
      symbol<&Backend::streamBatchMemOp>("hipStreamBatchMemOp"),
      symbol<&Backend::streamGetDevice>("hipStreamGetDevice"),
      symbol<&Backend::streamGetId>("hipStreamGetId"),
      symbol<&Backend::memPoolTrimTo>("hipMemPoolTrimTo"),
      symbol<&Backend::memPoolGetAccess>("hipMemPoolGetAccess"),
      symbol<&Backend::memPoolSetAccess>("hipMemPoolSetAccess"),
      symbol<&Backend::memAddressReserve>("hipMemAddressReserve"),
      symbol<&Backend::memAddressFree>("hipMemAddressFree"),
      symbol<&Backend::memCreate>("hipMemCreate"),
      symbol<&Backend::memRelease>("hipMemRelease"),
      symbol<&Backend::memMap>("hipMemMap"),
      symbol<&Backend::memUnmap>("hipMemUnmap"),
      symbol<&Backend::memSetAccess>("hipMemSetAccess"),
      symbol<&Backend::memGetAccess>("hipMemGetAccess"),
      symbol<&Backend::memGetAllocationGranularity>(
          "hipMemGetAllocationGranularity"),
      symbol<&Backend::memGetAllocationPropertiesFromHandle>(
          "hipMemGetAllocationPropertiesFromHandle"),
      symbol<&Backend::memRetainAllocationHandle>(
          "hipMemRetainAllocationHandle"),
      symbol<&Backend::memRangeGetAttribute>("hipMemRangeGetAttribute"),
      symbol<&Backend::memRangeGetAttributes>("hipMemRangeGetAttributes"),
      symbol<&Backend::memExportToShareableHandle>(
          "hipMemExportToShareableHandle"),
      symbol<&Backend::memImportFromShareableHandle>(
          "hipMemImportFromShareableHandle"),
      symbol<&Backend::ctxGetApiVersion>("hipCtxGetApiVersion"),
      symbol<&Backend::ctxGetLimit>("hipDeviceGetLimit"),
      symbol<&Backend::ctxSetLimit>("hipDeviceSetLimit"),

      symbol<&Backend::memAlloc>("hipMalloc"),
      symbol<&Backend::memAllocManaged>("hipMallocManaged"),
      symbol<&Backend::memAllocAsync>("hipMallocAsync"),
      symbol<&Backend::memFree>("hipFree"),
      symbol<&Backend::memFreeAsync>("hipFreeAsync"),
      symbol<&Backend::memHostAlloc>("hipHostMalloc"),
      symbol<&Backend::memHostFree>("hipHostFree"),
      symbol<&Backend::memHostRegister>("hipHostRegister"),
      symbol<&Backend::memHostUnregister>("hipHostUnregister"),
      symbol<&Backend::memHostGetDevicePointer>("hipHostGetDevicePointer"),
      symbol<&Backend::memGetInfo>("hipMemGetInfo"),
      symbol<&Backend::memPrefetchAsync>("hipMemPrefetchAsync"),
      symbol<&Backend::memGetHandleForAddressRange>(
          "hipMemGetHandleForAddressRange"),

      symbol<&Backend::memcpyHtoD>("hipMemcpyHtoD"),
      symbol<&Backend::memcpyDtoH>("hipMemcpyDtoH"),
      symbol<&Backend::memcpyAsync>("hipMemcpyDtoDAsync"),
      symbol<&Backend::memcpyHtoDAsync>("hipMemcpyHtoDAsync"),
      symbol<&Backend::memcpyDtoHAsync>("hipMemcpyDtoHAsync"),
      symbol<&Backend::memcpy2DAsync>("hipMemcpy2DAsync"),

      symbol<&Backend::memsetD8>("hipMemsetD8"),
      symbol<&Backend::memsetD16>("hipMemsetD16"),
      symbol<&Backend::memsetD32>("hipMemsetD32"),
      symbol<&Backend::memsetD8Async>("hipMemsetD8Async"),
      symbol<&Backend::memsetD16Async>("hipMemsetD16Async"),
      symbol<&Backend::memsetD32Async>("hipMemsetD32Async"),

      symbol<&Backend::pointerSetAttribute>("hipPointerSetAttribute"),
      symbol<&Backend::pointerGetAttribute>("hipPointerGetAttribute"),
      // hipPointerGetAttributes has a different signature (struct output).

      symbol<&Backend::arrayCreate>("hipArrayCreate"),
      symbol<&Backend::array3DCreate>("hipArray3DCreate"),
      symbol<&Backend::arrayDestroy>("hipArrayDestroy"),

      symbol<&Backend::streamCreate>("hipStreamCreateWithFlags"),
      symbol<&Backend::streamCreateWithPriority>("hipStreamCreateWithPriority"),
      symbol<&Backend::streamDestroy>("hipStreamDestroy"),
      symbol<&Backend::streamSynchronize>("hipStreamSynchronize"),
      symbol<&Backend::streamQuery>("hipStreamQuery"),
      symbol<&Backend::streamGetFlags>("hipStreamGetFlags"),
      symbol<&Backend::streamGetPriority>("hipStreamGetPriority"),
      symbol<&Backend::streamAddCallback>("hipStreamAddCallback"),
      symbol<&Backend::streamLaunchHostFunc>("hipLaunchHostFunc"),

      symbol<&Backend::eventCreate>("hipEventCreateWithFlags"),
      symbol<&Backend::eventDestroy>("hipEventDestroy"),
      symbol<&Backend::eventRecord>("hipEventRecord"),
      symbol<&Backend::eventRecordWithFlags>("hipEventRecordWithFlags"),
      symbol<&Backend::eventSynchronize>("hipEventSynchronize"),
      symbol<&Backend::eventElapsedTime>("hipEventElapsedTime"),
      symbol<&Backend::eventQuery>("hipEventQuery"),

      symbol<&Backend::moduleLoad>("hipModuleLoad"),
      symbol<&Backend::moduleLoadData>("hipModuleLoadData"),
      symbol<&Backend::moduleUnload>("hipModuleUnload"),
      symbol<&Backend::moduleGetFunction>("hipModuleGetFunction"),
      symbol<&Backend::moduleGetGlobal>("hipModuleGetGlobal"),

      symbol<&Backend::funcGetAttribute>("hipFuncGetAttribute"),
      symbol<&Backend::funcSetAttribute>("hipFuncSetAttribute"),
      symbol<&Backend::funcSetCacheConfig>("hipFuncSetCacheConfig"),
      symbol<&Backend::funcSetSharedMemConfig>("hipFuncSetSharedMemConfig"),
      symbol<&Backend::occupancyMaxActiveBlocksPerMultiprocessor>(
          "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor"),
      symbol<&Backend::occupancyMaxActiveBlocksPerMultiprocessorWithFlags>(
          "hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags"),
      symbol<&Backend::occupancyAvailableDynamicSMemPerBlock>(
          "hipOccupancyAvailableDynamicSMemPerBlock"),

      symbol<&Backend::graphCreate>("hipGraphCreate"),
      symbol<&Backend::graphDestroy>("hipGraphDestroy"),
      symbol<&Backend::graphInstantiate>("hipGraphInstantiateWithFlags"),
      symbol<&Backend::graphLaunch>("hipGraphLaunch"),
      symbol<&Backend::graphDestroyExec>("hipGraphExecDestroy"),
      symbol<&Backend::graphDebugDotPrint>("hipGraphDebugDotPrint"),
      symbol<&Backend::graphAddKernelNode>("hipGraphAddKernelNode"),
      symbol<&Backend::graphAddHostNode>("hipGraphAddHostNode"),
      symbol<&Backend::graphAddMemFreeNode>("hipGraphAddMemFreeNode"),
      symbol<&Backend::graphAddMemAllocNode>("hipGraphAddMemAllocNode"),

      symbol<&Backend::launchKernel>("hipModuleLaunchKernel"),
      symbol<&Backend::getExportTable>("hipGetExportTable"),

      symbol<&Backend::streamBeginCapture>("hipStreamBeginCapture"),
      symbol<&Backend::streamEndCapture>("hipStreamEndCapture"),
      symbol<&Backend::streamIsCapturing>("hipStreamIsCapturing"),
      symbol<&Backend::streamBeginCaptureToGraph>(
          "hipStreamBeginCaptureToGraph"),
      symbol<&Backend::streamUpdateCaptureDependencies>(
          "hipStreamUpdateCaptureDependencies"),

      symbol<&Backend::occupancyMaxPotentialBlockSize>(
          "hipModuleOccupancyMaxPotentialBlockSize"),

      symbol<&Backend::memPoolCreate>("hipMemPoolCreate"),
      symbol<&Backend::memPoolDestroy>("hipMemPoolDestroy"),
      symbol<&Backend::memPoolSetAttribute>("hipMemPoolSetAttribute"),
      symbol<&Backend::memPoolGetAttribute>("hipMemPoolGetAttribute"),
      symbol<&Backend::memAllocFromPoolAsync>("hipMallocFromPoolAsync"),
      symbol<&Backend::memPoolExportToShareableHandle>(
          "hipMemPoolExportToShareableHandle"),
      symbol<&Backend::memPoolImportFromShareableHandle>(
          "hipMemPoolImportFromShareableHandle"),
      symbol<&Backend::memPoolExportPointer>("hipMemPoolExportPointer"),
      symbol<&Backend::memPoolImportPointer>("hipMemPoolImportPointer"),

      symbol<&Backend::memAdvise>("hipMemAdvise"),
      symbol<&Backend::deviceGetStreamPriorityRange>(
          "hipDeviceGetStreamPriorityRange"),
      symbol<&Backend::moduleLoadDataEx>("hipModuleLoadDataEx"),
      symbol<&Backend::graphAddMemcpyNode>("hipGraphAddMemcpyNode"),
  };
  for (const auto& entry : symbols) {
    entry.bind(b, entry.name);
  }

  {
    using hipGetAttrFn = int (*)(int*, int, int);
    static hipGetAttrFn rawGetAttr =
        loadSymbol<hipGetAttrFn>(b.lib, "hipDeviceGetAttribute");
    b.deviceGetAttribute = [](int* pi, int attr, int device) {
      if (!rawGetAttr) return 1;
      return rawGetAttr(pi, cudaToHipDeviceAttribute(attr), device);
    };
  }

  {
    using PrimaryCtxRetainFn = int (*)(void**, int);
    using DeviceSynchronizeFn = int (*)();
    using DeviceGetCacheConfigFn = int (*)(int*);
    using DeviceSetCacheConfigFn = int (*)(int);
    using DeviceSetDeviceFn = int (*)(int);

    static PrimaryCtxRetainFn hipPrimaryCtxRetain =
        loadSymbol<PrimaryCtxRetainFn>(b.lib, "hipDevicePrimaryCtxRetain");
    static DeviceSynchronizeFn hipDeviceSynchronize =
        loadSymbol<DeviceSynchronizeFn>(b.lib, "hipDeviceSynchronize");
    static DeviceGetCacheConfigFn hipDeviceGetCacheConfig =
        loadSymbol<DeviceGetCacheConfigFn>(b.lib, "hipDeviceGetCacheConfig");
    static DeviceSetCacheConfigFn hipDeviceSetCacheConfig =
        loadSymbol<DeviceSetCacheConfigFn>(b.lib, "hipDeviceSetCacheConfig");
    static DeviceSetDeviceFn hipSetDeviceFn =
        loadSymbol<DeviceSetDeviceFn>(b.lib, "hipSetDevice");

    // Map primary contexts to their device ordinal. Unlike CUDA's
    // cuCtxSetCurrent, the HIP runtime API has no way to activate a context;
    // the equivalent is hipSetDevice(). Track which device each retained
    // primary context belongs to so ctxCreate/ctxSetCurrent can rebind the
    // calling thread to the correct device.
    struct PrimaryCtxDevices {
      std::unordered_map<void*, int>& get() {
        static std::unordered_map<void*, int> map;
        return map;
      }
    };
    static PrimaryCtxDevices primaryCtxDevices;

    b.ctxCreate = [](void** ctx, unsigned int /*flags*/, int device) {
      if (!hipPrimaryCtxRetain) return 1;
      CUresult_b result = hipPrimaryCtxRetain(ctx, device);
      if (result == 0 && ctx && *ctx) {
        primaryCtxDevices.get()[*ctx] = device;
        // Like cuCtxCreate, make the new context current.
        if (hipSetDeviceFn) result = hipSetDeviceFn(device);
      }
      return result;
    };
    b.ctxDestroy = [](void* ctx) {
      if (ctx) primaryCtxDevices.get().erase(ctx);
      return 0;
    };
    b.ctxSetCurrent = [](void* ctx) {
      auto& map = primaryCtxDevices.get();
      auto it = map.find(ctx);
      if (it != map.end()) {
        if (!hipSetDeviceFn) return 1;
        return hipSetDeviceFn(it->second);
      }
      // Unknown context: fall back to the legacy HIP API.
      using CtxSetCurrentFn = int (*)(void*);
      static CtxSetCurrentFn fn = loadSymbol<CtxSetCurrentFn>(
          getFlavorBackend(false).lib, "hipCtxSetCurrent");
      if (!fn) return 1;
      return fn(ctx);
    };
    b.ctxSynchronize = []() {
      if (!hipDeviceSynchronize) return 1;
      return hipDeviceSynchronize();
    };
    b.ctxGetCacheConfig = [](int* config) {
      if (!hipDeviceGetCacheConfig) return 1;
      return hipDeviceGetCacheConfig(config);
    };
    b.ctxSetCacheConfig = [](int config) {
      if (!hipDeviceSetCacheConfig) return 1;
      return hipDeviceSetCacheConfig(config);
    };
  }

  {
    using hipMemset2DFn = int (*)(void*, size_t, int, size_t, size_t);
    using hipMemsetD16Fn = int (*)(void*, unsigned short, size_t);
    using hipMemsetD32Fn = int (*)(void*, unsigned int, size_t);
    using hipMemset2DAsyncFn =
        int (*)(void*, size_t, int, size_t, size_t, void*);
    using hipMemsetD16AsyncFn = int (*)(void*, unsigned short, size_t, void*);
    using hipMemsetD32AsyncFn = int (*)(void*, unsigned int, size_t, void*);

    static hipMemset2DFn rawMemset2D =
        loadSymbol<hipMemset2DFn>(b.lib, "hipMemset2D");
    static hipMemsetD16Fn rawMemsetD16 =
        loadSymbol<hipMemsetD16Fn>(b.lib, "hipMemsetD16");
    static hipMemsetD32Fn rawMemsetD32 =
        loadSymbol<hipMemsetD32Fn>(b.lib, "hipMemsetD32");
    static hipMemset2DAsyncFn rawMemset2DAsync =
        loadSymbol<hipMemset2DAsyncFn>(b.lib, "hipMemset2DAsync");
    static hipMemsetD16AsyncFn rawMemsetD16Async =
        loadSymbol<hipMemsetD16AsyncFn>(b.lib, "hipMemsetD16Async");
    static hipMemsetD32AsyncFn rawMemsetD32Async =
        loadSymbol<hipMemsetD32AsyncFn>(b.lib, "hipMemsetD32Async");

    b.memsetD2D8 = [](CUdeviceptr_b dst, size_t pitch, unsigned char value,
                      size_t width, size_t height) {
      if (!rawMemset2D) return 1;
      return rawMemset2D(reinterpret_cast<void*>(dst), pitch, value, width,
                         height);
    };
    b.memsetD2D16 = [](CUdeviceptr_b dst, size_t pitch, unsigned short value,
                       size_t width, size_t height) {
      for (size_t row = 0; row < height; ++row) {
        if (!rawMemsetD16) return 1;
        int err = rawMemsetD16(reinterpret_cast<void*>(dst + row * pitch),
                               value, width);
        if (err != 0) return err;
      }
      return 0;
    };
    b.memsetD2D32 = [](CUdeviceptr_b dst, size_t pitch, unsigned int value,
                       size_t width, size_t height) {
      for (size_t row = 0; row < height; ++row) {
        if (!rawMemsetD32) return 1;
        int err = rawMemsetD32(reinterpret_cast<void*>(dst + row * pitch),
                               value, width);
        if (err != 0) return err;
      }
      return 0;
    };
    b.memsetD2D8Async = [](CUdeviceptr_b dst, size_t pitch, unsigned char value,
                           size_t width, size_t height, CUstream_b stream) {
      if (!rawMemset2DAsync) return 1;
      return rawMemset2DAsync(reinterpret_cast<void*>(dst), pitch, value, width,
                              height, reinterpret_cast<void*>(stream));
    };
    b.memsetD2D16Async = [](CUdeviceptr_b dst, size_t pitch,
                            unsigned short value, size_t width, size_t height,
                            CUstream_b stream) {
      for (size_t row = 0; row < height; ++row) {
        if (!rawMemsetD16Async) return 1;
        int err =
            rawMemsetD16Async(reinterpret_cast<void*>(dst + row * pitch), value,
                              width, reinterpret_cast<void*>(stream));
        if (err != 0) return err;
      }
      return 0;
    };
    b.memsetD2D32Async = [](CUdeviceptr_b dst, size_t pitch, unsigned int value,
                            size_t width, size_t height, CUstream_b stream) {
      for (size_t row = 0; row < height; ++row) {
        if (!rawMemsetD32Async) return 1;
        int err =
            rawMemsetD32Async(reinterpret_cast<void*>(dst + row * pitch), value,
                              width, reinterpret_cast<void*>(stream));
        if (err != 0) return err;
      }
      return 0;
    };
  }

  b.streamWaitEvent = reinterpret_cast<decltype(Backend::streamWaitEvent)>(
      hipStreamWaitEventWrapper);
  b.streamRecordEvent = reinterpret_cast<decltype(Backend::streamRecordEvent)>(
      hipEventRecordWrapper);
  b.launchCooperativeKernel =
      reinterpret_cast<decltype(Backend::launchCooperativeKernel)>(
          hipLaunchCooperativeKernelWrapper);

  {
    struct ArchNameHelper {
      static CUresult_b getArchName(char* name, int maxLen, CUdevice_b device) {
        using GetPropsFn = int (*)(void*, int);
        auto getProps =
            loadSymbol<GetPropsFn>(hipLib(), "hipGetDevicePropertiesR0600");
        if (!getProps) return 1;
        char propBuf[1472] = {};
        int err = getProps(propBuf, device);
        if (err != 0) return err;
        const char* archName = propBuf + 1160;
        int written = snprintf(name, maxLen, "%s", archName);
        if (written < 0 || written >= maxLen) return 1;
        return 0;
      }
      static void*& hipLib() {
        static void* lib = nullptr;
        return lib;
      }
    };
    ArchNameHelper::hipLib() = b.lib;
    b.deviceGetArchName = ArchNameHelper::getArchName;
  }

  b.is_cuda = 0;
  return b;
}

}  // namespace cudawrappers::detail

inline Backend loadCudaBackend() {
  return cudawrappers::detail::CuBackendLoader::loadCuda();
}

inline Backend loadHipBackend() {
  return cudawrappers::detail::CuBackendLoader::loadHip();
}

#endif  // CU_BACKEND_H
