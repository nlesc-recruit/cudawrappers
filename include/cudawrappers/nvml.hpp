#if !defined NVML_H
#define NVML_H
// NVML is not avalailable on AMD
#if !defined(__HIP_PLATFORM_AMD__)

#include <nvml.h>

#include <exception>
#include <string>

#include <cudawrappers/cu.hpp>

namespace nvml {
class Error : public std::exception {
 public:
  explicit Error(nvmlReturn_t result) : _result(result) {}

  const char* what() const noexcept { return nvmlErrorString(_result); }

  operator nvmlReturn_t() const { return _result; }

 private:
  nvmlReturn_t _result;
};

inline void checkNvmlCall(nvmlReturn_t result) {
  if (result != NVML_SUCCESS) throw Error(result);
}

class Context {
 public:
  Context() { checkNvmlCall(nvmlInit()); }

  ~Context() { checkNvmlCall(nvmlShutdown()); }
};

class Device {
 public:
  explicit Device(int index) {
    checkNvmlCall(nvmlDeviceGetHandleByIndex(index, &device_));
  }

  explicit Device(const cu::Device& device) {
    const std::string uuid = device.getUuid();
    checkNvmlCall(nvmlDeviceGetHandleByUUID(uuid.c_str(), &device_));
  }

  void getFieldValues(int valuesCount, nvmlFieldValue_t* values) const {
    checkNvmlCall(nvmlDeviceGetFieldValues(device_, valuesCount, values));
  }

  unsigned int getClock(nvmlClockType_t clockType,
                        nvmlClockId_t clockId) const {
    unsigned int clockMhz;
    checkNvmlCall(nvmlDeviceGetClock(device_, clockType, clockId, &clockMhz));
    return clockMhz;
  }

  unsigned int getPower() const {
    unsigned int power;
    checkNvmlCall(nvmlDeviceGetPowerUsage(device_, &power));
    return power;
  }

  unsigned int getTemperature(nvmlTemperatureSensors_t sensor) const {
#if defined(NVML_API_VERSION) && NVML_API_VERSION >= 12
    nvmlTemperature_t temperature{};
    temperature.version = nvmlTemperature_v1;
    temperature.sensorType = sensor;
    checkNvmlCall(nvmlDeviceGetTemperatureV(device_, &temperature));
    return static_cast<unsigned int>(temperature.temperature);
#else
    unsigned int temp;
    checkNvmlCall(nvmlDeviceGetTemperature(device_, sensor, &temp));
    return temp;
#endif
  }

  nvmlUtilization_t getUtilizationRates() const {
    nvmlUtilization_t util{};
    checkNvmlCall(nvmlDeviceGetUtilizationRates(device_, &util));
    return util;
  }

  nvmlMemory_t getMemoryInfo() const {
    nvmlMemory_t mem{};
    checkNvmlCall(nvmlDeviceGetMemoryInfo(device_, &mem));
    return mem;
  }

  static std::string getDriverVersion() {
    char version[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE]{};
    checkNvmlCall(nvmlSystemGetDriverVersion(version, sizeof(version)));
    return version;
  }

  static std::string getNvmlVersion() {
    char version[NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE]{};
    checkNvmlCall(nvmlSystemGetNVMLVersion(version, sizeof(version)));
    return version;
  }

 private:
  nvmlDevice_t device_;
};
}  // namespace nvml

#endif  //  __HIP_PLATFORM_AMD__
#endif  // NVML_H