// Compile-time check of the generated constants header WITHOUT any CUDA
// installation: compile with plain g++ and no CUDA include paths.
//
//     g++ -std=c++17 -I include tools/check_generated_constants.cpp -o check &&
//     ./check
//
// CUresult is normally provided by cuda.h; declare it so the header can be
// parsed standalone.

#include <cstdint>

typedef int CUresult;

#include "cudawrappers/cudawrappers_constants.hpp"

int main() {
  // Values previously wrong in the hand-written mirrors.
  return CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY == 19 &&
                 CU_DEVICE_ATTRIBUTE_COMPUTE_MODE == 20 &&
                 CU_MEM_ATTACH_HOST == 0x2 && CU_MEM_ATTACH_SINGLE == 0x4
             ? 0
             : 1;
}
