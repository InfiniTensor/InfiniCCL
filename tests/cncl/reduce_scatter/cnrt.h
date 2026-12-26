#pragma once

#include <cstddef>
#include <cstdlib>

// CPU-only declarations. Unintended queue, staging or sync calls fail to link.
using cnrtQueue_t = struct Queue*;
enum cnrtRet_t { cnrtSuccess };
enum { cnrtMemcpyHostToDev, cnrtMemcpyDevToHost, cnrtMemTypeDevice };
struct cnrtPointerAttributes_t { int type; };

inline cnrtRet_t cnrtGetLastError() { std::abort(); }
const char* cnrtGetErrorStr(cnrtRet_t);
inline cnrtRet_t cnrtPointerGetAttributes(cnrtPointerAttributes_t*, const void*) {
  std::abort();
}
cnrtRet_t cnrtMalloc(void**, std::size_t);
cnrtRet_t cnrtFree(void*);
cnrtRet_t cnrtMemset(void*, int, std::size_t);
cnrtRet_t cnrtGetDevice(int*);
cnrtRet_t cnrtSetDevice(int);
cnrtRet_t cnrtSyncDevice();
cnrtRet_t cnrtQueueSync(cnrtQueue_t);
cnrtRet_t cnrtQueueCreate(cnrtQueue_t*);
cnrtRet_t cnrtQueueDestroy(cnrtQueue_t);
