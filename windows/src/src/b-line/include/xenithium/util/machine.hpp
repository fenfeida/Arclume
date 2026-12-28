// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Xenithium · the machine a process runs on, as a benchmark records it: the OS, the kernel, the CPU, its threads and the
// host memory. The server reports its own in GET /v1/models; xenithium-bench records the machine it ran on. Read from
// /etc/os-release, uname(2), /proc/cpuinfo and /proc/meminfo: no root, nothing that names a user or a path.
#pragma once

#include "win_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <istream>
#include <string>

namespace xenithium::util {

struct Machine {
  std::string os;  // os-release's PRETTY_NAME, "Ubuntu 26.04.1 LTS"; empty = not known
  std::string kernel;  // uname's release, "7.0.0-43-generic"
  std::string cpu;  // the first "model name" of /proc/cpuinfo, "AMD EPYC 7282 16-Core Processor"
  int cpu_threads = 0;  // online logical CPUs
  int memory_gib = 0;  // MemTotal, rounded to whole GiB
};

// MemTotal of a /proc/meminfo text, in whole GiB; 0 = not known (no such line, or not a number: a container's shim).
// strtoll, not stod: it never throws, and this runs at the server's startup.
inline int memory_gib_from(std::istream &meminfo) {
  std::string line;
  while (std::getline(meminfo, line))
    if (line.rfind("MemTotal:", 0) == 0) {
      const long long kb = std::strtoll(line.c_str() + 9, nullptr, 10);
      if (kb <= 0) return 0;
      return static_cast<int>(std::min(std::llround(static_cast<double>(kb) / (1024.0 * 1024.0)), 1LL << 30));  // capped: an int
    }
  return 0;
}

inline Machine this_machine() {
  Machine m;
  m.os="Windows";
  if(utsname u{}; ::arc_uname(&u)==0) m.kernel=u.release;
  if(auto c=std::getenv("PROCESSOR_IDENTIFIER"))m.cpu=c;
  m.cpu_threads=static_cast<int>(arc_threads());
  uint64_t mem,free;
  if(arc_phys(mem,free))m.memory_gib=static_cast<int>((mem+(1ull<<29))>>30);
  return m;
}

}  // namespace xenithium::util
