// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Xenithium · which card a device is, and the card it runs as (rt/card.hpp; the table and the logic: util/cards.hpp).
#include "xenithium/rt/card.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <set>

namespace xenithium::rt {

util::CardView card_view(const l0::DeviceInfo &info) {
  return util::card_view(info.device_id, info.name, static_cast<int>(info.eu_total()) / (info.device_id == 0x56a0 ? 16 : kXvePerCore), info.vram_bytes);
}

uint64_t emulated_vram_cut(const l0::DeviceInfo &info) {
  if (util::emu_card_off(util::emu_card_value())) return 0;
  try {
    return card_view(info).vram_cut;
  } catch (...) {
    return 0;  // the Fabric refuses the setting; a size query does not
  }
}

uint64_t vram_cut(const l0::DeviceInfo &info, uint64_t size) {
  return std::max(emulated_vram_cut(info), util::vram_cap_cut(size));
}

void log_card(size_t index, const l0::DeviceInfo &info) {
  static std::mutex mu;
  static std::set<std::string> seen;
  const util::CardView v = card_view(info);  // throws on a bad XEN_EMU_CARD before anything is allocated
  std::lock_guard<std::mutex> lk(mu);
  if (!seen.insert(info.pci_bdf() + "/" + info.name).second) return;
  std::fprintf(stderr, "card %zu: %s; %s at %s\n", index, v.describe().c_str(), info.name.c_str(), info.pci_bdf().c_str());
  if (const double cap = util::vram_cap_gib(); cap > 0)
    std::fprintf(stderr, "card %zu: VRAM capped to %.2f GiB (XEN_VRAM_CAP_GIB): every budget sees that much; a budget, not a fence (docs/SMALLCARD.md)\n", index, cap);
}

std::vector<LaunchProfile> resolve_launch_profiles(std::span<const l0::DeviceInfo> infos) {
  std::vector<FabricCard> cards;
  cards.reserve(infos.size());
  for (const l0::DeviceInfo &info : infos)
    cards.push_back({.view = card_view(info), .threads_per_xve = static_cast<int>(info.threads_per_eu), .clock_mhz = static_cast<int>(info.clock_mhz)});
  FabricProfile fp = resolve_fabric_profile(cards, launch_profile_value());
  // DG2 A770 has 16 256-bit vector engines per core. Xe2's 8 would double
  // the core count and skew the wave size. Preserve the real hardware slots.
  if (launch_profile_auto(launch_profile_value()) && util::emu_card_off(util::emu_card_value())
      && !infos.empty() && std::all_of(infos.begin(), infos.end(), [](auto &d){return d.device_id == 0x56a0;})) {
    fp.source = "Intel DG2, 16 vector engines per core";
    for (auto &c : fp.per_card) c.thread_slots *= 2;
  }

  static std::mutex mu;
  static std::set<std::string> said;  // a process that opens several fabrics of the same cards logs the line once
  std::lock_guard<std::mutex> lk(mu);
  if (said.insert(fp.describe()).second) std::fprintf(stderr, "profile: %s\n", fp.describe().c_str());
  for (const std::string &w : fp.warnings)
    if (said.insert(w).second) std::fprintf(stderr, "profile: warning: %s\n", w.c_str());
  return std::move(fp.per_card);
}

}  // namespace xenithium:rt
