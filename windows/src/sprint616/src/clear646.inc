// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
  if(arc646::enabled()){
    auto &bank=arc646::store;
    for(auto &record:bank.prior)for(auto point:record.pts)m_.snap_free(point.id);
    bank=arc646::Store{};
  }
