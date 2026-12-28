// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
template<bool TREE,int Height,int UR,int W,bool Pairs,bool Fused,bool Eager,bool PT>class K833;
template<bool TREE,int Height,int UR,int W,bool Pairs,bool Fused,bool Eager,bool PT>
sycl::event attn833(sycl::queue &q, const QsaShape &s, int rows, const QsaCache &c, const SegW &sw, const QsaScratch &sc) {
  constexpr QsaKv KV=QsaKv::i8v4;
  constexpr int G=8,TPW=1;constexpr bool SPLIT=false;
  constexpr bool I8 = KV != QsaKv::bf16;  // int8 K codes (V int8 or int4) + per-token scales
  constexpr bool V4 = KV == QsaKv::i8v4;  // V as int4 codes, two per byte
  constexpr int kI = 16, kE = I8 ? 1 : 2;
  constexpr int kTokOff = 0, kKsOff = kTokOff + kTile, kVsOff = kKsOff + kTile;            // floats / ints
  constexpr bool kLines = I8 && (G == 6 || G == 8 || SPLIT);  // the scores' K by cache lines (above): decode steps and the prefill's tile groups
  constexpr int kLq = 4;                               // kLines: an item = 1 / kLq of the dims x 1 / kLq of the tile's tokens
  constexpr int kSubs = kTile / 16;
  static_assert(kI == kLq * kLq && kD == kLq * 64 && kSubs == kLq, "kLines: 16 items = 4 dim quarters (a 64-byte line each) x 4 x 16 tokens");
  constexpr bool kChain=false;
  static_assert(KV==QsaKv::i8v4&&G==8&&TPW==1&&!SPLIT);             // a quarter's dim groups chained on one accumulator (above)
  // partial dots: [dim group][head][token]; kLines: [sub][dim group][head][token]; kChain: [sub][dims quarter][head][token]
  constexpr int kSpOff = kVsOff + kTile, kSpN = 8*64;
  // the scores [head][token] (kChain: none, the softmax items sum the partials), then P
  constexpr int kScOff = kSpOff + kSpN, kPvOff = kScOff, kMlOff = kPvOff + G * kTile;
  constexpr int kAlOff = kMlOff + 2 * G + 16;  // the online softmax's per-head rescale of o
  constexpr int kSlm = (kAlOff + 16) * 4;
  constexpr bool kWhole = SPLIT && TPW == kQsaSplitPfTiles;  // the row's whole half in one work-group (above)
  constexpr int kOwn = G / 2;                                // kWhole: the card's own q heads of the kv head's G
  constexpr int kTG = kWhole ? 1 : (kT + TPW - 1) / TPW;     // tile groups per (row, kv head)
  const int aq = s.attn_hq(), hkv = s.hkv();
  const int side = s.kv_side(), tree_row0 = c.tree_row0;  // SPLIT
  if (kWhole && (s.hq() != kOwn || hkv != 1)) throw std::invalid_argument("qsa attention: the split's prefill instance takes one kv head and half its q heads per card");
  [[maybe_unused]] float *pend = sc.pend;  // kWhole: the pair's states
  [[maybe_unused]] uint32_t *peer_inbox = sc.pair.peer_inbox;
  [[maybe_unused]] const int pair_rows = sc.pair.rows_max, pair_parity = sc.pair_parity;
  const uint8_t *kp = c.k, *vp = c.v;
  const float *ksp = c.ks, *vsp = c.vs;
  const int32_t *pages0 = c.pages, *sel = sc.sel, *sel_n = sc.sel_n, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  const bf16 *qb = sc.q;
  float *part = sc.part;
  static_assert(!TREE || TPW == 1, "tree rows run in decode steps (one tile per work-group)");
  static_assert(!kWhole || kQsaSplitSel <= TPW * kTile, "kWhole: one work-group holds the half's tiles");
  return q.parallel_for<K833<TREE,Height,UR,W,Pairs,Fused,Eager,PT>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kTG) * kI}, {1, 1, kI}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        // a (row, kv head, tile group) grid: the ids come from the launch, not from divisions by the run-time head count in every item
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), tg = static_cast<int>(it.get_group(2));
        const int i = static_cast<int>(it.get_local_id(2));
        // nblk <= 512: the selection is every block (select would write 0 .. nblk - 1), so token
        // lt of the selection is position lt and sel is not read (many-row batches skip select).
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        TreeRow tr{srw.pos, srw.j, kAncIdentity, false};
        if constexpr (TREE) tr = tree_row(rec, rstride, srw);
        const int p = tr.vp, nblk = (p + 1) / kQsaCompress, p0 = srw.pos - srw.j;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;  // the open block's tokens 4 nblk .. p
        // SPLIT: two of each selected block's four tokens (4 b + side, 4 b + side + 2), then the tail's of this side
        const int ntok = SPLIT ? 2 * nsel + (tail - side + 1) / 2 : nsel * kQsaCompress + tail;
        // (kWhole: a row without a token on this side - position 0 on side 1 - still sends its empty states, max -inf,
        // sum 0, o 0: the partner's combine waits for them)
        if (!kWhole && tg * TPW * kTile >= ntok) return;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
        // the DPAS split: 12 heads = 8 + 4 rows; 8 heads (qwen4_moe: 16 q / 2 kv, one or two cards) = one full 8-row
        // call; 6 heads (TP4) = one 8-row call, rows 6-7 zero (a DPAS row's sums do not depend on the other rows: each
        // head's bits are the 12-head kernel's)
        static_assert(G == 12 || G == 8 || G == 6, "attention DPAS split: 8 + 4 heads, 8 in one call, or 6 in 8 rows");
        constexpr int kQA = G > 8 ? G : 8;  // A operand rows
        esimd::simd<float, 128> o8(0.f);
        esimd::simd<float, 64> o4(0.f);
        float Mrun = -INFINITY, Lrun = 0.f;  // item i < G: head i's running max and sum over the group's tiles
#pragma unroll 1
        for (int tt = 0; tt < TPW; ++tt) {
        const int tile = tg * TPW + tt;
        const int t0 = tile * kTile;
        if (t0 >= ntok) break;
        const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
        if (tt > 0) esimd::barrier();  // the previous tile's SLM reads are done
        esimd::simd<int32_t,4> slots;
        esimd::simd<float,4> key_sc;
        // token slots of the tile (dead slots repeat the last token)
        {
          constexpr int kPer = kTile / kI;
          esimd::simd<int32_t, kPer> sl;
          esimd::simd<float, kPer> kss(1.f), vss(1.f);
#pragma unroll
          for (int j = 0; j < kPer; ++j) {
            int t = i * kPer + j;
            t = t < nt ? t : nt - 1;
            const int lt = t0 + t;
            int slot;
            if constexpr (SPLIT) {
              const int blk = lt / 2;  // the selection's block (lt < 2 nsel), else the tail
              const int tok = lt < 2 * nsel ? (every ? blk : sel[r * kQsaTopBlocks + blk]) * kQsaCompress + side + 2 * (lt & 1)
                                            : nblk * kQsaCompress + side + 2 * (lt - 2 * nsel);
              if (TREE && tr.tree && tok >= p0)  // a tree row's path: its ancestor's row in the step area
                slot = tree_row0 + ((r - srw.j) + anc_row(tr.anc, tok - p0)) * hkv + kvh;
              else
                slot = (pages[tok / kQsaPage] * hkv + kvh) * (kQsaPage / 2) + (tok % kQsaPage) / 2;
            } else {
              int tok = every                       ? lt
                        : lt < nsel * kQsaCompress ? sel[r * kQsaTopBlocks + lt / kQsaCompress] * kQsaCompress + (lt % kQsaCompress)
                                                   : nblk * kQsaCompress + (lt - nsel * kQsaCompress);
              if constexpr (TREE) tok = tok >= p0 ? p0 + anc_row(tr.anc, tok - p0) : tok;  // the path's row slot
              slot = (pages[tok / kQsaPage] * hkv + kvh) * kQsaPage + (tok % kQsaPage);
            }
            sl[j] = slot;
            if constexpr (I8) {
              kss[j] = ksp[slot];
              if constexpr (!V4) vss[j] = vsp[slot];  // int8-v4: per 16-dim slot, applied per item in P V
            }
          }
          esimd::slm_block_store<int32_t, kPer>(so(kTokOff + i * kPer), sl);
          slots=sl;key_sc=kss;
        }
        auto tile16 = [&](const uint8_t *, esimd::simd<int32_t, 16>) SYCL_ESIMD_FUNCTION {return esimd::simd<bf16,256>(0.f);};
        auto tile16v = [&](esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
          if constexpr (V4) {
            esimd::simd<uint32_t, 32> off;
            const esimd::simd<uint32_t, 16> rb = esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kD / 2) + static_cast<uint32_t>(i * 8);
            off.template select<16, 2>(0) = rb;
            off.template select<16, 2>(1) = rb + 4u;
            esimd::simd<uint32_t,32> raw;
            if constexpr(Pairs){
              const auto pair=esimd::gather<uint64_t,16>(reinterpret_cast<const uint64_t*>(vp),rb);
              raw=pair.template bit_cast_view<uint32_t>();
            }else raw=esimd::gather<uint32_t,32>(reinterpret_cast<const uint32_t*>(vp),off);
            if constexpr(Fused){
              using esimd::bfn_t;
              using V=esimd::simd<uint32_t,16>;
              constexpr auto F=(bfn_t::x & bfn_t::y) ^ bfn_t::z;
              const esimd::simd<uint8_t,128> src=raw.template bit_cast_view<uint8_t>();
              esimd::simd<uint32_t,128> dest;
#pragma unroll
              for(int z=0;z<8;z++){
                const V u=src.select<16,1>(16*z);
                V lb=esimd::bfn<F>(u,V(15u),V(0x4b000008u));
                V hb=esimd::bfn<F>(u,V(240u),V(0x4b000080u));
                const esimd::simd<float,16> lo=lb.bit_cast_view<float>()-8388616.f;
                const esimd::simd<float,16> hi=hb.bit_cast_view<float>()*.0625f-524296.f;
                V v=hi.bit_cast_view<uint32_t>();
                v.bit_cast_view<uint16_t>().select<16,2>(0)=lo.bit_cast_view<uint16_t>().select<16,2>(1);
                dest.select<16,1>(z*16)=v;
              }
              return esimd::simd<bf16,256>(dest.bit_cast_view<bf16>());
            }
            const esimd::simd<int8_t, 128> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<int32_t, 128> w = sb;  // sign-extended bytes
            const esimd::simd<int32_t, 128> l4 = w & 0xF;
            const esimd::simd<float, 128> lo = l4 - ((l4 & 8) << 1), hi = w >> 4;
            esimd::simd<bf16, 256> out;
            out.template select<128, 2>(0) = esimd::simd<bf16, 128>(lo);
            out.template select<128, 2>(1) = esimd::simd<bf16, 128>(hi);
            return out;
          } else {
            return tile16(vp, sl);
          }
        };
        const float kmul = 1.f / 16.f;  // 1 / sqrt(256)
        const auto *q0=qb+static_cast<size_t>(r)*8*256;
        esimd::simd<float,32> acc(0.f);
        if(i*4<nt){
#pragma unroll UR
          for(int g=0;g<16/W;g++){
            esimd::simd<int8_t,64*W> line;
#pragma unroll
            for(int l=0;l<4;l++)
              line.template select<16*W,1>(l*16*W)=esimd::block_load<int8_t,16*W>(reinterpret_cast<const int8_t*>(kp)+slots[l]*256+16*W*g);
#pragma unroll
            for(int j=0;j<W;j++){
            const int dg=g*W+j;
            const auto b=esimd::block_load<bf16,128>(q0+128*dg);
            esimd::simd<int8_t,64> raw;
#pragma unroll
            for(int l=0;l<4;l++)raw.select<16,1>(l*16)=line.template select<16,1>(l*16*W+j*16);
            esimd::simd<bf16,16*Height> a(0.f);
            const esimd::simd<float,64> f=raw;
            a.template select<64,1>(0)=esimd::simd<bf16,64>(f);
            auto v=xmx::dpas<8,Height,float,float,bf16,bf16>(esimd::simd<float,8*Height>(0.f),b,a);
            acc+=v.template select<32,1>(0);
            }
          }
        }
#pragma unroll
        for(int h=0;h<8;h++){
          const esimd::simd<float,4> flat=acc.select<4,8>(h);
          esimd::slm_block_store<float,4>(so(kSpOff+h*64+i*4),esimd::simd<float,4>(flat*kmul*key_sc));
        }
        esimd::barrier();
        auto head_scores = [&](int h) SYCL_ESIMD_FUNCTION {
           return esimd::slm_block_load<float,64>(so(kSpOff+h*64));
        };
        // ---- softmax per head over the tile ----
        if (i < G) {
          esimd::simd<float, kTile> sv;
          sv = head_scores(i);

          esimd::simd<int32_t, kTile> ti(0, 1);
          sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
          const float mx = esimd::hmax<float>(sv);
          esimd::simd<float, kTile> pe = esimd::exp(sv - mx);
          pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
          const float l = esimd::reduce<float>(pe, std::plus<>());
          if constexpr (TPW > 1) {  // online: rescale the group's running sums to the new max
            const float Mn = Mrun > mx ? Mrun : mx;
            esimd::simd<float, 2> d2;
            d2[0] = Mrun - Mn;
            d2[1] = mx - Mn;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const float al = e2[0], be = e2[1];
            pe *= be;
            Lrun = Lrun * al + l * be;
            Mrun = Mn;
            esimd::slm_scalar_store<float>(so(kAlOff + i), al);
          } else {
            Mrun = mx;
            Lrun = l;
          }
          if constexpr (I8 && !V4) pe *= esimd::slm_block_load<float, kTile>(so(kVsOff));
          if constexpr(PT){
#pragma unroll
            for(int z=0;z<4;z++)esimd::slm_block_store<float,16>(so(kPvOff+z*128+i*16),pe.select<16,1>(16*z));
          }else esimd::slm_block_store<float, kTile>(so(kPvOff + i * kTile), pe);
        }
        esimd::barrier();
        if constexpr (TPW > 1) {
          const esimd::simd<float, 16> al = esimd::slm_block_load<float, 16>(so(kAlOff));
#pragma unroll
          for (int h = 0; h < G; ++h) {
            if (h < 8)
              o8.template select<16, 1>(h * 16) *= al[h];
            else
              o4.template select<16, 1>((h - 8) * 16) *= al[h];
          }
        }
        // ---- P V on DPAS: C (heads x 16 dims) += P (heads x 16 tokens) . V (16 tokens x 16 dims),
        // V as B in token-pair VNNI order; P = hi + lo (two bf16 parts, ~16 significant bits).
#pragma unroll 1
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 >= nt) break;
          const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
            constexpr int kIg = kQsaV4Group / 16;  // items per group
            const int gi = i / kIg;
            const esimd::simd<uint32_t, 16> so4 = (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kQsaV4Scales / 2) + static_cast<uint32_t>(gi / 2)) * 4u;
            esimd::simd<uint32_t,16> dw;
            if constexpr(Eager){
            dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
            }
          esimd::simd<bf16, 256> vb = tile16v(sl);
          esimd::simd<bf16, 256> bv;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) {
            bv.template select<16, 2>(qq * 32) = vb.template select<16, 1>(2 * qq * 16);
            bv.template select<16, 2>(qq * 32 + 1) = vb.template select<16, 1>((2 * qq + 1) * 16);
          }
          esimd::simd<float, kQA * 16> pw(0.f);  // rows past G stay zero (6 heads: the 8-row call's rows 6-7)
          if constexpr(PT){
            pw.template select<64,1>(0)=esimd::slm_block_load<float,64>(so(kPvOff+sub*128));
            pw.template select<64,1>(64)=esimd::slm_block_load<float,64>(so(kPvOff+sub*128+64));
          }else{
#pragma unroll
          for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + h * kTile + sub * 16));
          }
          if constexpr (V4) {  // this item's dims share one scale per token: fold it into P (fp32) before the hi / lo split
            static_assert(kQsaV4Group % 16 == 0 && kQsaV4Scales % 2 == 0, "an item's 16 dims in one group; scales in dword pairs");
            if constexpr(!Eager){
            dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
            }
            esimd::simd<uint32_t, 16> fb = (gi & 1 ? dw >> 16 : dw & 0xFFFFu) << 16;  // the bf16 scale's bits as fp32
            const esimd::simd<float, 16> vsg = fb.template bit_cast_view<float>();
#pragma unroll
            for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) *= vsg;
          }
          esimd::simd<bf16, kQA * 16> ph = pw;
          esimd::simd<bf16, kQA * 16> pl = pw - esimd::simd<float, kQA * 16>(ph);
          const esimd::simd<bf16, 128> h8 = ph.template select<128, 1>(0), l8 = pl.template select<128, 1>(0);
          o8 = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(o8, bv, h8);
          o8 = ::arc_dg2::dpas<8, 8, float, float, bf16, bf16>(o8, bv, l8);
          if constexpr (G > 8) {
            const esimd::simd<bf16, 64> h4 = ph.template select<64, 1>(128), l4 = pl.template select<64, 1>(128);
            o4 = ::arc_dg2::dpas<8, 4, float, float, bf16, bf16>(o4, bv, h4);
            o4 = ::arc_dg2::dpas<8, 4, float, float, bf16, bf16>(o4, bv, l4);
          }
        }
        }  // the group's tiles
        // head h's o of this item's 16 dims
        auto o_of = [&](int h) SYCL_ESIMD_FUNCTION {
          return h < 8 ? esimd::simd<float, 16>(o8.template select<16, 1>((h % 8) * 16)) : esimd::simd<float, 16>(o4.template select<16, 1>((h % 4) * 16));
        };
        if constexpr (kWhole) {
          // the row's final states to the pair: this item's 16 dims of every head's o, and (item h) head h's max | sum
          esimd::simd<float, 16> ml(0.f);
          ml[0] = Mrun;
          ml[1] = Lrun;
#pragma unroll
          for (int h = 0; h < G; ++h) {
            esimd::simd<float, 16> oh = o_of(h);
            if (h / kOwn == side) {
              float *own = pend + (static_cast<size_t>(r) * kOwn + h % kOwn) * kQsaPairWords;
              esimd::block_store<float, 16>(own + i * 16, oh);
              if (i == h) esimd::block_store<float, 16>(own + kD, ml);
            } else {
              uint32_t *slot = peer_inbox + pair_slot(pair_parity, pair_rows, r, kOwn, h % kOwn);
              mail::mail_send<16>(slot + i * 16, oh.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
              if (i == h) mail::mail_send<16>(slot + kD, ml.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
            }
          }
        } else {
          if (i < G) {
            float *pm = part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * G + i) * kPartStride + kD;
            esimd::simd<float, 2> ml;
            ml[0] = Mrun;
            ml[1] = Lrun;
            esimd::block_store<float, 2>(pm, ml);
          }
#pragma unroll
          for (int h = 0; h < G; ++h)
            esimd::block_store<float, 16>(part + ((static_cast<size_t>(r * hkv + kvh) * kTG + tg) * G + h) * kPartStride + i * 16, o_of(h));
        }
      });
}
