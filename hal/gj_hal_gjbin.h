// GJ-HAL x86-64 adapter: existing gjbin limb primitives become the AVX2 layer.
// Include order: this file includes dashu_bin.h first, then gj_hal.h.
// Note: dashu_bin.h contains a large production header and a TU-local
// "#pragma GCC target(avx2,...)"; it is intentionally kept out of gj_hal.h.
#ifndef GJ_HAL_GJBIN_H
#define GJ_HAL_GJBIN_H

#if !defined(GJ_HAL_GJBIN_PREINCLUDED)
#include "../dashu_bin.h"
#endif
#include "gj_hal.h"

namespace gjhal {

inline Ops gjbinAvx2Ops() {
    Ops o = {};
    o.add_n = &gjbin::gjbin_add_n_fast;
    o.sub_n = &gjbin::gjbin_sub_n_fast;
    o.cmp = &detail::scalar_cmp;
    o.mul_1 = &gjbin::gjbin_mul_1;
    o.addmul_1 = &gjbin::gjbin_addmul1u;
    o.submul_1 = &gjbin::gjbin_submul_ret;
    o.lehmer2_eq = &gjbin::gjbin_lehmer2_eq;
    o.lehmer2_add_eq = &gjbin::gjbin_lehmer2_add_eq;
    o.mul_1_52 = &detail::scalar_mul_1_52;
    o.addmul_1_52 = &detail::scalar_addmul_1_52;
    return o;
}

inline BoundHal selectHalGjbin(const char *requested = nullptr) {
    Ops ext = gjbinAvx2Ops();
    return selectHal(requested, &ext);
}

} // namespace gjhal

#endif // GJ_HAL_GJBIN_H
