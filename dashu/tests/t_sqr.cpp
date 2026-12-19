#include "dashu.h"
#include <cstdio>
#include <random>
#include <vector>
using namespace gjbin;

int main() {
    std::mt19937_64 rng(987654321ULL);
    BigInt m("89884656743115795386465259539451236680898848947115328636715040578866337902750481566354238661203768010560056939935696678829394884407208311246423715319737062188883946712432742638151109800623047059726541476042502884419075341171231440736956555270413618581675255342293149119973622969239858152417678164812112080953");
    MontCtx ctx;
    ctx.init(m);
    int n = ctx.n;
    std::vector<u64> a((size_t)n), o1((size_t)n), o2((size_t)n), tmp((size_t)(2 * n + 8));
    int bad = 0;
    for (int it = 0; it < 3000; it++) {
        for (int i = 0; i < n; i++) a[(size_t)i] = rng();
        a[(size_t)(n - 1)] &= 0x7FFFFFFFFFFFFFFFULL;
        montMulRaw(ctx, a.data(), a.data(), o1.data(), tmp.data());
        montSqrRaw(ctx, a.data(), o2.data(), tmp.data());
        for (int i = 0; i < n; i++) if (o1[(size_t)i] != o2[(size_t)i]) { bad++; break; }
    }
    for (int sp = 0; sp < 3; sp++) {
        for (int i = 0; i < n; i++) a[(size_t)i] = 0;
        if (sp == 1) a[0] = 1;
        if (sp == 2) { for (int i = 0; i < n; i++) a[(size_t)i] = ~0ULL; }
        montMulRaw(ctx, a.data(), a.data(), o1.data(), tmp.data());
        montSqrRaw(ctx, a.data(), o2.data(), tmp.data());
        for (int i = 0; i < n; i++)
            if (o1[(size_t)i] != o2[(size_t)i]) { printf("edge %d bad at limb %d\n", sp, i); bad++; break; }
    }
    printf("SQR TEST bad=%d / 3003\n", bad);
    return 0;
}
