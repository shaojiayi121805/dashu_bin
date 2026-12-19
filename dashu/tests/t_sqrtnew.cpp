#include <windows.h>
#include "dashu.h"
#include <bits/stdc++.h>
using namespace gjbin;
static BigInt refSqrt(const BigInt& n){
 if(n.isZero()) return BigInt();
 // binary Newton using existing divmodAbs (works on BigInt)
 size_t bits=n.bitLength(); BigInt x(1ULL); x.shlBitsInPlace((bits+1)/2);
 for(;;){ BigInt q,r; divmodAbs(n,x,q,r); BigInt y=shrBits(add(x,q),1); if(cmp(y,x)>=0) break; x=y; }
 return x;
}
int main(){
 // small edge cases
 for(u64 v=0; v<2000; v++){ BigInt n(v); BigInt r=expr::isqrtBig(n); BigInt rr=refSqrt(n); if(cmp(r,rr)!=0){printf("BAD small %llu\n",(unsigned long long)v);return 1;} }
 std::mt19937_64 rg(123);
 for(int bits=1; bits<=600; bits++){
   int reps = bits<100?20:4;
   for(int t=0;t<reps;t++){
     BigInt n; n.d.assign((bits+63)/64,0); for(auto &x:n.d) x=rg();
     int top=(bits-1)%64; n.d.back() &= (top==63?~0ULL:((1ULL<<(top+1))-1)); if(n.d.back()==0) n.d.back()|=1ULL<<top; n.neg=false; n.norm();
     BigInt r=expr::isqrtBig(n);
     // check r*r <= n < (r+1)^2
     BigInt r2=mul(r,r);
     BigInt rp=addSmall(r,1); BigInt rp2=mul(rp,rp);
     if(cmp(r2,n)>0 || cmp(rp2,n)<=0){printf("BAD bits=%d r=%s\n",bits,r.toHex().c_str()); return 1;}
     if(bits<=64 || t==0){ BigInt rr=refSqrt(n); if(cmp(r,rr)!=0){printf("MISMATCH bits=%d\n",bits);return 1;} }
   }
 }
 // perfect squares some
 for(int bits=2; bits<=400; bits+=7){
   BigInt root; root.d.assign((bits+63)/64,0); for(auto &x:root.d)x=rg(); int top=(bits-1)%64; root.d.back()&=(top==63?~0ULL:((1ULL<<(top+1))-1)); root.neg=false; root.norm(); if(root.isZero()) root=BigInt(1);
   for(int delta=-2; delta<=2; delta++){
     BigInt x=root; if(bits<30 && delta<0) continue; if(delta>0) x=addSmall(x,delta); else if(delta<0) for(int k=0;k<-delta;k++) x=sub(x,BigInt(1)); if(x.isNeg()||x.isZero()) continue;
     BigInt n=mul(x,x);
     BigInt r=expr::isqrtBig(n);
     if(cmp(r,x)!=0){ printf("BAD square bits=%d delta=%d got %s want %s\n",bits,delta,r.toHex().c_str(),x.toHex().c_str()); return 1; }
     if(delta>=0){ BigInt n1=addSmall(n,1); BigInt r1=expr::isqrtBig(n1); if(cmp(r1,x)!=0){printf("BAD square+1 bits=%d\n",bits);return 1;} }
   }
 }
 printf("ALL OK\n");
}

