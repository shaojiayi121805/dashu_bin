#include <windows.h>
#include "dashu.h"
#include <bits/stdc++.h>
using namespace gjbin;
int main(){std::mt19937_64 rg(77);
 for(int bits:{1000,2000,5000,10000,20000,40000}){
  for(int t=0;t<5;t++){
   BigInt n; size_t L=(bits+63)/64; n.d.assign(L,0); for(auto&x:n.d)x=rg(); int top=(bits-1)%64; n.d.back()&=(top==63?~0ULL:((1ULL<<(top+1))-1)); n.d.back()|=1ULL<<top; n.neg=false; n.norm();
   BigInt r=expr::isqrtBig(n);
   BigInt r2=mul(r,r); BigInt rp=addSmall(r,1); BigInt rp2=mul(rp,rp);
   if(cmp(r2,n)>0 || cmp(rp2,n)<=0){printf("BAD bits=%d t=%d\n",bits,t); return 1;}
  }
  printf("ok bits=%d\n",bits);
 }
}
