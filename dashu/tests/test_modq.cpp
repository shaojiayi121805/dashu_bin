#include <windows.h>
#include "dashu.h"
#include <bits/stdc++.h>
using namespace gjbin;
int main(){ std::mt19937_64 rg(7);
 for(int n:{49,65,100,130,260,300}){
  for(int t=0;t<20;t++){
   GjVec b(n),a(2*n); for(int i=0;i<n;i++)b[i]=rg(); b[n-1]|=1ULL<<63; for(int i=0;i<2*n;i++)a[i]=rg(); a[2*n-1]>>=1;
   GjVec q,r; gjdiv::divmodVecG(a,b,q,r);
   GjVec q2,r2; gjdiv::divmodVecG(a,b,q2,r2);
   GjVec rm; gjdiv::modVecExactG(a,b,rm);
   if(rm!=r){printf("MOD BAD n=%d t=%d\n",n,t); return 1;}
   GjVec qa; if(gjdiv::divVecApprox(a,b,qa)){ if(qa!=q){printf("Q BAD n=%d t=%d\n",n,t); return 1;} }
  }
  printf("ok n=%d\n",n);
 }
}
