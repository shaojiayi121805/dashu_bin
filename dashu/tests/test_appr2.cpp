#include <windows.h>
#include "dashu.h"
#include <bits/stdc++.h>
using namespace gjbin;
int main(){ std::mt19937_64 rg(12345);
 for(int n:{49,50,52,64,65,66,80,100,130,200,260}){
  int bad=0,fb=0;
  for(int t=0;t<300;t++){
   GjVec B(n),A(2*n); for(int i=0;i<n;i++)B[i]=rg(); B[n-1]|=1ULL<<63; for(int i=0;i<2*n;i++)A[i]=rg(); A[2*n-1]>>=1;
   // trim A to mimic real input (random top nonzero mostly)
   while(!A.empty()&&A.back()==0)A.pop_back();
   GjVec qa,qe,re;
   bool ok=false; try{ok=gjdiv::divVecApprox(A,B,qa);}catch(std::exception&e){printf("EXC n=%d t=%d %s\n",n,t,e.what());return 0;}
   if(!ok){fb++; gjdiv::divmodVecG(A,B,qe,re);}
   else { gjdiv::divmodVecG(A,B,qe,re); if(qa!=qe){bad++; if(bad<2)printf("BAD n=%d t=%d qa=%zu qe=%zu\n",n,t,qa.size(),qe.size());}}
  }
  printf("n=%d bad=%d fallback=%d\n",n,bad,fb);
 }
}

