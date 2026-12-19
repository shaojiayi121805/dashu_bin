#include <windows.h>
#include "dashu.h"
#include <bits/stdc++.h>
using namespace gjbin;
int main(){ std::mt19937_64 rg(777);
 for(int n=3;n<=48;n++){
  int bad=0,fb=0;
  for(int t=0;t<200;t++){
   GjVec B(n); for(int i=0;i<n;i++)B[i]=rg(); B[n-1]|=(1ULL<<63);
   int extra=(t&1)?1:0; int na=2*n-1+extra;
   GjVec A(na); for(int i=0;i<na;i++)A[i]=rg();
   // scale A to be < B*beta^n? if size 2n top half random with top bit maybe >? ensure top limb <= B top
   if(extra) A[na-1]>>=1;
   while(!A.empty()&&A.back()==0)A.pop_back();
   if((int)A.size()<n) continue;
   GjVec qa,qe,re;
   bool ok=gjdiv::divVecApproxRaw(A.data(),A.size(),B.data(),n,qa);
   gjdiv::divmodVecG(A,B,qe,re);
   if(!ok){fb++; continue;}
   if(qa!=qe){bad++; if(bad<3) printf("BAD n=%d t=%d qa=%zu qe=%zu\n",n,t,qa.size(),qe.size());}
  }
  if(bad||fb) printf("n=%d bad=%d fallback=%d\n",n,bad,fb);
 }
 printf("done\n");
}