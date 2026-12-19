#include <windows.h>
#include "dashu.h"
#include <gmp.h>
#include <bits/stdc++.h>
using namespace gjbin;
using Clk=std::chrono::steady_clock;
static double us(Clk::time_point a,Clk::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}
template<class F> double bulk(F f,int it,int reps){double best=1e30;for(int k=0;k<reps;k++){auto t0=Clk::now();for(int i=0;i<it;i++)f();auto t1=Clk::now();double d=us(t0,t1)/it;if(d<best)best=d;}return best;}
int main(){SetThreadAffinityMask(GetCurrentThread(),1); std::mt19937_64 rg(20261218);
 std::string sn(10000,'0'), sd(5000,'0'); sn[0]='1'; sd[0]='1'; for(size_t i=1;i<sn.size();i++)sn[i]='0'+rg()%10; for(size_t i=1;i<sd.size();i++)sd[i]='0'+rg()%10;
 BigInt A(sn),B(sd); mpz_t ga,gb,gq; mpz_init_set_str(ga,sn.c_str(),10); mpz_init_set_str(gb,sd.c_str(),10); mpz_init(gq);
 // interleave 5 rounds
 double bo_d=1e30,bo_m=1e30,bg_q=1e30,bg_r=1e30;
 for(int k=0;k<5;k++){
  double d=bulk([&]{BigInt q=div(A,B);(void)q;},100,3); if(d<bo_d)bo_d=d;
  double q=bulk([&]{mpz_tdiv_q(gq,ga,gb);},100,3); if(q<bg_q)bg_q=q;
  double m=bulk([&]{BigInt r=mod(A,B);(void)r;},100,3); if(m<bo_m)bo_m=m;
  double r=bulk([&]{mpz_tdiv_r(gq,ga,gb);},100,3); if(r<bg_r)bg_r=r;
 }
 printf("ours div %.3f us  GMP tdiv_q %.3f us  ratio %.3f\n",bo_d,bg_q,bo_d/bg_q);
 printf("ours mod %.3f us  GMP tdiv_r %.3f us  ratio %.3f\n",bo_m,bg_r,bo_m/bg_r);
 mpz_clear(ga);mpz_clear(gb);mpz_clear(gq);
}
