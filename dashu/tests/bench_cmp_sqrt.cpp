#include <windows.h>
#include "dashu.h"
#include <gmp.h>
#include <bits/stdc++.h>
using namespace gjbin;
using Clk=std::chrono::steady_clock;
static double us(Clk::time_point a,Clk::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}
template<class F> double bulk(F f,int it,int reps){double best=1e30;for(int k=0;k<reps;k++){auto t0=Clk::now();for(int i=0;i<it;i++)f();auto t1=Clk::now();double d=us(t0,t1)/it;if(d<best)best=d;}return best;}
static std::mt19937_64 rng(20261219);
static std::string rnd(size_t n){std::string s(n,'0');s[0]=char('1'+rng()%9);for(size_t i=1;i<n;i++)s[i]=char('0'+rng()%10);return s;}
int main(){SetThreadAffinityMask(GetCurrentThread(),1);
 for(size_t d : {2000,10000,20000,50000}){ std::string s=rnd(d); BigInt n(s); mpz_t ga,gr; mpz_init_set_str(ga,s.c_str(),10); mpz_init(gr);
  double bo=1e30,bg=1e30; int it=d<=10000?5:2;
  for(int k=0;k<4;k++){
   double o=bulk([&]{BigInt r=Isqrt(n);(void)r;},it,3); if(o<bo)bo=o;
   double g=bulk([&]{mpz_sqrt(gr,ga);},it,3); if(g<bg)bg=g;
  }
  printf("D=%zu ours %.4f ms GMP %.4f ms ratio %.3f\n",d,bo/1000.0,bg/1000.0,bo/bg);
  mpz_clear(ga);mpz_clear(gr);
 }
}