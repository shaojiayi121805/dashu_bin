#include <windows.h>
#include "dashu.h"
#include <gmp.h>
#include <bits/stdc++.h>
using namespace gjbin;
using Clk=std::chrono::steady_clock;
static double us(Clk::time_point a,Clk::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();}
template<class F> double bulk(F f,int it,int reps){double best=1e30;for(int k=0;k<reps;k++){auto t0=Clk::now();for(int i=0;i<it;i++)f();auto t1=Clk::now();double d=us(t0,t1)/it;if(d<best)best=d;}return best;}
static std::mt19937_64 rg(20261219);
static std::string rnd(size_t n){std::string s(n,'0');s[0]=char('1'+rg()%9);for(size_t i=1;i<n;i++)s[i]=char('0'+rg()%10);return s;}
int main(){SetThreadAffinityMask(GetCurrentThread(),1);
 { std::string sa=rnd(20000), sb=rnd(10000); BigInt A(sa),B(sb);
   mpz_t ga,gb,gr; mpz_init_set_str(ga,sa.c_str(),10); mpz_init_set_str(gb,sb.c_str(),10); mpz_init(gr);
   double bo[6],bg[6];
   for(int op=0;op<6;op++){
     double ao=1e30,ag=1e30;
     for(int k=0;k<5;k++){
       double o,g;
       if(op==0){ o=bulk([&]{BigInt r=add(A,B);(void)r;},200,3); g=bulk([&]{mpz_add(gr,ga,gb);},200,3); }
       else if(op==1){ o=bulk([&]{BigInt r=sub(A,B);(void)r;},200,3); g=bulk([&]{mpz_sub(gr,ga,gb);},200,3); }
       else if(op==2){ o=bulk([&]{BigInt r=mul(A,B);(void)r;},50,3); g=bulk([&]{mpz_mul(gr,ga,gb);},50,3); }
       else if(op==3){ o=bulk([&]{BigInt r=div(A,B);(void)r;},100,3); g=bulk([&]{mpz_tdiv_q(gr,ga,gb);},100,3); }
       else if(op==4){ o=bulk([&]{BigInt r=mod(A,B);(void)r;},100,3); g=bulk([&]{mpz_tdiv_r(gr,ga,gb);},100,3); }
       else { o=bulk([&]{BigInt r=Isqrt(A);(void)r;},20,3); g=bulk([&]{mpz_sqrt(gr,ga);},20,3); }
       if(o<ao)ao=o; if(g<ag)ag=g;
     }
     bo[op]=ao; bg[op]=ag;
   }
   const char* nm[6]={"add","sub","mul","div","mod","isqrt"};
   for(int op=0;op<6;op++) printf("%-5s ours %.3f us GMP %.3f us ratio %.3f\n",nm[op],bo[op],bg[op],bo[op]/bg[op]);
   mpz_clear(ga);mpz_clear(gb);mpz_clear(gr);
 }
 { std::string sa=rnd(10000); BigInt A(sa); mpz_t ga,gr; mpz_init_set_str(ga,sa.c_str(),10); mpz_init(gr);
   double ao=1e30,ag=1e30; for(int k=0;k<5;k++){double o=bulk([&]{BigInt r=Isqrt(A);(void)r;},30,3);double g=bulk([&]{mpz_sqrt(gr,ga);},30,3);if(o<ao)ao=o;if(g<ag)ag=g;}
   printf("isqrt D=10000 ours %.3f us GMP %.3f us ratio %.3f\n",ao,ag,ao/ag);
   mpz_clear(ga);mpz_clear(gr);
 }
}
