#include <windows.h>
#include "dashu.h"
#include <cstdio>
#include <random>
using namespace gjbin;
int main(){SetThreadAffinityMask(GetCurrentThread(),1); std::mt19937_64 rg(1); size_t na=130,nb=131; GjVec A(na),B(nb),R(na+nb); for(auto&x:A)x=rg(); for(auto&x:B)x=rg();
 printf("before\n"); fflush(stdout); for(int i=0;i<200;i++) gjmul::mulKara(A.data(),na,B.data(),nb,R.data()); printf("after\n");}
