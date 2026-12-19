#include <cstdio>
#include <windows.h>
#include <x86intrin.h>
thread_local long long a[64];
__declspec(thread) long long b[64];
int main(){
 volatile long long sink=0;
 unsigned long long t0=__rdtsc(); for(int i=0;i<1000000;i++) sink+=a[i&63]; auto t1=__rdtsc();
 unsigned long long t2=__rdtsc(); for(int i=0;i<1000000;i++) sink+=b[i&63]; auto t3=__rdtsc();
 printf("tl=%llu dt=%llu sink=%lld\n",(t1-t0)/1000000,(t3-t2)/1000000,sink);
}
