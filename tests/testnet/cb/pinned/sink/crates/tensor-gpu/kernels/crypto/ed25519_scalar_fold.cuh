#pragma once
#include <stdint.h>
// The Ed25519 order is 2^252 + c. Two folds replace 2^252 by -c.
namespace tc::crypto::ed25519::scalar_fold {
constexpr uint64_t radix=uint64_t(1)<<28, mask=radix-1;
__device__ __forceinline__ uint32_t correction(unsigned i) {
  constexpr uint32_t limbs[5]={217437165u,19280293u,127719000u,262007343u,5342u};
  return i<5 ? limbs[i] : 0;
}
__device__ __forceinline__ unsigned input_digit(const uint8_t* x,unsigned i) {
  const unsigned at=(28*i)/8,shift=(28*i)%8;
  unsigned value=x[at];
  if(at+1<64)value|=unsigned(x[at+1])<<8;
  if(at+2<64)value|=unsigned(x[at+2])<<16;
  if(at+3<64)value|=unsigned(x[at+3])<<24;
  return (value>>shift)&mask;
}
template<unsigned N> __device__ __forceinline__ void product(const uint32_t* in,uint32_t* out) {
  uint64_t carry=0;
#pragma unroll
  for(unsigned i=0;i<N+4;++i) {
    uint64_t sum=carry;
#pragma unroll
    for(unsigned j=0;j<5;++j)
      if(j<=i && i-j<N)sum+=uint64_t(in[i-j])*correction(j);
    out[i]=sum&mask;carry=sum>>28;
  }
  out[N+4]=uint32_t(carry);
}
__device__ __forceinline__ void reduce(uint8_t* x) {
  uint32_t high[10],p[15],q[10],r[9];
#pragma unroll
  for(unsigned i=0;i<10;++i)high[i]=input_digit(x,i+9);
  product<10>(high,p);
  product<5>(p+9,q);
  int64_t carry=0;
#pragma unroll
  for(unsigned i=0;i<9;++i) {
    const int64_t value=carry+int64_t(input_digit(x,i))-p[i]+q[i]-int64_t(q[9])*correction(i);
    r[i]=uint32_t(value)&mask;carry=value>>28;
  }
  int top=int(carry);
#pragma unroll
  for(unsigned n=0;n<2;++n) {
    const bool negative=top<0;
    uint32_t c=0;
#pragma unroll
    for(unsigned i=0;i<9;++i) {
      const uint32_t v=r[i]+(negative ? correction(i) : 0)+c;
      r[i]=v&mask;c=v>>28;
    }
    top+=int(negative)+int(c);
  }
  bool ge=true;
#pragma unroll
  for(unsigned i=0;i<9;++i)if(r[i]!=correction(i))ge=r[i]>correction(i);
  const bool subtract=top>1 || (top==1 && ge);
  int borrow=0;
#pragma unroll
  for(unsigned i=0;i<9;++i){
    const int v=int(r[i])-(subtract?int(correction(i)):0)+borrow;
    r[i]=uint32_t(v)&mask;borrow=v>>28;
  }
  top-=int(subtract);top+=borrow;
#pragma unroll
  for(unsigned i=0;i<32;++i){
    const unsigned bit=8*i,j=bit/28,shift=bit%28;
    unsigned v=r[j]>>shift;
    if(shift>20)v|=(j+1<9?r[j+1]:unsigned(top))<<(28-shift);
    x[i]=uint8_t(v);
  }
#pragma unroll
  for(unsigned i=32;i<64;++i)x[i]=0;
}
} // namespace tc::crypto::ed25519::scalar_fold
