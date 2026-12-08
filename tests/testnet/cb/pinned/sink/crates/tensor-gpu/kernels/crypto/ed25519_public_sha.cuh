#pragma once
namespace tc::crypto::ed25519::public_sha {
namespace e=::tc::crypto::ed25519;
using Word=e::u64;
__device__ __forceinline__ Word input_word(const uint8_t* sig,const uint8_t* key,const uint8_t* msg,
                                          unsigned length,unsigned pos,unsigned padded) {
  if (pos<32)return e::dl64(sig+pos);
  if (pos<64)return e::dl64(key+pos-32);
  const unsigned end=64+length;
  if (pos+8<=end)return e::dl64(msg+pos-64);
  if (pos==padded-8)return Word(end)*8;
  if (pos>end)return 0;
  Word w=0;
#pragma unroll
  for(unsigned j=0;j<8;++j){
    const unsigned i=pos+j;
    const uint8_t b=i<end?msg[i-64]:i==end?128:0;
    w=(w<<8)|b;
  }
  return w;
}
__device__ __forceinline__ void step(Word a,Word b,Word c,Word& d,Word e0,Word f,Word g,Word& h,Word input) {
  const Word t=h+e::Sigma1(e0)+e::Ch(e0,f,g)+input;
  d+=t;h=t+e::Sigma0(a)+e::Maj(a,b,c);
}
__device__ __noinline__ void digest(const uint8_t* sig,const uint8_t* key,const uint8_t* msg,unsigned length,uint8_t* out) {
  const unsigned padded=((64+length+17+127)/128)*128;
  Word state[8];
#pragma unroll
  for(unsigned i=0;i<8;++i)state[i]=e::dl64(e::iv+8*i);
  for(unsigned block=0;block<padded;block+=128){
    Word a[8],w[16];
#pragma unroll
    for(unsigned j=0;j<8;++j)a[j]=state[j];
#pragma unroll
    for(unsigned j=0;j<16;++j)w[j]=input_word(sig,key,msg,length,block+8*j,padded);
#pragma unroll 1
    for(unsigned group=0;group<5;++group){
#pragma unroll
      for(unsigned j=0;j<16;++j){
        if(group)w[j]+=w[(j+9)%16]+e::sigma0(w[(j+1)%16])+e::sigma1(w[(j+14)%16]);
        step(a[(8-j)%8],a[(9-j)%8],a[(10-j)%8],a[(11-j)%8],
             a[(12-j)%8],a[(13-j)%8],a[(14-j)%8],a[(15-j)%8],e::K[16*group+j]+w[j]);
      }
    }
#pragma unroll
    for(unsigned i=0;i<8;++i)state[i]+=a[i];
  }
#pragma unroll
  for(unsigned i=0;i<8;++i)e::ts64(out+8*i,state[i]);
}
}
