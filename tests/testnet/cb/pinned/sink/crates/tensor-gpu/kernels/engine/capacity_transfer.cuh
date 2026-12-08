#pragma once
// A tile has a finite table for its first u incoming free counts, where u
// is the number of potential adds, with an affine tail thereafter. For
// adjacent tiles the sum of the thresholds safely bounds the composed tail.
namespace tc::engine::capacity {
#if TC_CO_CAPACITY_WIDE
constexpr unsigned WIDTH=8192, LEVELS=9;
#else
constexpr unsigned WIDTH=4096, LEVELS=8;
#endif
constexpr unsigned TILE=16, TILES=WIDTH/TILE;
static_assert(TILES==(1u<<LEVELS));
enum : unsigned { ADD, TAKE, CANCEL };
enum Effect : unsigned { RETAINED, DROPPED, ABSENT, OTHER_OWNER, REMOVED };
struct Action { unsigned op, value, matches, owner; };
struct Bounds { unsigned cap; int delta; };
struct Tree {
  Bounds nodes[2*TILES];
  unsigned table[LEVELS+1][WIDTH+TILES], opening[2*TILES];
};

template<class Emit> __device__ inline unsigned replay(const Action* actions,unsigned n,unsigned t,
                                                        unsigned free,Emit emit,unsigned* terminal=nullptr) {
  unsigned active=0;
  const unsigned first=t*TILE, end=min(n,first+TILE);
  for(unsigned i=first;i<end;++i) {
    const Action a=actions[i];
    if (a.op==TAKE) { free+=a.value; continue; }
    if (a.op==ADD) {
      if (free) { active |= 1u<<(i-first); --free; emit(i,RETAINED); }
      else emit(i,DROPPED);
    } else if (!a.matches || !(active & (1u<<a.value))) emit(i,ABSENT);
    else if (!a.owner) emit(i,OTHER_OWNER);
    else { active &= ~(1u<<a.value); ++free; emit(i,REMOVED); }
  }
  if (terminal) *terminal=active;
  return free;
}
__device__ inline unsigned eval(const Tree& tree,unsigned level,unsigned t,unsigned f) {
  const unsigned width=TILE<<level;
  const auto b=tree.nodes[(TILES>>level)+t];
  return f<b.cap ? tree.table[level][t*(width+1)+f] : unsigned(int(f)+b.delta);
}
template<class Grid> __device__ void build(Tree& tree,const Action* actions,unsigned n,Grid g) {
  for(unsigned j=g.rank();j<TILES*(TILE+1);j+=g.size()) {
    const unsigned t=j/(TILE+1),free=j%(TILE+1);
    unsigned cap=0;
    for(unsigned i=t*TILE;i<min(n,(t+1)*TILE);++i) cap+=actions[i].op==ADD;
    if (free>cap) continue;
    const unsigned end=replay(actions,n,t,free,[](unsigned,Effect){});
    if (free==cap) tree.nodes[TILES+t]={cap,int(end)-int(cap)};
    else tree.table[0][j]=end;
  }
  g.sync();
  for(unsigned level=1;level<=LEVELS;++level) {
    const unsigned nodes=TILES>>level, width=TILE<<level;
    for(unsigned j=g.rank();j<nodes*(width+1);j+=g.size()) {
      const unsigned t=j/(width+1),free=j%(width+1),node=nodes+t;
      const auto l=tree.nodes[node*2],r=tree.nodes[node*2+1];
      const unsigned cap=l.cap+r.cap;
      if (!free) tree.nodes[node]={cap,l.delta+r.delta};
      if (free<cap) tree.table[level][j]=eval(tree,level-1,2*t+1,eval(tree,level-1,2*t,free));
    }
    g.sync();
  }
}
template<class Grid> __device__ void descend(Tree& tree,unsigned free,Grid g) {
  if (!g.rank()) tree.opening[1]=free;
  g.sync();
  for(unsigned count=1,level=LEVELS;count<TILES;count*=2,--level) {
    for(unsigned t=g.rank();t<count;t+=g.size()) {
      const unsigned node=count+t,f=tree.opening[node];
      tree.opening[node*2]=f;
      tree.opening[node*2+1]=eval(tree,level-1,2*t,f);
    }
    g.sync();
  }
}
}
