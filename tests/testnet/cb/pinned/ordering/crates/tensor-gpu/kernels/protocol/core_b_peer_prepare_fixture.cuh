// Only the ordinary owner of a validator's protocol pump updates this state.
namespace peer_prepare {
constexpr unsigned COPY_KIND=0x70503233u;
__device__ unsigned enabled;
struct Slot {term_wire::VoteFrame vote;unsigned ordinal;};
__device__ Slot shares[2];
__device__ ProofJob candidate;
__device__ TermVerifyBlock<N> signature_scratch;
__device__ unsigned dirty,retry_on_seen,picked;
__device__ unsigned long long emitted,received,skipped,attempts,invalid,advanced,unequal;
__device__ RangeArray<uint64_t> local_at;
TC_FN bool active(){return enabled && (live.who==2 || live.who==3);}
TC_FN void keep(const term_wire::VoteFrame& v){
 const unsigned k=height(v.header.target);
 if(v.signer<2 || v.signer>3 || v.header.phase!=TERM_PREPARE || !k || k>live.count || k<=live.verified_prepare)return;
 auto& slot=shares[v.signer-2];
 if(k<slot.ordinal)return;
 if(k==slot.ordinal && term_same_anchor(v.header.target,slot.vote.header.target) && equal(v.signature,slot.vote.signature,64))return;
 slot.vote=v;slot.ordinal=k;dirty=1;
}
TC_FN bool receive_copy(unsigned origin,const uint8_t* raw,unsigned length){
 if(!active())return true;
 if(origin!=(live.who^1u) || length!=term_wire::HEADER_BYTES+4+64 || length>transport::FRAGMENT_BYTES){++skipped;return true;}
 // Restore only the outer transport type in private storage. The bytes signed
 // by the voter, including committee, phase and endpoint, are unchanged.
 uint8_t frame[term_wire::HEADER_BYTES+4+64];
 for(unsigned i=0;i<length;++i)frame[i]=raw[i];
 auth::write32(frame+52,term_wire::VOTE);
 term_wire::VoteFrame v;
 if(!term_wire::decode_vote(frame,length,origin,members,MARKET,v) || v.header.phase!=TERM_PREPARE ||
    !(members.hot_purposes[origin]&HOT_VOTES)){++skipped;return true;}
 ++received;keep(v);return true;
}
TC_FN void send_copy(const term_wire::VoteFrame& v,unsigned length){
 if(!active())return;
 keep(v);
 // Keep headroom for the ordinary control outbox. The original leader copy
 // was already enqueued and its normal sent timestamp tagged.
 if(live.tx_tail-live.tx_head+2>=OUTBOX){++skipped;return;}
 uint8_t* raw=endpoints[live.who].packet;
 auth::write32(raw+52,COPY_KIND);
 if(packet(1u<<(live.who^1u),length))++emitted;else ++skipped;
 auth::write32(raw+52,term_wire::VOTE);
}
TC_FN void choose(){
 picked=0;
 if(live.q_tail!=live.q_head || (!dirty && retry_on_seen==live.seen))return;
 retry_on_seen=live.seen;dirty=0;
 const auto& a=shares[0];const auto& b=shares[1];
 const unsigned target=min(a.ordinal,b.ordinal),end=max(a.ordinal,b.ordinal);
 if(!target || target<=live.verified_prepare || end>live.seen || end>live.count || end-target>TERM_PROOF_RANGES)return;
 if(height(a.vote.header.target)!=a.ordinal || height(b.vote.header.target)!=b.ordinal)return;
 if(!term_quorum(members,(uint64_t(1)<<2)|(uint64_t(1)<<3)))return;
 auto& p=candidate.proof;p.header={TERM_PREPARE,live.anchors[target]};
 p.certificate={};auto& cert=p.certificate;cert.count=end-target;cert.votes.signers=12;
 for(unsigned i=0;i<cert.count;++i)cert.path[i]=live.ranges[target+i];
 for(unsigned v=2;v<=3;++v){const auto& s=shares[v-2];cert.signed_index[v]=s.ordinal-target;
   for(unsigned j=0;j<64;++j)cert.votes.signatures[v][j]=s.vote.signature[j];}
 picked=target;++attempts;
}
}
