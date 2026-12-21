
uint ki = thread_index_in_threadgroup;
uint subgroup = ki / 32u;
uint lane = ki % 32u;
uint tile = threadgroup_position_in_grid.x % (uint)NT;
uint bh = threadgroup_position_in_grid.x / (uint)NT;
const uint NS = (uint)((K < 32 ? 32 : K) / 32);
threadgroup float scratch[VALUE_COLUMNS*4*2];
threadgroup float sums[VALUE_COLUMNS*2];
threadgroup float gparts[4];
float carry[VALUE_COLUMNS];
for (uint j=0;j<VALUE_COLUMNS;++j) {
 uint vi=tile*(uint)VALUE_COLUMNS+j;
 carry[j]=(ki<(uint)K && vi<(uint)V)?c0[(bh*(uint)K+ki)*(uint)V+vi]:0.0f;
}
for (uint step=0;step<(uint)T;++step) {
 uint t=IN_REVERSE ? (uint)T-1u-step:step;
 uint o=OUT_REVERSE ? (uint)T-1u-step:step;
 uint tv=t*(uint)(B*H)+bh;
 uint ov=o*(uint)(B*H)+bh;
 float key=ki<(uint)K?k[tv*(uint)K+ki]:0.0f;
 float query=ki<(uint)K?q[tv*(uint)K+ki]:0.0f;
 float factor=precise::exp(g[tv]);
 float rate=beta[tv];
 float faded[VALUE_COLUMNS],total[VALUE_COLUMNS],dy[VALUE_COLUMNS];
 for (uint j=0;j<VALUE_COLUMNS;++j) {
  uint vi=tile*(uint)VALUE_COLUMNS+j;
  dy[j]=vi<(uint)V?gy[tv*(uint)V+vi]:0.0f;
  faded[j]=(ki<(uint)K && vi<(uint)V)?previous[(tv*(uint)K+ki)*(uint)V+vi]*factor:0.0f;
  total[j]=carry[j]+(query*SCALE)*dy[j];
  float a=simd_sum(faded[j]*key);
  float b=simd_sum(total[j]*key);
  if (lane==0) { scratch[j*8u+subgroup]=a;scratch[j*8u+4u+subgroup]=b; }
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if (ki<(uint)VALUE_COLUMNS) {
  float a=0.0f,b=0.0f;
  for(uint s=0;s<NS;++s) {a+=scratch[ki*8u+s];b+=scratch[ki*8u+4u+s];}
  sums[ki*2u]=a;sums[ki*2u+1u]=b;
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float dqv=0.0f,dkv=0.0f,dgv=0.0f,dbv=0.0f;
 for (uint j=0;j<VALUE_COLUMNS;++j) {
  uint vi=tile*(uint)VALUE_COLUMNS+j;
  float residual=(vi<(uint)V?v[tv*(uint)V+vi]:0.0f)-sums[j*2u];
  float product=sums[j*2u+1u];
  float dr=rate*product;
  float present=faded[j]+rate*(key*residual);
  dqv+=present*dy[j];
  dkv+=(total[j]*residual)*rate-faded[j]*dr;
  float dfaded=total[j]-key*dr;
  dgv+=dfaded*faded[j];
  dbv+=product*residual;
  carry[j]=factor*dfaded;
  if(ki==0 && vi<(uint)V) {dv[ov*(uint)V+vi]=dr;}
 }
 if(ki<(uint)K) {
  uint z=(ov*(uint)NT+tile)*(uint)K+ki;
  dq[z]=dqv*SCALE;dk[z]=dkv;
 }
 float gsum=simd_sum(dgv);
 if(lane==0) {gparts[subgroup]=gsum;}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(ki==0) {
  float sum=0.0f;for(uint s=0;s<NS;++s) {sum+=gparts[s];}
  dg[ov*(uint)NT+tile]=sum;db[ov*(uint)NT+tile]=dbv;
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
}
for(uint j=0;j<VALUE_COLUMNS;++j) {
 uint vi=tile*(uint)VALUE_COLUMNS+j;
 if(ki<(uint)K && vi<(uint)V) {cfinal[(bh*(uint)K+ki)*(uint)V+vi]=carry[j];}
}
