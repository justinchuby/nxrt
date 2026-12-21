
uint ki=thread_index_in_threadgroup;
uint lane=ki%32u, subgroup=ki/32u;
const uint NS=(uint)((K<32?32:K)/32);
uint tile=threadgroup_position_in_grid.x%(uint)NT;
uint bh=threadgroup_position_in_grid.x/(uint)NT;
threadgroup float partials[4*4];
float carry[4];
for(uint j=0;j<4;++j) {
 uint vi=tile*4u+j;
 carry[j]=(ki<(uint)K && vi<(uint)V)?initial[(bh*(uint)K+ki)*(uint)V+vi]:0.0f;
}
for(uint step=0;step<(uint)T;++step) {
 uint ti=IN_REVERSE?(uint)T-1u-step:step;
 uint tbh=ti*(uint)(B*H)+bh;
 HISTORY_WRITE
 float key=ki<(uint)K?keys[tbh*(uint)K+ki]:0.0f;
 float factor=ki<(uint)K?exp(decays[tbh*(uint)G+(G==1?0u:ki)]):1.0f;
 float faded[4];
 for(uint j=0;j<4;++j) {
  faded[j]=carry[j]*factor;
  float sum=simd_sum(key*faded[j]);
  if(lane==0) {partials[j*NS+subgroup]=sum;}
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float rate=betas[tbh];
 for(uint j=0;j<4;++j) {
  uint vi=tile*4u+j;
  float sum=0.0f;
  for(uint s=0;s<NS;++s) {sum+=partials[j*NS+s];}
  float residual=(vi<(uint)V?values[tbh*(uint)V+vi]:0.0f)-sum;
  carry[j]=faded[j]+rate*(key*residual);
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
}
for(uint j=0;j<4;++j) {
 uint vi=tile*4u+j;
 if(ki<(uint)K && vi<(uint)V) {final[(bh*(uint)K+ki)*(uint)V+vi]=carry[j];}
}
