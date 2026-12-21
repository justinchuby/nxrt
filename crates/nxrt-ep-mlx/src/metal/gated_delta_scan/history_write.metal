
 uint oi=OUT_REVERSE?(uint)T-1u-step:step;
 for(uint j=0;j<4;++j) {
  uint vi=tile*4u+j;
  if(ki<(uint)K && vi<(uint)V) {
   previous[((oi*(uint)(B*H)+bh)*(uint)K+ki)*(uint)V+vi]=carry[j];
  }
 }
