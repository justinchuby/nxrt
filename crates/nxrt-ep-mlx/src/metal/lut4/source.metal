
uint tid = thread_index_in_threadgroup;
uint sg = tid / 32;
uint row0 = threadgroup_position_in_grid.y * 16;
uint col0 = threadgroup_position_in_grid.x * 16;
threadgroup float a[256];
threadgroup float b[256];
threadgroup float c[256];
metal::simdgroup_float8x8 acc = metal::make_filled_simdgroup_matrix<float,8>(0.0f);
metal::simdgroup_float8x8 correction = metal::make_filled_simdgroup_matrix<float,8>(0.0f);
for (uint kk=0; kk<K; kk+=16) {
    metal::simdgroup_float8x8 partial = metal::make_filled_simdgroup_matrix<float,8>(0.0f);
    for (uint i=tid; i<256; i+=128) {
        uint row=row0+i/16, inner=kk+i%16;
        a[i]=(row<M && inner<K) ? x[row*K+inner] : 0.0f;
        uint k=kk+i/16, col=col0+i%16;
        float value=0.0f;
        if (k<K && col<N) {
            uint flat=TRANSPOSE ? col*COLS+k : k*COLS+col;
            uint code=packed[flat/2];
            code=(flat%2==0) ? code>>4 : code&15;
            value=book[code]*scales[flat/BLOCK];
        }
        b[i]=value;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint offset=0; offset<16; offset+=8) {
        metal::simdgroup_float8x8 aa,bb;
        metal::simdgroup_load(aa,a+(sg/2)*128+offset,16);
        metal::simdgroup_load(bb,b+offset*16+(sg%2)*8,16);
        metal::simdgroup_multiply_accumulate(partial,aa,bb,partial);
    }
    for (uint lane=0; lane<2; ++lane) {
        float value=partial.thread_elements()[lane]-correction.thread_elements()[lane];
        float added=acc.thread_elements()[lane]+value;
        correction.thread_elements()[lane]=metal::isfinite(added)
            ? (added-acc.thread_elements()[lane])-value : 0.0f;
        acc.thread_elements()[lane]=added;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
metal::simdgroup_store(acc,c+(sg/2)*128+(sg%2)*8,16);
metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
for (uint i=tid; i<256; i+=128) {
    uint row=row0+i/16,col=col0+i%16;
    if (row<M && col<N) y[row*N+col]=c[i];
}
