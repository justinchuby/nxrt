uint i = thread_position_in_grid.x;
if (i < COUNT) {
    uint byte = packed[i / 2];
    uint code = (i % 2 == 0) ? byte >> 4 : byte & 15;
    y[i] = WT(book[code] * scales[i / BLOCK]);
}
