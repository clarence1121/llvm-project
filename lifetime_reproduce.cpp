void consume(int* a);

void test(bool cond) {
    for (int i = 0; i < 2; i++) {
        int x, y;
        consume(cond ? &x : &y);
    }
}
