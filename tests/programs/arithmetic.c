/* Simple arithmetic: tests instcombine, constant folding, strength reduction. */
#include <stdio.h>

int compute(int a, int b) {
    int x = a * 2;        /* strength-reducible to a << 1 */
    int y = b + 0;        /* identity: b */
    int z = x + y;
    int w = z * 1;        /* identity: z */
    int v = w - w;        /* always 0 */
    return z + v;          /* = z = a*2 + b */
}

int main(void) {
    printf("%d\n", compute(3, 7));
    printf("%d\n", compute(0, 0));
    printf("%d\n", compute(-5, 10));
    printf("%d\n", compute(100, -200));
    return 0;
}
