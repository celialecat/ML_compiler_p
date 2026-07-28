/* Bitwise operations: tests instcombine patterns for bitwise simplification. */
#include <stdio.h>

int bitwise_opts(int a, int b) {
    int x = a & a;        /* identity: a */
    int y = b | 0;        /* identity: b */
    int z = x ^ 0;        /* identity: x = a */
    int w = z & (~z);     /* always 0 */
    int v = (a | b) & (a | b);  /* identity: a | b */
    return v + w;         /* = a | b */
}

int main(void) {
    printf("%d\n", bitwise_opts(0xFF, 0x0F));
    printf("%d\n", bitwise_opts(0, 0));
    printf("%d\n", bitwise_opts(-1, 42));
    printf("%d\n", bitwise_opts(1234, 5678));
    return 0;
}
