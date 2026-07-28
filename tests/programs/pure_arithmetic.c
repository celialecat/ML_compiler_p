/* Pure arithmetic function for translation validation (no I/O, no memory). */
#include <stdio.h>

int optimize_me(int a, int b) {
    int x = a + b;
    int y = a - b;
    int z = x * y;       /* = (a+b)(a-b) = a^2 - b^2 */
    int w = z + b * b;   /* = a^2 */
    return w;
}

int main(void) {
    printf("%d\n", optimize_me(5, 3));
    printf("%d\n", optimize_me(0, 0));
    printf("%d\n", optimize_me(10, -2));
    return 0;
}
