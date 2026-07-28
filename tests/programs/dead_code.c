/* Dead code and unreachable paths: tests DCE, ADCE, and simplifycfg. */
#include <stdio.h>

int with_dead_code(int x) {
    int a = x * 3;
    int b = x + 10;     /* dead: never used */
    int c = a + 1;
    int d = x * x;      /* dead: never used */

    if (x > 0) {
        return c;
    } else {
        return a;
    }

    /* Unreachable code below the returns. */
    return -1;
}

int constant_branch(int x) {
    int flag = 1;
    if (flag) {
        return x + 1;
    } else {
        return x - 1;  /* dead branch */
    }
}

int main(void) {
    printf("%d\n", with_dead_code(5));
    printf("%d\n", with_dead_code(-3));
    printf("%d\n", with_dead_code(0));
    printf("%d\n", constant_branch(42));
    return 0;
}
