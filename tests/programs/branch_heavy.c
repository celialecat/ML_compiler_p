/* Branch-heavy code: tests simplifycfg, sccp, dead code elimination. */
#include <stdio.h>

int classify(int x) {
    int result;
    if (x > 100) {
        result = 3;
    } else if (x > 50) {
        result = 2;
    } else if (x > 0) {
        result = 1;
    } else {
        result = 0;
    }

    /* Dead branch (always false for valid inputs after the above). */
    if (0) {
        result = -1;
    }

    return result;
}

int main(void) {
    printf("%d\n", classify(150));
    printf("%d\n", classify(75));
    printf("%d\n", classify(25));
    printf("%d\n", classify(-10));
    printf("%d\n", classify(0));
    return 0;
}
