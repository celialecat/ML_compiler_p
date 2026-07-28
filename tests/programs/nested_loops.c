/* Nested loops: tests loop interchange, LICM, and multi-level unrolling. */
#include <stdio.h>

int matrix_sum(int n) {
    int sum = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            sum += i * n + j;
        }
    }
    return sum;
}

int dot_product(const int *a, const int *b, int n) {
    int result = 0;
    for (int i = 0; i < n; i++) {
        result += a[i] * b[i];
    }
    return result;
}

int main(void) {
    printf("%d\n", matrix_sum(4));
    printf("%d\n", matrix_sum(10));
    printf("%d\n", matrix_sum(0));

    int a[] = {1, 2, 3, 4};
    int b[] = {5, 6, 7, 8};
    printf("%d\n", dot_product(a, b, 4));
    return 0;
}
