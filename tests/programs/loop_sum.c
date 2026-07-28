/* Loop with accumulator: tests loop optimizations, LICM, unrolling. */
#include <stdio.h>

int sum_array(const int *arr, int n) {
    int total = 0;
    for (int i = 0; i < n; i++) {
        total += arr[i];
    }
    return total;
}

int main(void) {
    int a[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    printf("%d\n", sum_array(a, 10));
    printf("%d\n", sum_array(a, 5));
    printf("%d\n", sum_array(a, 0));
    return 0;
}
