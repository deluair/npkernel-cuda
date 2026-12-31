#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { double carat, cut, color, price; } Row;
static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void regress(const Row *x, int n, double *out) {
    const double ordered[] = {1, .25, .125, .0625, .03125, .015625, .0078125};
    for (int i = 0; i < n; ++i) {
        double sw = 0, sy = 0;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            double z = (x[i].carat - x[j].carat) * 8;
            double a = x[i].cut == x[j].cut ? .75 : .0625;
            double w = a * ordered[(int)fabs(x[i].color - x[j].color)] * exp(-.5*z*z);
            sw += w;
            sy += w*x[j].price;
        }
        out[i] = sy/sw;
    }
}
int main(void) {
    int n = 0;
    Row *x = malloc(10000*sizeof(Row));
    double *out = malloc(10000*sizeof(double));
    if (!x || !out) return 1;
    while (n < 10000 && scanf("%lf%lf%lf%lf", &x[n].carat, &x[n].cut,
                              &x[n].color, &x[n].price) == 4) {
        if (!(x[n].color >= 0 && x[n].color <= 6)) return 1;
        ++n;
    }
    if (n != 10000) return 1;
    for (int run = 0; run < 8; ++run) {
        double start = seconds();
        regress(x, n, out);
        double elapsed = seconds() - start;
        if (run) printf("%.17g\n", elapsed);
        if (!isfinite(out[run])) return 1;
    }
    for (int i=0; i<n; ++i) printf("%.17g\n", out[i]);
    free(out);
    free(x);
    return 0;
}
