/* ASCII Mandelbrot set with double precision floats. */
#include "env.h"

EXPORT("mandelbrot") int mandelbrot(int width, int height, int max_iter) {
    static const char shades[] = " .:-=+*#%@";
    int total = 0;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            double cr = -2.2 + 3.2 * x / width, ci = -1.2 + 2.4 * y / height;
            double zr = 0, zi = 0;
            int i = 0;
            while (i < max_iter && zr * zr + zi * zi <= 4.0) {
                double t = zr * zr - zi * zi + cr;
                zi = 2 * zr * zi + ci;
                zr = t;
                i++;
            }
            total += i;
            put_char(i == max_iter ? '@' : shades[i % 9]);
        }
        put_char('\n');
    }
    return total;
}

EXPORT("_start") void start(void) {
    int total = mandelbrot(72, 28, 200);
    print("total iterations: ");
    print_i32(total);
    put_char('\n');
}
