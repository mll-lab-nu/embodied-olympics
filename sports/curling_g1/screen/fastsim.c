/* Exact C port of sports/curling_g1/curling.py Sheet._run's stepping loop (FCV1 ice + impulse collisions), from the
   validity pilot. Same operation order as the Python, no fast-math, no FMA contraction: bit-identical results
   (checked by hooks.py selftest(), which speedup() runs before using it). kd / kc scale the deceleration and the
   curl (1.0 = the official ice; a multiplication by 1.0 is exact). The stones enter as they are: the thrown one at
   its release state (curling_g1: Sheet.throw_from, at the release line); the loop has no notion of the hack.
   Screening only, never part of a task. */
#include <math.h>
#include <string.h>

#define DT 0.001
#define G 9.80665
#define R 0.145
#define MASS 19.96
#define RESTITUTION 1.0
#define FRICTION 0.2
#define HALF_W 2.375
#define BACK_Y 40.234
#define MAXS 24

static double accel(double v) { return -(0.00200985 / (v + 0.06385782) + 0.00626286) * G; }

int sim(int *n_io, int *ids, int *teams, double *x, double *y, double *vx, double *vy, double *w, double *a,
        double kd, double kc, double max_t, int *rem_ids, int *rem_reason, int *n_rem, int *collisions,
        unsigned char *touched /* MAXS*MAXS by id */) {
    const double INERTIA = 0.5 * MASS * R * R;
    const double curlc = 0.00820 * kc;
    int n = *n_io;
    long k = 0;
    int moving[MAXS * 4];
    int nm;
    for (;;) {
        nm = 0;
        for (int i = 0; i < n; i++) if (vx[i] != 0.0 || vy[i] != 0.0) moving[nm++] = i;
        if (nm == 0 || k * DT > max_t) break;
        /* velocities and spin */
        for (int q = 0; q < nm; q++) {
            int i = moving[q];
            double svx = vx[i], svy = vy[i], sw = w[i];
            double v = sqrt(svx * svx + svy * svy);
            if (v > 1e-12) {
                double nv = v + (accel(v) * kd) * DT;
                if (nv <= 0.0) {
                    vx[i] = 0.0; vy[i] = 0.0; w[i] = 0.0;
                } else {
                    double ex = svx / v, ey = svy / v;
                    double yaw = (fabs(sw) <= 1e-12 ? 0.0 : (sw > 0 ? 1.0 : -1.0) * curlc * pow(v, -0.8)) * DT;
                    double lon = nv * cos(yaw), tr = nv * sin(yaw);
                    vx[i] = lon * ex - tr * ey;
                    vy[i] = lon * ey + tr * ex;
                }
            }
            if (fabs(sw) > 1e-12) {
                double vm = (0.001 > v) ? 0.001 : v;
                double dw = 0.025 / vm * DT;
                w[i] = (fabs(sw) <= dw) ? 0.0 : sw - dw * (sw > 0 ? 1.0 : -1.0);
            }
        }
        for (int q = 0; q < nm; q++) {
            int i = moving[q];
            x[i] += vx[i] * DT;
            y[i] += vy[i] * DT;
            a[i] += w[i] * DT;
        }
        /* collisions (two passes) */
        for (int pass = 0; pass < 2; pass++) {
            int hit = 0;
            unsigned char done[MAXS];
            memset(done, 0, sizeof done);
            int snap[MAXS * 4];
            int ns = nm;
            memcpy(snap, moving, sizeof(int) * nm);
            for (int qa = 0; qa < ns; qa++) {
                int ia = snap[qa];
                done[ids[ia]] = 1;
                for (int ib = 0; ib < n; ib++) {
                    if (done[ids[ib]]) continue;
                    double dx = x[ib] - x[ia], dy = y[ib] - y[ia];
                    if (fabs(dx) >= 2 * R || fabs(dy) >= 2 * R) continue;
                    double d2 = dx * dx + dy * dy;
                    if (d2 >= 4 * R * R || d2 == 0.0) continue;
                    double d = sqrt(d2);
                    double nx = dx / d, ny = dy / d;
                    double tx = -ny, ty = nx;
                    double vax = vx[ia] - w[ia] * R * ny;
                    double vay = vy[ia] + w[ia] * R * nx;
                    double vbx = vx[ib] + w[ib] * R * ny;
                    double vby = vy[ib] - w[ib] * R * nx;
                    double rvx = vbx - vax, rvy = vby - vay;
                    double vn = rvx * nx + rvy * ny;
                    if (vn < 0.0) {
                        double jn = -(1.0 + RESTITUTION) * vn / (2.0 / MASS);
                        double vt = rvx * tx + rvy * ty;
                        double jt = -vt / (2.0 / MASS + 2.0 * R * R / INERTIA);
                        double lim = FRICTION * jn;
                        double mn = (jt < lim) ? jt : lim;          /* python min(lim, jt) */
                        jt = (mn > -lim) ? mn : -lim;                /* python max(-lim, mn) */
                        double jx = jn * nx + jt * tx, jy = jn * ny + jt * ty;
                        vx[ia] -= jx / MASS; vy[ia] -= jy / MASS;
                        vx[ib] += jx / MASS; vy[ib] += jy / MASS;
                        double torque = (-(R * nx * jy - R * ny * jx)) / INERTIA;
                        w[ia] += torque;
                        w[ib] += (-(R * nx * jy - R * ny * jx)) / INERTIA;
                        int lo = ids[ia] < ids[ib] ? ids[ia] : ids[ib];
                        int hi = ids[ia] < ids[ib] ? ids[ib] : ids[ia];
                        if (!touched[lo * MAXS + hi]) (*collisions)++;
                        touched[lo * MAXS + hi] = 1;
                        hit = 1;
                        int found = 0;
                        for (int q = 0; q < nm; q++) if (moving[q] == ia) { found = 1; break; }
                        if (!found) moving[nm++] = ia;
                        found = 0;
                        for (int q = 0; q < nm; q++) if (moving[q] == ib) { found = 1; break; }
                        if (!found) moving[nm++] = ib;
                    }
                    double pen = 2 * R - d;
                    if (pen > 1e-9) {
                        double c = 0.5 * pen;
                        x[ia] -= c * nx; y[ia] -= c * ny;
                        x[ib] += c * nx; y[ib] += c * ny;
                    }
                }
            }
            if (!hit) break;
        }
        /* out of play */
        int m = 0;
        for (int i = 0; i < n; i++) {
            int side = fabs(x[i]) + R >= HALF_W;
            if (side || y[i] - R > BACK_Y) {
                rem_ids[*n_rem] = ids[i]; rem_reason[*n_rem] = side ? 0 : 1; (*n_rem)++;
                continue;
            }
            ids[m] = ids[i]; teams[m] = teams[i]; x[m] = x[i]; y[m] = y[i]; vx[m] = vx[i]; vy[m] = vy[i];
            w[m] = w[i]; a[m] = a[i]; m++;
        }
        n = m;
        k++;
    }
    *n_io = n;
    return (int)k;
}
