// xmx_suite: one-shot diagnostic for wrong matrix-engine (XMX/DPAS) results, independent of oneDNN.
// Context: oneDNN issue #6440 (wrong f16 matmul results, output columns with column % 16 == 10, on an
// Arc Pro B65). Every test computes an 8 x 16 tile per sub-group and compares it with a host reference.
// Results are counted per output lane (column of the tile), per tile row, and per hardware thread id.
//
// Tests (see Readme_xmx_suite.md for what each one rules in or out):
//   A f16_int      f16 DPAS, small integers (exact)
//   B f16_pow2     f16 DPAS, +-2^e values with different exponents (exact)
//   C f16_rand     f16 DPAS, random full-mantissa values (tolerance 1e-4 relative)
//   D bf16_int     bf16 DPAS, small integers (exact)
//   E f16_mem      f16 DPAS, operands read from global memory with block reads, result stored as f16
//   F f16_slm      f16 DPAS, operands pass through shared local memory and a barrier
//   G alu_f32      the same tile computed with plain f32 fma on the ALUs (no XMX)
//   H shuffle      cross-lane data movement (sub-group shuffle and shuffle_xor)
//   I occupancy    test A with work-group sizes 16..512 (more or fewer sub-groups per compute unit)
//   J stress       optional (--stress SECONDS): test A repeated for a time, errors per second
//
// Build: g++ -O2 -std=c++17 xmx_suite.cpp -o xmx_suite -I<dir containing CL/cl.h> -lOpenCL
// Run:   ./xmx_suite [--device P:D] [--quick] [--stress SECONDS] [--inject LANE] [--out FILE]
//        ./xmx_suite --list
// Exit code: 0 all correct, 1 wrong values found, 2 setup error.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

static const char *kSrc = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
uint __attribute__((overloadable)) intel_get_hw_thread_id(void);
#define SGSZ 16
#define SGID (get_group_id(0) * (get_local_size(0) / SGSZ) + get_sub_group_id())
static inline uint hashu(uint x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
static inline float val(uint x) {
    uint u = hashu(x);
#if KIND == 0
    return (float)((int)(u % 9u) - 4);                                    // integers in [-4, 4]
#elif KIND == 1
    return ((u >> 8) & 1u ? -1.0f : 1.0f) * ldexp(1.0f, (int)(u % 9u) - 4); // +-2^e, e in [-4, 4]
#else
    return ((u >> 8) & 1u ? -1.0f : 1.0f) * (1.0f + (float)((u >> 12) % 1024u) / 1024.0f)
            * ldexp(1.0f, (int)((u >> 4) % 5u) - 2);                      // full 10-bit mantissa
#endif
}
static inline ushort cvt(float f) {
#if BF
    return (ushort)(as_uint(f) >> 16);
#else
    return as_ushort((half)f);
#endif
}
static inline uint packp(float lo, float hi) { return (uint)cvt(lo) | ((uint)cvt(hi) << 16); }
static inline float8 mad16(short8 a, int8 b, float8 c) {
#if BF
    return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
#else
    return intel_sub_group_f16_f16_matrix_mad_k16(a, b, c);
#endif
}
// operand data: A[m][k] = val(pattern*977 + m*31 + k*7), B[k][n] = val(pattern*1237 + 11 + n*13 + k*5)
static inline float eA(uint p, uint m, uint k) { return val(p * 977u + m * 31u + k * 7u); }
static inline float eB(uint p, uint k, uint n) { return val(p * 1237u + 11u + n * 13u + k * 5u); }
static inline short8 build_a(uint p, uint lane) {   // lane l holds column k = l of A
    short t[8];
    for (int j = 0; j < 8; j++) t[j] = (short)cvt(eA(p, j, lane));
    return vload8(0, t);
}
static inline int8 build_b(uint p, uint lane) {     // lane n holds column n of B, K pairs packed
    int t[8];
    for (int i = 0; i < 8; i++) t[i] = (int)packp(eB(p, 2 * i, lane), eB(p, 2 * i + 1, lane));
    return (int8)(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
}
static inline void put_tile(__global float *out, uint sg, float8 c) {
    float t[8]; vstore8(c, 0, t);
    uint lane = get_sub_group_local_id();
    for (int j = 0; j < 8; j++) out[((size_t)sg * 8 + j) * SGSZ + lane] = t[j];
}
#define RECORD(hw) if (get_sub_group_local_id() == 0) hw[SGID] = intel_get_hw_thread_id();

__attribute__((intel_reqd_sub_group_size(SGSZ)))
__kernel void k_dpas(__global float *out, __global uint *hw, uint p, uint reps) {
    uint lane = get_sub_group_local_id();
    short8 a = build_a(p, lane); int8 b = build_b(p, lane);
    float8 c = (float8)(0.0f);
    for (uint r = 0; r < reps; r++) c = mad16(a, b, c);
    put_tile(out, SGID, c); RECORD(hw)
}
__attribute__((intel_reqd_sub_group_size(SGSZ)))
__kernel void k_alu(__global float *out, __global uint *hw, uint p, uint reps) {
    uint lane = get_sub_group_local_id();
    float t[8];
    for (int j = 0; j < 8; j++) {
        float acc = 0.0f;
        for (int k = 0; k < 16; k++) acc = fma(eA(p, j, k), eB(p, k, lane), acc);
        t[j] = acc * (float)reps;
    }
    put_tile(out, SGID, vload8(0, t)); RECORD(hw)
}
__attribute__((intel_reqd_sub_group_size(SGSZ)))
__kernel void k_mem(__global ushort *outh, __global uint *hw, __global const ushort *gA, __global const uint *gB) {
    uint lane = get_sub_group_local_id(); uint sg = SGID;
    short8 a = as_short8(intel_sub_group_block_read_us8(gA + (size_t)sg * 128));
    int8 b = as_int8(intel_sub_group_block_read8(gB + (size_t)sg * 128));
    float8 c = mad16(a, b, (float8)(0.0f));
    float t[8]; vstore8(c, 0, t);
    for (int j = 0; j < 8; j++) outh[((size_t)sg * 8 + j) * SGSZ + lane] = as_ushort((half)t[j]);
    RECORD(hw)
}
__attribute__((intel_reqd_sub_group_size(SGSZ)))
__kernel void k_slm(__global float *out, __global uint *hw, uint p, uint reps, __local uint *slm) {
    uint lane = get_sub_group_local_id(); uint lid = get_local_id(0); uint ls = get_local_size(0);
    short8 a = build_a(p, lane); int8 b = build_b(p, lane);
    uint slot = (lid * 5u + 1u) % ls;
    uint ai[4]; ai[0] = (ushort)a.s0 | ((uint)(ushort)a.s1 << 16); ai[1] = (ushort)a.s2 | ((uint)(ushort)a.s3 << 16);
    ai[2] = (ushort)a.s4 | ((uint)(ushort)a.s5 << 16); ai[3] = (ushort)a.s6 | ((uint)(ushort)a.s7 << 16);
    for (int i = 0; i < 4; i++) slm[slot * 12 + i] = ai[i];
    slm[slot * 12 + 4] = b.s0; slm[slot * 12 + 5] = b.s1; slm[slot * 12 + 6] = b.s2; slm[slot * 12 + 7] = b.s3;
    slm[slot * 12 + 8] = b.s4; slm[slot * 12 + 9] = b.s5; slm[slot * 12 + 10] = b.s6; slm[slot * 12 + 11] = b.s7;
    barrier(CLK_LOCAL_MEM_FENCE);
    uint w[12]; for (int i = 0; i < 12; i++) w[i] = slm[slot * 12 + i];
    short8 a2 = (short8)((short)w[0], (short)(w[0] >> 16), (short)w[1], (short)(w[1] >> 16), (short)w[2], (short)(w[2] >> 16), (short)w[3], (short)(w[3] >> 16));
    int8 b2 = (int8)((int)w[4], (int)w[5], (int)w[6], (int)w[7], (int)w[8], (int)w[9], (int)w[10], (int)w[11]);
    float8 c = (float8)(0.0f);
    for (uint r = 0; r < reps; r++) c = mad16(a2, b2, c);
    put_tile(out, SGID, c); RECORD(hw)
}
__attribute__((intel_reqd_sub_group_size(SGSZ)))
__kernel void k_shuf(__global float *out, __global uint *hw, uint p) {
    uint lane = get_sub_group_local_id();
    float x = val(p * 53u + lane * 11u);
    float t[8];
    for (int j = 0; j < 4; j++) t[j] = intel_sub_group_shuffle(x, (lane + 3u * j + 1u) % SGSZ);
    for (int j = 4; j < 8; j++) t[j] = intel_sub_group_shuffle_xor(x, (2u * j + 1u) & 15u);
    put_tile(out, SGID, vload8(0, t)); RECORD(hw)
}
)CLC";

// ---- host side: the same data functions as in the kernel ----
static uint32_t hashu(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
static double val(int kind, uint32_t x) {
    uint32_t u = hashu(x);
    if (kind == 0) return (double)((int)(u % 9u) - 4);
    if (kind == 1) return (((u >> 8) & 1u) ? -1.0 : 1.0) * std::ldexp(1.0, (int)(u % 9u) - 4);
    return (((u >> 8) & 1u) ? -1.0 : 1.0) * (1.0 + (double)((u >> 12) % 1024u) / 1024.0) * std::ldexp(1.0, (int)((u >> 4) % 5u) - 2);
}
static double eA(int kind, uint32_t p, uint32_t m, uint32_t k) { return val(kind, p * 977u + m * 31u + k * 7u); }
static double eB(int kind, uint32_t p, uint32_t k, uint32_t n) { return val(kind, p * 1237u + 11u + n * 13u + k * 5u); }
static uint16_t cvt16(double v, bool bf) {
    if (bf) { float f = (float)v; uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
    _Float16 h = (_Float16)v; uint16_t u; std::memcpy(&u, &h, 2); return u;
}
static float half2f(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float)h; }

struct Stats {
    size_t total = 0, bad = 0, nonfinite = 0;
    size_t lane[16] = {}, row[8] = {};
    std::map<uint32_t, size_t> hw_bad;
    std::set<uint32_t> hw_seen;
    std::map<size_t, size_t> sg_bad;
};

#define CK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { fprintf(stderr, "OpenCL error %d at line %d: %s\n", e_, __LINE__, #x); exit(2); } } while (0)

struct Env {
    cl_context ctx; cl_command_queue q; cl_device_id dev;
    size_t nsg = 4096; int npat = 20; int inject = -1;
    FILE *rep = nullptr;
};
static void say(Env &E, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void say(Env &E, const char *fmt, ...) {
    char buf[4096]; va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    fputs(buf, stdout); if (E.rep) fputs(buf, E.rep);
}

static cl_program build(Env &E, int kind, int bf) {
    cl_int err;
    cl_program p = clCreateProgramWithSource(E.ctx, 1, &kSrc, nullptr, &err); CK(err);
    std::string o = "-cl-std=CL2.0 -DKIND=" + std::to_string(kind) + " -DBF=" + std::to_string(bf);
    if (clBuildProgram(p, 1, &E.dev, o.c_str(), nullptr, nullptr) != CL_SUCCESS) {
        size_t n = 0; clGetProgramBuildInfo(p, E.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, 0); clGetProgramBuildInfo(p, E.dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
        fprintf(stderr, "build failed (kind %d, bf %d):\n%s\n", kind, bf, log.c_str()); exit(2);
    }
    return p;
}

enum TestKind { T_DPAS, T_ALU, T_MEM, T_SLM, T_SHUF };

// Runs one test; fills st. tol_rel > 0 means compare with a relative tolerance on sum|a*b|.
static void run_test(Env &E, Stats &st, cl_program prog, TestKind tk, int kind, bool bf, size_t ls,
        unsigned reps, double tol_rel, int npat, size_t nsg) {
    cl_int err;
    const char *kn = tk == T_DPAS ? "k_dpas" : tk == T_ALU ? "k_alu" : tk == T_MEM ? "k_mem" : tk == T_SLM ? "k_slm" : "k_shuf";
    cl_kernel k = clCreateKernel(prog, kn, &err); CK(err);
    size_t maxwg = 0; clGetKernelWorkGroupInfo(k, E.dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof maxwg, &maxwg, nullptr);
    if (ls > maxwg) { say(E, "    (work-group size %zu not supported, max %zu: skipped)\n", ls, maxwg); clReleaseKernel(k); return; }
    nsg = (nsg / (ls / 16)) * (ls / 16); if (nsg == 0) nsg = ls / 16;
    size_t outn = nsg * 8 * 16;
    cl_mem bout = clCreateBuffer(E.ctx, CL_MEM_READ_WRITE, outn * (tk == T_MEM ? 2 : 4), nullptr, &err); CK(err);
    cl_mem bhw = clCreateBuffer(E.ctx, CL_MEM_READ_WRITE, nsg * 4, nullptr, &err); CK(err);
    cl_mem bA = nullptr, bB = nullptr;
    if (tk == T_MEM) {
        bA = clCreateBuffer(E.ctx, CL_MEM_READ_ONLY, nsg * 128 * 2, nullptr, &err); CK(err);
        bB = clCreateBuffer(E.ctx, CL_MEM_READ_ONLY, nsg * 128 * 4, nullptr, &err); CK(err);
    }
    std::vector<float> outf(outn); std::vector<uint16_t> outh(tk == T_MEM ? outn : 0); std::vector<uint32_t> hw(nsg);
    for (int pat = 0; pat < npat; pat++) {
        uint32_t p = (uint32_t)pat;
        double expd[8][16], absum[8][16];
        for (int j = 0; j < 8; j++)
            for (int n = 0; n < 16; n++) {
                double s = 0, sa = 0;
                if (tk == T_SHUF) {
                    int src = j < 4 ? (n + 3 * j + 1) % 16 : (n ^ ((2 * j + 1) & 15));
                    s = val(kind, p * 53u + (uint32_t)src * 11u);
                } else {
                    for (int kk = 0; kk < 16; kk++) {
                        double a = eA(kind, p, j, kk), b = eB(kind, p, kk, n);
                        if (bf || tk == T_MEM) { /* inputs are exact in the 16-bit format by construction */ }
                        s += a * b; sa += std::fabs(a * b);
                    }
                    if (tk != T_MEM) { s *= reps; sa *= reps; }
                }
                expd[j][n] = s; absum[j][n] = sa;
            }
        if (tk == T_MEM) {
            std::vector<uint16_t> hA(nsg * 128); std::vector<uint32_t> hB(nsg * 128);
            for (size_t s = 0; s < nsg; s++) {
                for (int j = 0; j < 8; j++) for (int l = 0; l < 16; l++) hA[s * 128 + j * 16 + l] = cvt16(eA(kind, p, j, l), bf);
                for (int i = 0; i < 8; i++) for (int n = 0; n < 16; n++)
                    hB[s * 128 + i * 16 + n] = (uint32_t)cvt16(eB(kind, p, 2 * i, n), bf) | ((uint32_t)cvt16(eB(kind, p, 2 * i + 1, n), bf) << 16);
            }
            CK(clEnqueueWriteBuffer(E.q, bA, CL_TRUE, 0, hA.size() * 2, hA.data(), 0, nullptr, nullptr));
            CK(clEnqueueWriteBuffer(E.q, bB, CL_TRUE, 0, hB.size() * 4, hB.data(), 0, nullptr, nullptr));
        }
        cl_uint pu = p, ru = reps; int ai = 0;
        CK(clSetKernelArg(k, ai++, sizeof(cl_mem), &bout)); CK(clSetKernelArg(k, ai++, sizeof(cl_mem), &bhw));
        if (tk == T_MEM) { CK(clSetKernelArg(k, ai++, sizeof(cl_mem), &bA)); CK(clSetKernelArg(k, ai++, sizeof(cl_mem), &bB)); }
        else {
            CK(clSetKernelArg(k, ai++, sizeof pu, &pu));
            if (tk != T_SHUF) CK(clSetKernelArg(k, ai++, sizeof ru, &ru));
            if (tk == T_SLM) CK(clSetKernelArg(k, ai++, ls * 12 * 4, nullptr));
        }
        size_t gws = nsg * 16;
        CK(clEnqueueNDRangeKernel(E.q, k, 1, nullptr, &gws, &ls, 0, nullptr, nullptr));
        if (tk == T_MEM) CK(clEnqueueReadBuffer(E.q, bout, CL_TRUE, 0, outn * 2, outh.data(), 0, nullptr, nullptr));
        else CK(clEnqueueReadBuffer(E.q, bout, CL_TRUE, 0, outn * 4, outf.data(), 0, nullptr, nullptr));
        CK(clEnqueueReadBuffer(E.q, bhw, CL_TRUE, 0, nsg * 4, hw.data(), 0, nullptr, nullptr));
        for (size_t s = 0; s < nsg; s++) {
            st.hw_seen.insert(hw[s]);
            for (int j = 0; j < 8; j++)
                for (int n = 0; n < 16; n++) {
                    float got = tk == T_MEM ? half2f(outh[(s * 8 + j) * 16 + n]) : outf[(s * 8 + j) * 16 + n];
                    if (n == E.inject) got += 1.0f;
                    double e = expd[j][n];
                    st.total++;
                    bool wrong;
                    if (tol_rel > 0) wrong = !(std::fabs((double)got - e) <= tol_rel * absum[j][n] + 1e-30);
                    else wrong = !((double)got == e);
                    if (wrong) {
                        st.bad++; st.lane[n]++; st.row[j]++; st.hw_bad[hw[s]]++; st.sg_bad[s]++;
                        if (!std::isfinite(got) || std::fabs(got) > 1e30f) st.nonfinite++;
                    }
                }
        }
    }
    clReleaseMemObject(bout); clReleaseMemObject(bhw); if (bA) clReleaseMemObject(bA); if (bB) clReleaseMemObject(bB);
    clReleaseKernel(k);
}

static void print_stats(Env &E, const char *label, const Stats &st) {
    say(E, "  %-34s values %-9zu wrong %-8zu non-finite %-6zu", label, st.total, st.bad, st.nonfinite);
    say(E, " | hw threads seen %zu", st.hw_seen.size());
    if (st.bad) {
        say(E, "\n      wrong per lane:");
        for (int n = 0; n < 16; n++) if (st.lane[n]) say(E, " %d:%zu", n, st.lane[n]);
        say(E, "\n      wrong per tile row:");
        for (int j = 0; j < 8; j++) if (st.row[j]) say(E, " %d:%zu", j, st.row[j]);
        std::vector<std::pair<size_t, uint32_t>> top;
        for (auto &kv : st.hw_bad) top.push_back({kv.second, kv.first});
        std::sort(top.rbegin(), top.rend());
        say(E, "\n      hw thread ids with wrong values: %zu; most affected:", st.hw_bad.size());
        for (size_t i = 0; i < top.size() && i < 8; i++) say(E, " 0x%x(x%zu)", top[i].second, top[i].first);
    }
    say(E, "\n");
}

int main(int argc, char **argv) {
    Env E; int pi = 0, di = 0; bool quick = false, list = false; double stress = 0; const char *outfile = "xmx_suite_report.txt";
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--list") list = true;
        else if (a == "--quick") quick = true;
        else if (a == "--device" && i + 1 < argc) sscanf(argv[++i], "%d:%d", &pi, &di);
        else if (a == "--stress" && i + 1 < argc) stress = atof(argv[++i]);
        else if (a == "--inject" && i + 1 < argc) E.inject = atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) outfile = argv[++i];
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    cl_uint np = 0; clGetPlatformIDs(0, nullptr, &np);
    std::vector<cl_platform_id> plats(np); clGetPlatformIDs(np, plats.data(), nullptr);
    if (list) {
        for (cl_uint p = 0; p < np; p++) {
            cl_uint nd = 0; clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 0, nullptr, &nd);
            std::vector<cl_device_id> ds(nd); clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, nd, ds.data(), nullptr);
            for (cl_uint d = 0; d < nd; d++) { char nm[256]; clGetDeviceInfo(ds[d], CL_DEVICE_NAME, sizeof nm, nm, nullptr); printf("--device %u:%u  %s\n", p, d, nm); }
        }
        return 0;
    }
    cl_uint nd = 0; CK(clGetDeviceIDs(plats.at(pi), CL_DEVICE_TYPE_GPU, 0, nullptr, &nd));
    std::vector<cl_device_id> ds(nd); CK(clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_GPU, nd, ds.data(), nullptr));
    E.dev = ds.at(di);
    cl_int err; E.ctx = clCreateContext(nullptr, 1, &E.dev, nullptr, nullptr, &err); CK(err);
    E.q = clCreateCommandQueueWithProperties(E.ctx, E.dev, nullptr, &err); CK(err);
    E.rep = fopen(outfile, "w");
    if (quick) { E.nsg = 1024; E.npat = 6; }
    char name[256], ver[256], ext[8192]; cl_uint cu = 0;
    clGetDeviceInfo(E.dev, CL_DEVICE_NAME, sizeof name, name, nullptr);
    clGetDeviceInfo(E.dev, CL_DRIVER_VERSION, sizeof ver, ver, nullptr);
    clGetDeviceInfo(E.dev, CL_DEVICE_EXTENSIONS, sizeof ext, ext, nullptr);
    clGetDeviceInfo(E.dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, nullptr);
    say(E, "xmx_suite | device: %s | driver %s | compute units %u%s\n", name, ver, cu, quick ? " | quick" : "");
    if (!strstr(ext, "cl_intel_subgroup_matrix_multiply_accumulate")) { say(E, "extension cl_intel_subgroup_matrix_multiply_accumulate NOT available\n"); return 2; }
    if (E.inject >= 0) say(E, "SELF-TEST: the host adds 1.0 to lane %d in every test; the reports must show only that lane\n", E.inject);
    say(E, "%zu sub-groups x %d patterns per test\n\n", E.nsg, E.npat);

    cl_program P0 = build(E, 0, 0), P1 = build(E, 1, 0), P2 = build(E, 2, 0), PB = build(E, 0, 1);
    struct Row { std::string label; Stats st; };
    std::vector<Row> rows;
    auto go = [&](const char *label, cl_program P, TestKind tk, int kind, bool bf, size_t ls, unsigned reps, double tol) {
        Row r; r.label = label;
        run_test(E, r.st, P, tk, kind, bf, ls, reps, tol, E.npat, E.nsg);
        print_stats(E, label, r.st); rows.push_back(r);
    };
    say(E, "== DPAS (matrix engine) ==\n");
    go("A f16_int", P0, T_DPAS, 0, false, 16, 64, 0);
    go("B f16_pow2", P1, T_DPAS, 1, false, 16, 16, 0);
    go("C f16_rand (tol 1e-4)", P2, T_DPAS, 2, false, 16, 16, 1e-4);
    go("D bf16_int", PB, T_DPAS, 0, true, 16, 64, 0);
    say(E, "== operand paths around DPAS ==\n");
    go("E f16_mem (block reads, f16 store)", P0, T_MEM, 0, false, 16, 1, 0);
    go("F f16_slm (SLM + barrier, ls 64)", P0, T_SLM, 0, false, 64, 64, 0);
    say(E, "== no matrix engine ==\n");
    go("G alu_f32 (fma)", P0, T_ALU, 0, false, 16, 64, 0);
    go("H shuffle (cross-lane)", P0, T_SHUF, 0, false, 16, 1, 0);
    say(E, "== occupancy: test A with larger work-groups ==\n");
    for (size_t ls : {32, 64, 128, 256, 512}) {
        char lb[64]; snprintf(lb, sizeof lb, "I f16_int ls=%zu", ls);
        go(lb, P0, T_DPAS, 0, false, ls, 64, 0);
    }
    if (stress > 0) {
        say(E, "== J stress: test A repeated for %.0f s (reps 4096, %zu sub-groups) ==\n", stress, E.nsg * 4);
        auto t0 = std::chrono::steady_clock::now(); int window = 0; Stats tot; size_t last_bad = 0, iters = 0;
        double next = 1.0;
        while (true) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= stress) break;
            Stats s; run_test(E, s, P0, T_DPAS, 0, false, 16, 4096, 0, 2, E.nsg * 4);
            tot.total += s.total; tot.bad += s.bad; tot.nonfinite += s.nonfinite;
            for (int n = 0; n < 16; n++) tot.lane[n] += s.lane[n];
            for (int j = 0; j < 8; j++) tot.row[j] += s.row[j];
            for (auto &kv : s.hw_bad) tot.hw_bad[kv.first] += kv.second;
            tot.hw_seen.insert(s.hw_seen.begin(), s.hw_seen.end()); iters++;
            el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= next) { say(E, "    t=%3.0fs  iterations %zu  wrong so far %zu (+%zu)\n", el, iters, tot.bad, tot.bad - last_bad); last_bad = tot.bad; next += 1.0 + (stress > 30 ? 4.0 : 0.0); window++; }
        }
        Row r; r.label = "J stress"; r.st = tot; print_stats(E, "J stress total", tot); rows.push_back(r);
    }
    say(E, "\n== SUMMARY ==\n");
    size_t allbad = 0;
    for (auto &r : rows) {
        std::string lanes;
        for (int n = 0; n < 16; n++) if (r.st.lane[n]) lanes += (lanes.empty() ? "" : ",") + std::to_string(n);
        say(E, "  %-36s %-8s wrong=%-8zu lanes: %s\n", r.label.c_str(), r.st.bad ? "FAIL" : "ok", r.st.bad, lanes.empty() ? "-" : lanes.c_str());
        allbad += r.st.bad;
    }
    say(E, "\nRESULT: %s\n", allbad ? "WRONG VALUES FOUND" : "all tests correct");
    say(E, "Interpretation: see Readme_xmx_suite.md (which tests fail tells which part of the data path is affected).\n");
    if (E.rep) fclose(E.rep);
    printf("\n(report also written to %s)\n", outfile);
    return allbad ? 1 : 0;
}
