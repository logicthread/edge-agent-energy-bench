// calib.mm — M4 energy calibration.
// Reads IOReport "Energy Model" counters (CPU/GPU/ANE/DRAM/... , no sudo) and SMC PSTR
// (system total power) while running GPU kernels with known bytes / FLOPs.
//
//   ./calib calib [seconds]          idle, DRAM read, DRAM copy, on-chip (SLC) read, FMA compute
//   ./calib run "<shell command>"    measure energy of an arbitrary command (after an idle baseline)
//
// Output: human table on stdout + one JSON line per phase prefixed "JSON ".
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <atomic>
#include <cmath>
#include <vector>
#include <string>

// ---------------- IOReport (private, loaded with dlsym) ----------------
typedef CFDictionaryRef (*CopyChannelsInGroup_t)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
typedef void *(*CreateSubscription_t)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*CreateSamples_t)(void *, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*CreateSamplesDelta_t)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef CFStringRef (*ChanStr_t)(CFDictionaryRef);
typedef int64_t (*SimpleGetInt_t)(CFDictionaryRef, int32_t);
static CopyChannelsInGroup_t pCopyChannels; static CreateSubscription_t pCreateSub;
static CreateSamples_t pSamples; static CreateSamplesDelta_t pDelta;
static ChanStr_t pChName, pUnit; static SimpleGetInt_t pInt; // build fix: was pName, clashes with AERegistry.h enum
static void *gSub; static CFMutableDictionaryRef gSubbed;

static int ior_init() {
  void *h = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
  if (!h) return -1;
  pCopyChannels = (CopyChannelsInGroup_t)dlsym(h, "IOReportCopyChannelsInGroup");
  pCreateSub = (CreateSubscription_t)dlsym(h, "IOReportCreateSubscription");
  pSamples = (CreateSamples_t)dlsym(h, "IOReportCreateSamples");
  pDelta = (CreateSamplesDelta_t)dlsym(h, "IOReportCreateSamplesDelta");
  pChName = (ChanStr_t)dlsym(h, "IOReportChannelGetChannelName");
  pUnit = (ChanStr_t)dlsym(h, "IOReportChannelGetUnitLabel");
  pInt = (SimpleGetInt_t)dlsym(h, "IOReportSimpleGetIntegerValue");
  if (!pCopyChannels || !pCreateSub || !pSamples || !pDelta || !pChName || !pUnit || !pInt) return -2;
  CFDictionaryRef ch = pCopyChannels(CFSTR("Energy Model"), NULL, 0, 0, 0);
  if (!ch) return -3;
  CFMutableDictionaryRef mch = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, CFDictionaryGetCount(ch), ch);
  CFMutableDictionaryRef subbed = NULL;
  gSub = pCreateSub(NULL, mch, &subbed, 0, NULL);
  if (!gSub || !subbed) return -4;
  gSubbed = subbed;
  return 0;
}
static CFDictionaryRef ior_sample() { return pSamples(gSub, gSubbed, NULL); }
// channel name -> joules between two samples
static NSDictionary<NSString *, NSNumber *> *ior_joules(CFDictionaryRef a, CFDictionaryRef b) {
  CFDictionaryRef d = pDelta(a, b, NULL);
  NSMutableDictionary *out = [NSMutableDictionary dictionary];
  NSArray *chs = ((__bridge NSDictionary *)d)[@"IOReportChannels"];
  for (id c in chs) {
    CFDictionaryRef cd = (__bridge CFDictionaryRef)c;
    CFStringRef n = pChName(cd), u = pUnit(cd);
    if (!n || !u) continue;
    NSString *unit = [(__bridge NSString *)u stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
    double s = [unit isEqual:@"mJ"] ? 1e-3 : [unit isEqual:@"uJ"] ? 1e-6 : [unit isEqual:@"nJ"] ? 1e-9 : NAN;
    if (std::isnan(s)) continue;
    NSString *name = (__bridge NSString *)n;
    out[name] = @([out[name] doubleValue] + (double)pInt(cd, 0) * s);
  }
  CFRelease(d);
  return out;
}

// ---------------- SMC PSTR (system total power, W) ----------------
typedef struct { unsigned char major, minor, build, reserved; unsigned short release; } SMCVers;
typedef struct { uint16_t version, length; uint32_t cpuPLimit, gpuPLimit, memPLimit; } SMCPLimit;
typedef struct { uint32_t dataSize; uint32_t dataType; uint8_t dataAttributes; } SMCKeyInfo;
typedef struct { uint32_t key; SMCVers vers; SMCPLimit pLimitData; SMCKeyInfo keyInfo;
                 uint8_t result, status, data8; uint32_t data32; uint8_t bytes[32]; } SMCParam;
static_assert(sizeof(SMCParam) == 80, "SMCParam layout");
static io_connect_t gSMC; static uint32_t gPSTRsize, gPSTRtype;
static uint32_t fcc(const char *s) { return ((uint32_t)s[0] << 24) | ((uint32_t)s[1] << 16) | ((uint32_t)s[2] << 8) | (uint32_t)s[3]; }
static bool smc_call(SMCParam *in, SMCParam *out) {
  size_t osz = sizeof(SMCParam);
  return IOConnectCallStructMethod(gSMC, 2, in, sizeof(SMCParam), out, &osz) == KERN_SUCCESS && out->result == 0;
}
static bool smc_init() {
  io_service_t s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
  if (!s) return false;
  kern_return_t kr = IOServiceOpen(s, mach_task_self(), 0, &gSMC);
  IOObjectRelease(s);
  if (kr != KERN_SUCCESS) return false;
  SMCParam in = {}, out = {}; in.key = fcc("PSTR"); in.data8 = 9;
  if (!smc_call(&in, &out)) return false;
  gPSTRsize = out.keyInfo.dataSize; gPSTRtype = out.keyInfo.dataType;
  return gPSTRtype == fcc("flt ") && gPSTRsize == 4;
}
static double smc_pstr() {
  SMCParam in = {}, out = {}; in.key = fcc("PSTR"); in.keyInfo.dataSize = gPSTRsize; in.data8 = 5;
  if (!smc_call(&in, &out)) return NAN;
  float f; memcpy(&f, out.bytes, 4); return f;
}

// Generic SMC reads (added 2026-10-15 for thermal profiling): temperatures are 'flt ' keys starting with 'T'.
static std::string fcc_str(uint32_t k) { char c[5] = {(char)(k >> 24), (char)(k >> 16), (char)(k >> 8), (char)k, 0}; return c; }
static double smc_flt(uint32_t key) {
  SMCParam in = {}, out = {}; in.key = key; in.data8 = 9;
  if (!smc_call(&in, &out) || out.keyInfo.dataType != fcc("flt ") || out.keyInfo.dataSize != 4) return NAN;
  SMCParam in2 = {}, out2 = {}; in2.key = key; in2.keyInfo.dataSize = 4; in2.data8 = 5;
  if (!smc_call(&in2, &out2)) return NAN;
  float f; memcpy(&f, out2.bytes, 4); return f;
}
static std::vector<uint32_t> smc_all_keys() {
  std::vector<uint32_t> keys;
  SMCParam in = {}, out = {}; in.key = fcc("#KEY"); in.keyInfo.dataSize = 4; in.data8 = 5;
  if (!smc_call(&in, &out)) return keys;
  uint32_t n = ((uint32_t)out.bytes[0] << 24) | ((uint32_t)out.bytes[1] << 16) | ((uint32_t)out.bytes[2] << 8) | out.bytes[3];
  for (uint32_t i = 0; i < n; i++) {
    SMCParam a = {}, b = {}; a.data8 = 8; a.data32 = i;
    if (smc_call(&a, &b)) keys.push_back(b.key);
  }
  return keys;
}
// Temperature keys to log, from env CALIB_TKEYS="Tp01,Tg05,..." (chosen with `calib smckeys`).
static std::vector<uint32_t> gTKeys;
static void tkeys_init() {
  const char *e = getenv("CALIB_TKEYS"); if (!e) return;
  for (NSString *k in [@(e) componentsSeparatedByString:@","]) if (k.length == 4) gTKeys.push_back(fcc(k.UTF8String));
}
static void temps(double *tmax, double *tmean) {
  double mx = NAN, sum = 0; int n = 0;
  for (uint32_t k : gTKeys) { double v = smc_flt(k); if (std::isnan(v)) continue; sum += v; n++; if (std::isnan(mx) || v > mx) mx = v; }
  *tmax = mx; *tmean = n ? sum / n : NAN;
}

// ---------------- Metal kernels ----------------
static const char *kSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void rd(device const float4 *a [[buffer(0)]], device float *sink [[buffer(1)]],
               constant uint2 &p [[buffer(2)]], uint gid [[thread_position_in_grid]],
               uint gsz [[threads_per_grid]]) {
  float4 acc = 0;
  for (uint r = 0; r < p.y; r++)
    for (uint i = gid; i < p.x; i += gsz) acc += a[i];
  float s = acc.x + acc.y + acc.z + acc.w;
  if (s == -1.2345f) sink[gid] = s;
}
kernel void cp(device const float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]],
               constant uint2 &p [[buffer(2)]], uint gid [[thread_position_in_grid]],
               uint gsz [[threads_per_grid]]) {
  for (uint i = gid; i < p.x; i += gsz) b[i] = a[i];
}
kernel void fmak(device float *sink [[buffer(0)]], constant float4 &c [[buffer(1)]],
                 constant uint &iters [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  float4 x0 = c.xxxx + float(gid) * 1e-9f, x1 = x0 + 0.1f, x2 = x0 + 0.2f, x3 = x0 + 0.3f;
  float4 m = c.yyyy, k = c.zzzz;
  for (uint i = 0; i < iters; i++) { x0 = fma(x0, m, k); x1 = fma(x1, m, k); x2 = fma(x2, m, k); x3 = fma(x3, m, k); }
  float4 s = x0 + x1 + x2 + x3;
  if (s.x == -1.2345f) sink[gid] = s.x + s.y + s.z + s.w;
}
)MSL";

static id<MTLDevice> gDev; static id<MTLCommandQueue> gQ;
static id<MTLComputePipelineState> gRd, gCp, gFma;

struct Work { std::string name; double bytes = 0, flops = 0; void (^encode)(id<MTLComputeCommandEncoder>) = nil; };
struct Result { std::string name; double secs, bytes, flops, pstr_avg; NSDictionary *joules; };

static Result run_phase(const Work &w, double secs) {
  std::atomic<long> *done = new std::atomic<long>(0);   // heap: captured by pointer in blocks
  std::atomic<bool> *stop = new std::atomic<bool>(false);
  dispatch_semaphore_t worker_done = dispatch_semaphore_create(0);
  if (w.encode) {
    void (^enc)(id<MTLComputeCommandEncoder>) = w.encode;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      dispatch_semaphore_t inflight = dispatch_semaphore_create(3);
      id<MTLCommandBuffer> last = nil;
      while (!stop->load()) {
        dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [gQ commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          enc(e);
          [e endEncoding];
          [cb addCompletedHandler:^(id<MTLCommandBuffer>) { done->fetch_add(1); dispatch_semaphore_signal(inflight); }];
          [cb commit];
          last = cb;
        }
      }
      [last waitUntilCompleted];
      dispatch_semaphore_signal(worker_done);
    });
    [NSThread sleepForTimeInterval:3.5];  // warm-up: clocks settle. Was 1.5 s; raised because SMC PSTR lags ~2.5 s (measured 2026-10-15)
  } else {
    [NSThread sleepForTimeInterval:3.5];  // was 1.0 s; same PSTR-lag reason
  }
  CFDictionaryRef s0 = ior_sample();
  long d0 = done->load();
  NSDate *t0 = [NSDate date];
  double psum = 0; int pn = 0;
  while (-[t0 timeIntervalSinceNow] < secs) {
    double p = smc_pstr(); if (!std::isnan(p)) { psum += p; pn++; }
    [NSThread sleepForTimeInterval:0.2];
  }
  CFDictionaryRef s1 = ior_sample();
  long d1 = done->load();
  double el = -[t0 timeIntervalSinceNow];
  stop->store(true);
  if (w.encode) dispatch_semaphore_wait(worker_done, DISPATCH_TIME_FOREVER);
  Result r{w.name, el, (d1 - d0) * w.bytes, (d1 - d0) * w.flops, pn ? psum / pn : NAN, ior_joules(s0, s1)};
  CFRelease(s0); CFRelease(s1);
  if (!w.encode) { delete done; delete stop; }  // worker-owned otherwise (tiny leak per phase is fine)
  return r;
}

static bool is_top_level(NSString *n) {  // skip per-core sub-channels like "PCPU3", "ECPU0"
  return [n rangeOfCharacterFromSet:NSCharacterSet.decimalDigitCharacterSet].location == NSNotFound;
}
static void print_result(const Result &r, const Result *idle) {
  printf("\n== %s  (%.1f s)\n", r.name.c_str(), r.secs);
  if (r.bytes > 0) printf("   bandwidth      %8.1f GB/s\n", r.bytes / r.secs / 1e9);
  if (r.flops > 0) printf("   compute        %8.1f GFLOP/s\n", r.flops / r.secs / 1e9);
  printf("   %-22s %9s %9s %12s\n", "channel", "W", "dW(idle)", r.bytes > 0 ? "dpJ/byte" : (r.flops > 0 ? "dpJ/FLOP" : ""));
  NSArray *keys = [r.joules.allKeys sortedArrayUsingSelector:@selector(compare:)];
  for (NSString *k in keys) {
    if (!is_top_level(k)) continue;
    double w = [r.joules[k] doubleValue] / r.secs;
    if (w < 0.005 && !(idle && [idle->joules[k] doubleValue] > 0)) continue;
    double iw = idle ? [idle->joules[k] doubleValue] / idle->secs : 0;
    double dj = (w - iw) * r.secs;
    double per = r.bytes > 0 ? dj / r.bytes * 1e12 : (r.flops > 0 ? dj / r.flops * 1e12 : NAN);
    printf("   %-22s %9.3f %9.3f %12.2f\n", k.UTF8String, w, w - iw, per);
  }
  double ip = idle ? idle->pstr_avg : 0;
  double per = r.bytes > 0 ? (r.pstr_avg - ip) * r.secs / r.bytes * 1e12 : (r.flops > 0 ? (r.pstr_avg - ip) * r.secs / r.flops * 1e12 : NAN);
  printf("   %-22s %9.3f %9.3f %12.2f\n", "SMC PSTR (system)", r.pstr_avg, r.pstr_avg - ip, per);
  NSMutableDictionary *j = [@{@"phase": @(r.name.c_str()), @"secs": @(r.secs), @"bytes": @(r.bytes), @"flops": @(r.flops),
                              @"pstr_avg_w": std::isnan(r.pstr_avg) ? (id)[NSNull null] : (id)@(r.pstr_avg), @"joules": r.joules} mutableCopy];
  NSData *d = [NSJSONSerialization dataWithJSONObject:j options:0 error:nil];
  printf("JSON %s\n", [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding].UTF8String);
  fflush(stdout);
}

int main(int argc, const char **argv) {
  @autoreleasepool {
    int rc = ior_init();
    if (rc) { fprintf(stderr, "IOReport init failed (%d)\n", rc); return 1; }
    bool smc = smc_init();
    if (!smc) fprintf(stderr, "warning: SMC PSTR unavailable\n");
    std::string mode = argc > 1 ? argv[1] : "calib";

    tkeys_init();
    if (mode == "smckeys") {  // list all float temperature-like keys with current values
      for (uint32_t k : smc_all_keys()) { std::string n = fcc_str(k); if (n[0] != 'T') continue;
        double v = smc_flt(k); if (!std::isnan(v)) printf("%s %.2f\n", n.c_str(), v); }
      return 0;
    }
    if (mode == "therm") {  // one line: thermal state, tmax, tmean, PSTR
      double tmx, tmn; temps(&tmx, &tmn);
      printf("therm=%ld tmax=%.2f tmean=%.2f pstr=%.2f\n", (long)NSProcessInfo.processInfo.thermalState, tmx, tmn, smc_pstr());
      return 0;
    }
    if (mode == "run") {
      if (argc < 3) { fprintf(stderr, "usage: calib run \"<cmd>\"\n"); return 2; }
      Result idle = run_phase(Work{"idle"}, 8);
      print_result(idle, nullptr);
      NSString *cmd = @(argv[2]);
      CFDictionaryRef s0 = ior_sample(); NSDate *t0 = [NSDate date];
      NSTask *t = [NSTask new]; t.launchPath = @"/bin/zsh"; t.arguments = @[@"-c", cmd];
      [t launch];
      double psum = 0; int pn = 0;
      CFDictionaryRef prev = ior_sample(); NSDate *tp = [NSDate date];
      while (t.isRunning) {
        [NSThread sleepForTimeInterval:0.25];
        double p = smc_pstr(); if (!std::isnan(p)) { psum += p; pn++; }
        CFDictionaryRef cur = ior_sample(); double dt = -[tp timeIntervalSinceNow]; tp = [NSDate date];
        NSDictionary *jj = ior_joules(prev, cur); CFRelease(prev); prev = cur;
        NSMutableDictionary *ts = [NSMutableDictionary dictionary];
        for (NSString *k in jj) if (is_top_level(k)) ts[k] = @([jj[k] doubleValue] / dt);
        ts[@"_t"] = @(-[t0 timeIntervalSinceNow]); ts[@"_dt"] = @(dt); ts[@"_pstr"] = std::isnan(p) ? (id)[NSNull null] : @(p);
        // added 2026-10-15: wall-clock for aligning with harness task times; macOS thermal state; SMC temps
        ts[@"_epoch"] = @([[NSDate date] timeIntervalSince1970]);
        ts[@"_therm"] = @((long)NSProcessInfo.processInfo.thermalState);
        double tmx, tmn; temps(&tmx, &tmn);
        ts[@"_tmax"] = std::isnan(tmx) ? (id)[NSNull null] : @(tmx); ts[@"_tmean"] = std::isnan(tmn) ? (id)[NSNull null] : @(tmn);
        NSData *d = [NSJSONSerialization dataWithJSONObject:ts options:0 error:nil];
        printf("TS %s\n", [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding].UTF8String);
      }
      CFRelease(prev);
      CFDictionaryRef s1 = ior_sample();
      Result r{"run", -[t0 timeIntervalSinceNow], 0, 0, pn ? psum / pn : NAN, ior_joules(s0, s1)};
      print_result(r, &idle);
      return t.terminationStatus;
    }

    double secs = argc > 2 ? atof(argv[2]) : 10;
    gDev = MTLCreateSystemDefaultDevice(); gQ = [gDev newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:@(kSrc) options:nil error:&err];
    if (!lib) { fprintf(stderr, "metal compile: %s\n", err.description.UTF8String); return 1; }
    gRd = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
    gCp = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cp"] error:&err];
    gFma = [gDev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fmak"] error:&err];
    printf("device: %s  maxThreadsPerThreadgroup(rd)=%lu\n", gDev.name.UTF8String, (unsigned long)gRd.maxTotalThreadsPerThreadgroup);

    const size_t BIG = 1ull << 30;  // 1 GiB: far larger than SLC -> DRAM traffic
    const size_t SMALL = 2ull << 20; // 2 MiB: stays on-chip (GPU L2 / SLC)
    id<MTLBuffer> A = [gDev newBufferWithLength:BIG options:MTLResourceStorageModePrivate];
    id<MTLBuffer> B = [gDev newBufferWithLength:BIG options:MTLResourceStorageModePrivate];
    id<MTLBuffer> S = [gDev newBufferWithLength:SMALL options:MTLResourceStorageModePrivate];
    id<MTLBuffer> sink = [gDev newBufferWithLength:64 << 20 options:MTLResourceStorageModePrivate];
    { // touch buffers so pages are resident
      id<MTLCommandBuffer> cb = [gQ commandBuffer]; id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      [bl fillBuffer:A range:NSMakeRange(0, BIG) value:1]; [bl fillBuffer:B range:NSMakeRange(0, BIG) value:2];
      [bl fillBuffer:S range:NSMakeRange(0, SMALL) value:3]; [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    const NSUInteger TG = 256, GRID = 1u << 18;  // 262144 threads
    std::vector<Work> ws;
    ws.push_back(Work{"idle"});
    { uint32_t n = (uint32_t)(BIG / 16), reps = 2;
      ws.push_back(Work{"dram_read_1GiB", (double)BIG * reps, 0, ^(id<MTLComputeCommandEncoder> e) {
        uint32_t p[2] = {n, reps}; [e setComputePipelineState:gRd]; [e setBuffer:A offset:0 atIndex:0];
        [e setBuffer:sink offset:0 atIndex:1]; [e setBytes:p length:8 atIndex:2];
        [e dispatchThreads:MTLSizeMake(GRID, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)]; }}); }
    { uint32_t n = (uint32_t)(BIG / 16);
      ws.push_back(Work{"dram_copy_1GiB", (double)BIG * 2, 0, ^(id<MTLComputeCommandEncoder> e) {
        uint32_t p[2] = {n, 1}; [e setComputePipelineState:gCp]; [e setBuffer:A offset:0 atIndex:0];
        [e setBuffer:B offset:0 atIndex:1]; [e setBytes:p length:8 atIndex:2];
        [e dispatchThreads:MTLSizeMake(GRID, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)]; }}); }
    { uint32_t n = (uint32_t)(SMALL / 16), reps = 512; NSUInteger g = n / 4;
      ws.push_back(Work{"onchip_read_2MiB", (double)SMALL * reps, 0, ^(id<MTLComputeCommandEncoder> e) {
        uint32_t p[2] = {n, reps}; [e setComputePipelineState:gRd]; [e setBuffer:S offset:0 atIndex:0];
        [e setBuffer:sink offset:0 atIndex:1]; [e setBytes:p length:8 atIndex:2];
        [e dispatchThreads:MTLSizeMake(g, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)]; }}); }
    { uint32_t iters = 4096; NSUInteger g = 1u << 20;
      ws.push_back(Work{"fma_compute", 0, (double)g * iters * 32, ^(id<MTLComputeCommandEncoder> e) {
        float c[4] = {0.5f, 0.999f, 0.001f, 0}; [e setComputePipelineState:gFma]; [e setBuffer:sink offset:0 atIndex:0];
        [e setBytes:c length:16 atIndex:1]; [e setBytes:&iters length:4 atIndex:2];
        [e dispatchThreads:MTLSizeMake(g, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)]; }}); }

    Result idle = run_phase(ws[0], secs);
    print_result(idle, nullptr);
    for (size_t i = 1; i < ws.size(); i++) print_result(run_phase(ws[i], secs), &idle);
    Result idle2 = run_phase(ws[0], secs);  // drift check
    idle2.name = "idle_end"; print_result(idle2, &idle);
  }
  return 0;
}
