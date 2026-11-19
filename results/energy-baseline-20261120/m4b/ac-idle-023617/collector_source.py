"""One acquisition using the unchanged local calib probe; no model inference."""
import ctypes
import datetime
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
OUT = Path(sys.argv[1]).resolve()
SECONDS = 300
OUT.mkdir(parents=True, exist_ok=False)

def save(name, value):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def sh(args):
    p = subprocess.run(args, capture_output=True, text=True)
    return {'rc': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr.strip()}

def brightness(set_zero=False):
    try:
        cg = ctypes.CDLL('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics')
        ds = ctypes.CDLL('/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices')
        cg.CGMainDisplayID.restype = ctypes.c_uint32
        display = cg.CGMainDisplayID()
        get = ds.DisplayServicesGetBrightness
        get.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
        get.restype = ctypes.c_int
        before = ctypes.c_float()
        rc = get(display, ctypes.byref(before))
        result = {'get_rc': rc, 'display_id': display, 'fraction': before.value if rc == 0 else None}
        if set_zero:
            setter = ds.DisplayServicesSetBrightness
            setter.argtypes = [ctypes.c_uint32, ctypes.c_float]
            setter.restype = ctypes.c_int
            result['set_zero_rc'] = setter(display, ctypes.c_float(0))
            after = ctypes.c_float()
            result['verify_rc'] = get(display, ctypes.byref(after))
            result['fraction_after'] = after.value if result['verify_rc'] == 0 else None
        return result
    except Exception as exc:
        return {'error': str(exc)}

def conditions():
    return {'time': datetime.datetime.now().astimezone().isoformat(), 'epoch': time.time(),
            'battery': sh(['pmset', '-g', 'batt']), 'brightness': brightness(),
            'macos': sh(['sw_vers']), 'hardware': sh(['sysctl', '-n', 'hw.model', 'machdep.cpu.brand_string', 'hw.memsize']),
            'processes': sh(['ps', '-axo', 'pid,ppid,%cpu,comm'])}

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

probe = ROOT / 'tools/energy_calib/calib'
cmd = [str(probe), 'run', '/bin/sleep 300']
env = dict(os.environ, CALIB_TKEYS=(ROOT / 'tools/energy_calib/tkeys.txt').read_text().strip())
save('brightness_setup.json', brightness(set_zero=True))
save('conditions_before.json', conditions())
save('manifest.json', {'scope': 'SMC PSTR system power while AC-powered; not wall-socket/adapter power',
                       'purpose': 'idle reference, no model loaded', 'requested_trace_seconds': SECONDS,
                       'probe_command': cmd, 'probe_binary_sha256': sha(probe),
                       'probe_source_sha256': sha(ROOT / 'tools/energy_calib/calib.mm'),
                       'collector_sha256': sha(__file__), 'temperature_keys': env['CALIB_TKEYS'],
                       'git_commit': sh(['git', 'rev-parse', 'HEAD'])['stdout'],
                       'settling': 'unchanged calib run prelude: 3.5 s settling plus 8 s idle before 300 s trace',
                       'mmap': 'not applicable: no model process', 'operator_requested_start_while_charging': True})
awake = subprocess.Popen(['caffeinate', '-dis', '-w', str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
save('state.json', {'status': 'recording', 'collector_pid': os.getpid(), 'epoch': time.time()})
try:
    with (OUT / 'raw_trace.txt').open('wb') as stream:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        save('state.json', {'status': 'recording', 'collector_pid': os.getpid(), 'probe_pid': proc.pid, 'epoch': time.time()})
        rc = proc.wait()
    save('conditions_after.json', conditions())
    lines = (OUT / 'raw_trace.txt').read_text(errors='replace').splitlines()
    samples = [json.loads(line[3:]) for line in lines if line.startswith('TS ')]
    phases = [json.loads(line[5:]) for line in lines if line.startswith('JSON ')]
    run = next((p for p in phases if p.get('phase') == 'run'), None)
    valid = [s for s in samples if isinstance(s.get('_pstr'), (int, float)) and math.isfinite(s['_pstr']) and s['_pstr'] > 0 and s.get('_dt', 0) > 0]
    assert rc == 0 and run and run['pstr_avg_w'] > 0 and len(valid) == len(samples) and len(valid) > 100, 'Missing/invalid probe data'
    duration = sum(s['_dt'] for s in valid)
    energy = sum(s['_pstr'] * s['_dt'] for s in valid)
    first = [s for s in valid if s['_t'] <= 60]
    last = [s for s in valid if s['_t'] >= valid[-1]['_t'] - 60]
    mean = lambda rows: sum(s['_pstr']*s['_dt'] for s in rows)/sum(s['_dt'] for s in rows)
    a, b = mean(first), mean(last)
    power = sorted(s['_pstr'] for s in valid)
    quant = lambda p: power[min(int((len(power)-1)*p), len(power)-1)]
    summary = {'scope': 'AC-powered idle system power, SMC PSTR; charging state preserved',
               'mean_power_w': energy/duration, 'integrated_energy_j': energy, 'integration_duration_s': duration,
               'probe_run_duration_s': run['secs'], 'probe_arithmetic_mean_power_w': run['pstr_avg_w'],
               'sample_count': len(samples), 'valid_sample_count': len(valid),
               'sample_interval_median_s': statistics.median(s['_dt'] for s in valid),
               'power_sample_median_w': statistics.median(power), 'power_sample_p90_w': quant(.9),
               'first_60s_mean_w': a, 'last_60s_mean_w': b, 'relative_endpoint_drift': abs(b-a)/a,
               'stable_under_10_percent_drift': abs(b-a)/a < .1,
               'thermal_state_values': sorted(set(s.get('_therm') for s in samples)),
               'raw_trace_sha256': sha(OUT / 'raw_trace.txt'),
               'analysis': 'PSTR energy = sum(power sample * recorded dt); no idle subtraction or thermal lag shift for this idle reference',
               'validity': 'Observed session reference while charging; not validated as a fully charged, uncontaminated steady-state baseline'}
    save('summary.json', summary)
    save('state.json', {'status': 'complete', 'returncode': rc, 'epoch': time.time()})
except Exception as exc:
    save('state.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}', 'epoch': time.time()})
    raise
finally:
    awake.terminate()
