"""Assert that this process sits on the GPU it was told to use.

GPU 4 is unhealthy and CUDA skips it when enumerating, so CUDA indices above 3 do not match
nvidia-smi indices. Cards are therefore named by UUID in CUDA_VISIBLE_DEVICES, and every process
checks where it actually landed before it does any work.
"""
import os
import subprocess
import time

MINE = ('GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b',
        'GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e',
        'GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68')


def assert_placement():
    import torch
    want = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert want in MINE, 'CUDA_VISIBLE_DEVICES must be one of this job\'s three UUIDs, got %r' % want
    assert torch.cuda.device_count() == 1, torch.cuda.device_count()
    anchor = torch.zeros(1, device='cuda')
    rows = ''
    for _ in range(10):
        rows = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                               '--format=csv,noheader'], capture_output=True, text=True).stdout
        mine = [r for r in rows.splitlines() if r.split(',')[0].strip() == str(os.getpid())]
        if mine:
            assert len(mine) == 1 and want in mine[0], (want, mine)
            del anchor
            return dict(requested=want, observed=mine[0].split(',')[1].strip(), pid=os.getpid())
        time.sleep(2)
    raise AssertionError('pid %d never appeared in nvidia-smi compute apps:\n%s' % (os.getpid(), rows))
