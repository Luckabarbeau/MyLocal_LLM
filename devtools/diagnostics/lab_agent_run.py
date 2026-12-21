"""Apply approved limits before importing the CPU analysis stack, in the child only."""
import os
import resource
import signal
import sys


def main(seconds, mib, args):
    if seconds <= 0 or mib <= 0:
        raise ValueError('Positive time and memory limits required')
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(seconds)
    cap = mib * 2**20
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    os.environ.update(MINI_LLM_BACKEND='numpy', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='',
                      ROCR_VISIBLE_DEVICES='')
    from .model_health import main as analyze
    analyze(args)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])
