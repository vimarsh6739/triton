"""Keep workload-specific loop unrolling inside the common pass-placement comparison."""
from hashlib import sha256
import json


def save_schedule(directory, text):
    """The textual MLIR pipeline keys a preload by path. Include the schedule contents in its filename."""
    path = directory / f'unroll-{sha256(text.encode()).hexdigest()}.mlir'
    path.write_text(text)
    return path


def unrolled_ad(differentiate, kernel, *, pre_ad=None, post_ad=None, **kwargs):
    def transform(path):
        quoted = json.dumps(str(path.resolve()))
        return f'transform-preload-library{{transform-library-paths={quoted}}},transform-interpreter'
    stages = ['enzyme-wrap{...}', 'canonicalize', 'remove-unnecessary-enzyme-ops', 'canonicalize']
    if pre_ad is not None:
        stages.insert(0, transform(pre_ad))
    if post_ad is not None:
        stages.append(transform(post_ad))
    return differentiate(kernel, pass_pipeline=','.join(stages), **kwargs)
