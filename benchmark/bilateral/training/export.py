"""Export the released checkpoint plus original TensorFlow predictions for one photograph."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from pretrained.extract import CHECKPOINT, inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("photo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    with Image.open(args.photo) as frame:
        photo = frame.convert("RGB")
        if args.size:
            photo = photo.resize(tuple(reversed(args.size)), Image.Resampling.BOX)
        high = np.array(photo)
        low = np.array(photo.resize((256, 256), Image.Resampling.NEAREST))
    graph, (grid_op, guide_op) = inference(args.checkpoint)
    config = tf.compat.v1.ConfigProto(intra_op_parallelism_threads=2, inter_op_parallelism_threads=1)
    with tf.compat.v1.Session(graph=graph, config=config) as sess:
        grid = sess.run(grid_op, {"low:0": low[None].astype("f") / 255})
        guide = np.concatenate([sess.run(guide_op, {"full:0": high[None, i:i + 128].astype("f") / 255})
                                for i in range(0, high.shape[0], 128)], axis=1)
    checkpoint = tf.train.load_checkpoint(str(args.checkpoint / CHECKPOINT))
    weights = {name.removeprefix("inference/"): checkpoint.get_tensor(name)
               for name in sorted(checkpoint.get_variable_to_shape_map()) if name.startswith("inference/") and
               "/Adam" not in name}
    np.savez(args.output, image=high, low=low, reference_grid=grid, reference_guide=guide,
             image_sha256=hashlib.sha256(args.photo.read_bytes()).hexdigest(), **weights)


if __name__ == "__main__":
    main()
