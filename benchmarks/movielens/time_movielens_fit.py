"""Time eight epochs of sparse user/movie/week factorization through held-out evaluation."""

import argparse
import csv
import random
import time
from pathlib import Path

import torch
import triton
from triton.experimental import autodiff

from sparse_cp import hand_vjp, sampled_loss
from ratings import load_ratings
from sparse_cp_movielens import check_gradient, differentiate, rmse


def mean_loss(users, movies, weeks, i, j, k, ratings):
    prediction = (users[i] * movies[j] * weeks[k]).sum(-1)
    return 0.5 * (prediction - ratings).square().mean()


class Trainer:
    def __init__(self, method, train, initial, batch_size, ad=autodiff):
        indices, ratings = train
        self.factors = [p.clone() for p in initial]
        self.opt = torch.optim.AdamW(self.factors, lr=0.01, weight_decay=0.01, fused=True, capturable=True)
        gradients = [torch.zeros_like(p) for p in initial]
        for p, grad in zip(self.factors, gradients):
            p.grad = grad
        generated = ad(sampled_loss) if method == "ttir_ad" else None
        if method == "inductor":
            torch_grad = torch.compile(torch.func.grad(mean_loss, argnums=(0, 1, 2)), fullgraph=True, dynamic=False)
        rank = initial[0].shape[1]
        self.graphs = {}
        for n in sorted({len(batch) for batch in ratings.split(batch_size)}):
            ids = torch.arange(n, device=ratings.device)
            output = torch.empty(n, device=ratings.device)
            seed = torch.empty_like(output)

            def step():
                idx = [col[ids] for col in indices]
                y = ratings[ids]
                if method == "inductor":
                    for p, g in zip(self.factors, torch_grad(*self.factors, *idx, y)):
                        p.grad = g
                else:
                    for g in gradients:
                        g.zero_()
                    seed.fill_(1 / n)
                    if method == "ttir_ad":
                        differentiate(generated, self.factors, idx, y, gradients, output, seed)
                    else:
                        pairs = [t for pair in zip(self.factors, gradients) for t in pair]
                        hand_vjp[(triton.cdiv(n, 16),)](*pairs, *idx, y, output, seed, N=n, R=rank, BATCH=16,
                                                       WIDTH=triton.next_power_of_2(rank), HUBER=False, num_warps=1)
                self.opt.step()

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    step()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                step()
            # These allocations are graph inputs, including the output and seed for the Triton kernels.
            self.graphs[n] = graph, ids, output, seed
        self.reset(initial)

    def reset(self, initial):
        for p, start in zip(self.factors, initial):
            p.copy_(start)
            for value in self.opt.state[p].values():
                value.zero_()

    def update(self, batch):
        graph, ids, _, _ = self.graphs[len(batch)]
        ids.copy_(batch)
        graph.replay()


def main(argv=None, methods=("ttir_ad", "hand_triton", "inductor"), ad=autodiff):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 43, 97])
    args = parser.parse_args(argv)
    if min(args.epochs, args.rounds) < 1:
        parser.error("epochs and rounds must be positive")
    train, test, _ = load_ratings(args.archive)
    indices, ratings = train
    sizes = [int(col.max()) + 1 for col in indices]
    seen = [torch.bincount(col.long(), minlength=size) > 0 for col, size in zip(indices, sizes)]
    data_rng = torch.Generator(device="cuda")
    order_rng = random.Random(17)
    names = list(methods)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "round", "first", "method", "epochs", "ms", "train_rmse", "test_rmse"])
        for seed in args.seeds:
            torch.manual_seed(seed)
            initial = [torch.randn(size, 16, device="cuda") * 0.05 for size in sizes]
            initial[-1].add_(1)
            if "ttir_ad" in methods:
                check_gradient(ad(sampled_loss), initial, train)
            trainers = {name: Trainer(name, train, initial, 2048, ad=ad) for name in names}
            example = torch.randperm(len(ratings), device="cuda")[:2048]
            for trainer in trainers.values():
                trainer.update(example)
            for trainer in trainers.values():
                for p, ref in zip(trainer.factors, trainers["inductor"].factors):
                    torch.testing.assert_close(p, ref, rtol=3e-5, atol=2e-5)
            for round_id in range(-1, args.rounds):
                order_rng.shuffle(names)
                scores = []
                for name in names:
                    trainer = trainers[name]
                    trainer.reset(initial)
                    data_rng.manual_seed(seed)
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    for _ in range(args.epochs):
                        for batch in torch.randperm(len(ratings), device="cuda", generator=data_rng).split(2048):
                            trainer.update(batch)
                    train_rmse, _ = rmse(trainer.factors, train, seen)
                    test_rmse, _ = rmse(trainer.factors, test, seen)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter_ns() - start) / 1e6
                    scores.append(test_rmse)
                    if round_id >= 0:
                        writer.writerow([seed, round_id, names[0], name, args.epochs, ms, train_rmse, test_rmse])
                if max(scores) - min(scores) > 2e-5:
                    raise AssertionError(f"Different held-out RMSE for seed {seed}: {scores}")
                f.flush()
            print(f"Completed seed {seed}, test RMSE {test_rmse:.6f}", flush=True)


if __name__ == "__main__":
    main()
