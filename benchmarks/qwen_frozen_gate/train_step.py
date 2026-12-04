"""Time one supervised text-adapter update on the released Qwen3.5-0.8B."""

import argparse
import csv
import hashlib
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import triton
from fla.modules.norm.fused_norm_gate import FusedRMSNormGated, layer_norm_gated_bwd, layer_norm_gated_fwd
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from benchmark import hand_frozen, same_schedule_without_dw


class FrozenNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, eps, mode, executable, audit):
        if w.requires_grad or not (x.is_contiguous() and g.is_contiguous() and w.is_contiguous()):
            raise ValueError('This pullback requires contiguous activations and a frozen norm weight')
        if x.ndim != 2 or x.shape != g.shape or x.shape[1] != 128 or w.shape != (128,):
            raise ValueError('Expected two matrices of width 128 and one scale vector')
        if any(v.dtype != torch.bfloat16 for v in (x, g, w)):
            raise ValueError('Expected Qwen BF16 activations and scale')
        y, _, rstd, _ = layer_norm_gated_fwd(x, g, w, None, activation='silu', eps=eps, is_rms_norm=True)
        ctx.save_for_backward(x, g, w, rstd)
        ctx.options = (eps, mode, executable, audit)
        return y

    @staticmethod
    def backward(ctx, seed):
        x, g, w, rstd = ctx.saved_tensors
        eps, mode, exe, audit = ctx.options
        dy = seed.contiguous()
        rows, width = x.shape
        grid = (triton.cdiv(rows, 16), 1, 1)
        dx, dg = torch.empty_like(x), torch.empty_like(g)
        if mode == 'ad':
            # The replay primal output argument is dead after writeback specialization.
            exe[grid](x, dx, g, dg, dy, dy, w, rstd, eps, rows)
        elif mode == 'hand':
            hand_frozen[grid](x, g, w, dy, rstd, dx, dg, rows, D=width, BT=16, num_warps=4)
        elif mode == 'stock-frozen':
            same_schedule_without_dw(x, g, w, dy, rstd, dx, dg)
        else:
            raise ValueError(f'Unknown frozen RMSNorm implementation {mode}')
        if audit is not None:
            records, layer = audit
            stock_x, stock_g, *_ = layer_norm_gated_bwd(dy, x, g, w, None, activation='silu',
                                                        eps=eps, rstd=rstd, is_rms_norm=True)
            for name, new, ref in [('dx', dx, stock_x), ('dg', dg, stock_g)]:
                rel, maximum = tensor_error(new, ref)
                records.append((mode, layer, name, rel, maximum, torch.count_nonzero(new != ref).item(), new.numel()))
        return dx, dg, None, None, None, None, None


@contextmanager
def gates(mode, exe, audit=None):
    if mode in ('stock', 'stock-repeat'):
        yield
        return

    def apply(module, x, g):
        if module.weight.requires_grad or module.bias is not None or module.activation not in ('swish', 'silu'):
            raise ValueError('Expected a SiLU-gated RMSNorm with a frozen scale and no bias')
        detail = None if audit is None else (audit[0], audit[1][id(module)])
        return FrozenNorm.apply(x.contiguous(), g.contiguous(), module.weight, module.eps, mode, exe, detail)
    with patch.object(FusedRMSNormGated, 'forward', apply):
        yield


def make_batch(tokenizer, records):
    inputs, labels = [], []
    for record in records:
        messages = [{'role': 'user', 'content': record['question']}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # Teach the provided worked solution and stop token. Prompt tokens receive no loss.
        prefix = tokenizer(prompt, add_special_tokens=False).input_ids
        answer = tokenizer(record['answer'], add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
        inputs.append(prefix + answer)
        labels.append([-100] * len(prefix) + answer)
    length = max(map(len, inputs))

    def pad(seqs, fill):
        return torch.tensor([s + [fill] * (length - len(s)) for s in seqs], dtype=torch.long, device='cuda')
    return {'input_ids': pad(inputs, tokenizer.pad_token_id), 'labels': pad(labels, -100),
            'attention_mask': pad([[1] * len(s) for s in inputs], 0)}


def load_training_data(path, batch_size):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465':
        with path.open() as source:
            records = [json.loads(next(source)) for _ in range(2 * batch_size)]
        return 'GSM8K', records[:batch_size], records[batch_size:]
    if digest == '76d64120a2ab20eb85d6b22bdced5b1ec638a6213a97004741006745c92489ef':
        import duckdb
        # First two single-turn Coding examples with 2048-2560 tokens, in dataset order.
        ids = ('6e2321dc9fcddb103aa3e04260a74266c33e8e764477ae4076d048c4fe633931',
               'a9daff435f5c58dae36030b17f0c3100eff1fcc18e568c3d94b890036f44c7f6')
        rows = duckdb.read_parquet(str(path)).project('prompt_id, messages')
        picked = {uid: {'question': msg[0]['content'], 'answer': msg[1]['content']}
                  for uid, msg in rows.fetchall() if uid in ids}
        return 'No Robots', [picked[ids[0]]], [picked[ids[1]]]
    raise ValueError('Expected the pinned GSM8K JSONL or No Robots Parquet training split')


def tensor_error(value, ref):
    d = value.float() - ref.float()
    return (torch.linalg.vector_norm(d).item() / max(torch.linalg.vector_norm(ref.float()).item(), 1e-12),
            d.abs().amax().item())


def capture_state(params, opt):
    # Fused AdamW stores the first two moments and a device step counter per trainable parameter.
    live = params + [opt.state[p][k] for p in params for k in ('exp_avg', 'exp_avg_sq', 'step')]
    copies = [v.detach().clone() for v in live]

    def restore():
        with torch.no_grad():
            torch._foreach_copy_(live, copies)
        opt.zero_grad(set_to_none=True)
    return restore, copies[:len(params)]


def main(argv=None, method=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('data', type=Path, help="GSM8K train.jsonl or No Robots train_sft Parquet")
    parser.add_argument('ttir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeat', type=int, default=17)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=804)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.weights / 'model.safetensors-00001-of-00001.safetensors').open('rb') as shard:
        if hashlib.file_digest(shard, 'sha256').hexdigest() != '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696':
            raise ValueError('Expected the pinned Qwen3.5-0.8B checkpoint')
    torch.manual_seed(args.seed)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(args.weights, dtype=torch.bfloat16,
                                                            device_map={'': 'cuda:0'}, attn_implementation='sdpa', local_files_only=True)
    # Restrict adapters to the language decoder's linear layers. The vision tower is idle on this text batch.
    target = r'.*language_model\.layers\.\d+\.(linear_attn|self_attn|mlp)\.(in_proj_[a-z]+|out_proj|[qkvo]_proj|gate_proj|up_proj|down_proj)'
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0., target_modules=target,
                                             bias='none')).train()
    norms = [m for m in model.modules() if isinstance(m, FusedRMSNormGated)]
    if len(norms) != 18 or any(m.weight.requires_grad for m in norms):
        raise RuntimeError(f'Expected 18 native FLA frozen gates in Qwen3.5-0.8B, found {len(norms)}')
    named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named_params]
    opt = torch.optim.AdamW(params, lr=1.e-4, fused=True)
    tok = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    dataset, warm_records, timed_records = load_training_data(args.data, args.batch_size)
    warmup = make_batch(tok, warm_records)
    batch = make_batch(tok, timed_records)
    exe = None if method == 'stock' else triton.compile(str(args.ttir), options={'num_warps': 4})

    def step(inputs):
        opt.zero_grad(set_to_none=True)
        out = model(**inputs, use_cache=False)
        out.loss.backward()
        opt.step()
        return out

    # Seed Adam's moments and the zero-initialized B adapters using an actual upstream update.
    calls = []
    handles = [m.register_forward_hook(lambda module, ins, out: calls.append(tuple(out.shape))) for m in norms]
    step(warmup)
    for h in handles:
        h.remove()
    assert len(calls) == len(norms) and all(p.grad is not None for p in params)
    restore, initial = capture_state(params, opt)
    print('adapter parameters', len(params), sum(p.numel() for p in params), 'gates', len(norms),
          'batch', tuple(batch['input_ids'].shape), 'supervised', (batch['labels'] != -100).sum().item(), flush=True)

    modes = [method] if method is not None else ['stock', 'stock-frozen', 'hand', 'ad']

    def vector(parts):
        return torch.cat([p.detach().float().reshape(-1) for p in parts])
    references = {}
    tensor_checks = []
    quality = []
    gate_checks = []
    layer_names = {id(m): name for name, m in model.named_modules() if isinstance(m, FusedRMSNormGated)}
    check_modes = dict.fromkeys(['stock', 'stock-repeat', *modes])
    for mode in check_modes:
        restore()
        with gates(mode, exe, (gate_checks, layer_names)):
            out = step(batch)
        checks = {'loss': out.loss.detach().reshape(1), 'logits': out.logits.detach(),
                  'gradient': vector([p.grad for p in params]),
                  'update': vector([p.detach() - v for p, v in zip(params, initial)])}
        with torch.no_grad(), gates(mode, exe):
            checks['updated_logits'] = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                             use_cache=False).logits
        for name, val in checks.items():
            if mode == 'stock':
                references[name] = val.detach().clone()
            if not torch.isfinite(val).all():
                raise ValueError(f'{mode} produced nonfinite {name}')
            rel, mx = tensor_error(val, references[name])
            quality.append((mode, name, rel, mx, float(out.loss.detach())))
        for name in ('gradient', 'update'):
            actual_chunks = checks[name].split([p.numel() for p in params])
            reference_chunks = references[name].split([p.numel() for p in params])
            for (parameter, _), value, reference_piece in zip(named_params, actual_chunks, reference_chunks):
                rel, mx = tensor_error(value, reference_piece)
                tensor_checks.append((mode, name, parameter, rel, mx))
        print('quality', mode, quality[-5:], flush=True)
        del out, checks
    with (args.output / 'quality.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(('mode', 'quantity', 'relative_l2', 'max_absolute', 'loss'))
        w.writerows(quality)
    with (args.output / 'adapters.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(('mode', 'quantity', 'parameter', 'relative_l2', 'max_absolute'))
        w.writerows(tensor_checks)
    with (args.output / 'gate-gradients.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(('mode', 'layer', 'gradient', 'relative_l2', 'max_absolute', 'unequal_values', 'values'))
        w.writerows(gate_checks)
    failures = [(mode, name, rel) for mode, name, rel, _, _ in quality if rel >= .025]
    if failures:
        print('Full-step checks above 0.025 relative L2; these timings are diagnostic:', failures, flush=True)

    rng = random.Random(args.seed)
    timings = {m: [] for m in modes}
    with (args.output / 'steps.csv').open('w') as f:
        rec = csv.writer(f, lineterminator='\n')
        rec.writerow(('round', 'mode', 'wall_ms', 'cuda_ms', 'loss'))
        for i in range(args.repeat + 3):
            rng.shuffle(modes)
            for mode in modes:
                restore()
                with gates(mode, exe):
                    t0, t1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    t0.record()
                    out = step(batch)
                    t1.record()
                    t1.synchronize()
                    elapsed = (time.perf_counter() - start) * 1000
                    device_ms = t0.elapsed_time(t1)
                if i >= 3:
                    timings[mode].append(elapsed)
                    rec.writerow((i - 3, mode, elapsed, device_ms, float(out.loss.detach())))
                del out
            f.flush()
    print({m: median(v) for m, v in timings.items()}, flush=True)
    metadata = dict(dataset=dataset, quality_failures=failures, model='Qwen/Qwen3.5-0.8B', model_sha='2fc06364715b967f1860aea9cf38778875588b17',
                    batch=list(batch['input_ids'].shape), supervised_tokens=(batch['labels'] != -100).sum().item(),
                    warmup_shape=list(warmup['input_ids'].shape), seed=args.seed,
                    native_gates=len(norms), adapter_tensors=len(params), trainable_parameters=sum(p.numel() for p in params),
                    device=torch.cuda.get_device_name(), torch_version=torch.__version__, median_wall_ms={m: median(v) for m, v in timings.items()})
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
