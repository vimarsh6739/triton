# Next-token sensitivity in Qwen3.5

Move one token embedding in “The capital of Italy is” toward “Spain”. One JVP computes the local change of every next-token logit. [benchmark.py](benchmark.py) runs the released Transformers text decoder and replaces the five-input Gated DeltaNet recurrence in its 18 linear-attention blocks. Q/K normalization, convolution, attention and vocabulary projection stay in Transformers. The controls use FLA's chunked JVP, a matched hand recurrence, the Hugging Face PyTorch recurrence and finite differences. [Model caller](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L488-L509)

Use the [Gated DeltaNet environment](../gated_delta_jvp/README.md), Transformers 5.5.0, Accelerate and Matplotlib. The benchmark uses the released weights in FP32, one unpadded five-token prompt per call and no KV cache.

```sh
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir /tmp/qwen35-weights
cd benchmarks/qwen_gdn_sensitivity
python benchmark.py /tmp/qwen35-weights /tmp/qwen-gdn-results --cuda-graphs
python plot.py /tmp/qwen-gdn-results /tmp/qwen-gdn-results/summary.png
# Optional whole-graph Inductor control, with its own output directory
python benchmark.py /tmp/qwen35-weights /tmp/qwen-gdn-inductor --compile-native --cuda-graphs
```

[Archived run, timings and original report](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/qwen_gdn_sensitivity).
