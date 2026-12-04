"""Build one derivative per benchmark variant, with identical compiler stages across workloads."""
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile


PLACEMENTS = ("none", "pre", "post", "both")


def _optimize_module(source):
    from triton._C.libtriton import ir
    from triton.experimental.autodiff import _optimize_ttir

    context = ir.context()
    ir.load_dialects(context)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.ttir"
        path.write_text(source)
        module = ir.parse_mlir_module(str(path), context)
        module.context = context
        _optimize_ttir(module)
        return module.str_nodebug()


@dataclass(frozen=True)
class Pipeline:
    placement: str

    def __post_init__(self):
        if self.placement not in PLACEMENTS:
            raise ValueError(f"Unknown placement {self.placement!r}")

    @property
    def before(self):
        return self.placement in ("pre", "both")

    @property
    def after(self):
        return self.placement in ("post", "both")

    @property
    def stages(self):
        pre = ("optimize",) if self.before else ()
        post = ("optimize",) if self.after else ()
        return pre + ("differentiate",) + post

    def autodiff(self, kernel, **options):
        from triton.experimental.autodiff import _AutodiffKernel

        return _AutodiffKernel(kernel, stages=self.stages, **options)

    def fwddiff(self, kernel, **options):
        return self.autodiff(kernel, mode="ForwardMode", **options)

    def _helper(self, source, differentiate, entry):
        from triton.experimental.autodiff import _find_tt_func, _make_public

        if self.before:
            source = _optimize_module(source)
        derived = differentiate(source)
        if not self.after:
            return derived
        helper = _find_tt_func(derived, entry)
        locations = "\n".join(line for line in derived.splitlines() if line.startswith("#loc"))
        public = _make_public(helper)
        isolated = _optimize_module("module {\n" + public + "\n}\n" + locations)
        if "tt.func private @" in helper:
            isolated = isolated.replace("tt.func public @" + entry + "(", "tt.func private @" + entry + "(", 1)
        return isolated

    def external(self, opt, source, flags, entry):
        def differentiate(module):
            return subprocess.check_output([str(opt), *flags], input=module, text=True)

        return self._helper(source, differentiate, entry)

    def enzyme(self, source, pipeline_string, entry):
        from enzyme_ad.jax import enzyme_call

        def differentiate(module):
            return enzyme_call.run_pass_pipeline([], module, pipeline_string)[1]

        return self._helper(source, differentiate, entry)
