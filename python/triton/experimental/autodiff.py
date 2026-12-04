"""Experimental Enzyme-based automatic differentiation for Triton kernels.

This module is intentionally under ``triton.experimental``. Import paths,
argument conventions, generated IR, and runtime behavior may change without
the stability guarantees of the top-level Triton Python API.
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Iterable, Sequence, cast

from .. import knobs

__all__ = ["Const", "Duplicated", "autodiff", "fwddiff"]

_FORWARD_MODE = "ForwardMode"
_REVERSE_MODE = "ReverseModeCombined"
_WRAP = "enzyme-wrap{...}"
_DEFAULT_PIPELINES = {
    _FORWARD_MODE: f"{_WRAP},canonicalize",
    _REVERSE_MODE: f"{_WRAP},canonicalize,remove-unnecessary-enzyme-ops,canonicalize",
}


@dataclass(frozen=True)
class Duplicated:
    val: Any
    dval: Any


@dataclass(frozen=True)
class Const:
    val: Any


@dataclass(frozen=True)
class _DiffSpec:
    mode: str
    arg_names: tuple[str, ...]
    arg_activities: tuple[str, ...]
    runtime_arg_names: tuple[str, ...]
    enzyme_version: str
    tensor_shape: tuple[int, ...] | None
    keep_temps: bool
    pass_pipeline: str | None = None
    stages: tuple[str, ...] | None = None

    @property
    def ttir_stages(self) -> tuple[str, ...]:
        if self.stages is not None:
            return self.stages
        return ("differentiate",) if self.pass_pipeline is not None else ("optimize", "differentiate", "optimize")

    @property
    def pipeline(self) -> str:
        return _DEFAULT_PIPELINES[self.mode] if self.pass_pipeline is None else self.pass_pipeline

    @property
    def key_material(self) -> str:
        return repr((self.mode, self.arg_names, self.arg_activities, self.runtime_arg_names, self.enzyme_version,
                     self.tensor_shape, self.keep_temps, self.pipeline, self.ttir_stages))


def _load_enzyme():
    try:
        from enzyme_ad.jax import enzyme_call
    except ImportError as exc:
        raise RuntimeError("Triton autodiff requires an Enzyme-JAX wheel built with Triton support. "
                           "Install the wheel with 'python -m pip install /path/to/enzyme_ad-*.whl'.") from exc
    return enzyme_call


@functools.cache
def _enzyme_version() -> str:
    return version("enzyme-ad")


def _is_pointer_signature_type(ty: str) -> bool:
    return ty.startswith("*")


def _pointer_element_type(ty: str) -> str:
    if not _is_pointer_signature_type(ty):
        raise TypeError(f"Expected a pointer signature type, got {ty!r}")
    return ty[1:]


def _tensor_shape_text(shape: Sequence[int]) -> str:
    return "".join(f"{dim}x" for dim in shape)


def _infer_tensor_shape(ttir: str, element_ty: str, explicit_shape: tuple[int, ...] | None) -> tuple[int, ...]:
    if explicit_shape is not None:
        return explicit_shape

    pattern = re.compile(rf"tensor<([0-9]+(?:x[0-9]+)*)x{re.escape(element_ty)}>")
    if match := pattern.search(ttir):
        return tuple(int(dim) for dim in match.group(1).split("x"))

    raise RuntimeError(
        f"Unable to infer tensor shape for pointer element type {element_ty!r}; pass tensor_shape=... to fwddiff().")


def _stablehlo_type(signature_ty: str, ttir: str, tensor_shape: tuple[int, ...] | None) -> str:
    if _is_pointer_signature_type(signature_ty):
        element_ty = _pointer_element_type(signature_ty)
        shape = _infer_tensor_shape(ttir, element_ty, tensor_shape)
        return f"tensor<{_tensor_shape_text(shape)}{element_ty}>"
    return f"tensor<{signature_ty}>"


def _module_body(ttir: str) -> str:
    module_match = re.search(r"\bmodule\b[^{]*\{", ttir)
    if module_match is None:
        raise RuntimeError("Expected TTIR to contain a top-level module")

    open_brace = ttir.find("{", module_match.start())
    depth = 0
    for idx in range(open_brace, len(ttir)):
        char = ttir[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return ttir[open_brace + 1:idx]
    raise RuntimeError("Could not find the end of the top-level TTIR module")


def _build_enzyme_module(
    ttir: str,
    entry_name: str,
    signature: Sequence[str],
    spec: _DiffSpec,
    arg_activities: Sequence[str],
) -> tuple[str, str]:
    if len(arg_activities) != len(signature):
        raise RuntimeError("Triton autodiff activity/signature mismatch: "
                           f"got {len(arg_activities)} activities for {len(signature)} TTIR arguments")
    if spec.mode == _REVERSE_MODE:
        for ty, activity in zip(signature, arg_activities):
            if activity != "enzyme_const" and not _is_pointer_signature_type(ty):
                raise TypeError("Triton reverse mode supports Duplicated only for pointer arguments. "
                                "Use Const for scalar arguments.")
        # Differentiate the TTIR entry directly. The call wrapper supports forward mode only.
        diff_name = _derivative_func_name(spec.mode, entry_name)
        pass_arg = f"infn={entry_name} outfn={diff_name} argTys={','.join(arg_activities)} mode={spec.mode}"
        return ttir, pass_arg

    stablehlo_types = [_stablehlo_type(ty, ttir, spec.tensor_shape) for ty in signature]
    pointer_arg_indices = [idx for idx, ty in enumerate(signature) if _is_pointer_signature_type(ty)]
    if not pointer_arg_indices:
        raise RuntimeError("fwddiff expected at least one pointer argument to model Triton memory results")

    ret_activities = [arg_activities[idx] for idx in pointer_arg_indices]
    arg_activity_text = ",".join(arg_activities)
    ret_activity_text = ",".join(ret_activities)
    pass_arg = f"infn=main outfn= argTys={arg_activity_text} retTys={ret_activity_text} mode={spec.mode}"

    args = ", ".join(f"%arg{idx}: {ty}" for idx, ty in enumerate(stablehlo_types))
    operands = ", ".join(f"%arg{idx}" for idx in range(len(signature)))
    result_types = [stablehlo_types[idx] for idx in pointer_arg_indices]
    result_type_text = ", ".join(result_types)
    result_bind = f"%0:{len(result_types)}" if len(result_types) != 1 else "%0"
    result_refs = ", ".join(f"%0#{idx}" for idx in range(len(result_types)))
    if len(result_types) == 1:
        result_refs = "%0"

    aliases = ", ".join("#stablehlo.output_operand_alias<"
                        f"output_tuple_indices = [{result_idx}], "
                        f"operand_index = {operand_idx}, operand_tuple_indices = []>"
                        for result_idx, operand_idx in enumerate(pointer_arg_indices))

    body = _module_body(ttir)
    wrapper = f"""module {{
  enzymexla_tt_ext.module @{entry_name}_tt {{
    builtin.module @{entry_name}_inner {{
{body}
    }}
  }}
  func.func @main({args}) -> ({result_type_text}) {{
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    {result_bind} = enzymexla_tt_ext.call @{entry_name}_tt::@{entry_name}_inner::@{entry_name} clusters in(%c1, %c1, %c1) blocks in(%c1, %c1, %c1) ({operands}) <{{output_operand_aliases = [{aliases}]}}> : ({", ".join(stablehlo_types)}) -> ({result_type_text})
    return {result_refs} : {result_type_text}
  }}
}}
"""
    return wrapper, pass_arg


def _find_tt_func(text: str, func_name: str) -> str:
    pattern = re.compile(rf"\btt\.func(?:\s+(?:public|private))?\s+@{re.escape(func_name)}\b")
    match = pattern.search(text)
    if match is None:
        raise RuntimeError(f"Enzyme output did not contain expected differentiated function @{func_name}")

    line_end = text.find("\n", match.start())
    if line_end == -1:
        raise RuntimeError(f"Could not parse differentiated function @{func_name}")
    body_open = text.rfind("{", match.start(), line_end)
    if body_open == -1:
        raise RuntimeError(f"Could not find body for differentiated function @{func_name}")

    depth = 0
    for idx in range(body_open, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[match.start():idx + 1]
    raise RuntimeError(f"Could not find end of differentiated function @{func_name}")


def _make_public(func_text: str) -> str:
    first_line_end = func_text.find("\n")
    if first_line_end == -1:
        first_line_end = len(func_text)
    first_line = func_text[:first_line_end]
    rest = func_text[first_line_end:]
    first_line = re.sub(r"\btt\.func\s+private\s+@", "tt.func public @", first_line, count=1)
    first_line = re.sub(r"\btt\.func\s+@", "tt.func public @", first_line, count=1)
    return first_line + rest


def _derivative_func_name(mode: str, entry_name: str) -> str:
    if mode == _FORWARD_MODE:
        return f"fwddiffe{entry_name}"
    if mode == _REVERSE_MODE:
        return f"revdiffe{entry_name}"
    raise ValueError(f"Unsupported Triton autodiff mode {mode!r}")


def _write_temp_mlir(text: str, prefix: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", prefix=prefix, delete=False) as handle:
        handle.write(text)
        return handle.name


def _optimize_ttir(mod):
    from triton._C.libtriton import ir, passes

    pm = ir.pass_manager(mod.context)
    passes.common.add_inliner(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_combine(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.common.add_sccp(pm)
    passes.common.add_licm(pm)
    passes.ttir.add_triton_licm(pm)
    passes.ttir.add_loop_aware_cse(pm)
    passes.ttir.add_loop_unroll(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    pm.run(mod, "ttir-ad-optimizations")


def _differentiate_ttir_module(mod, spec: _DiffSpec):
    for stage in spec.ttir_stages:
        if stage == "differentiate":
            # Extraction inside _run_enzyme makes the derivative the public entry.
            mod = _run_enzyme(mod, spec)
        elif stage == "optimize":
            _optimize_ttir(mod)
        else:
            raise ValueError(f"Unknown TTIR stage {stage!r}")
    return mod


def _run_enzyme(mod, spec: _DiffSpec):
    from triton._C.libtriton import ir  # pyright: ignore[reportAttributeAccessIssue]

    ttir = mod.str_nodebug()
    entry_name = mod.get_entry_func_name()
    signature = mod.get_function_signature(mod.get_function(entry_name))
    activity_by_name = dict(zip(spec.arg_names, spec.arg_activities))
    try:
        arg_activities = tuple(activity_by_name[name] for name in spec.runtime_arg_names)
    except KeyError as exc:
        raise RuntimeError(f"Missing Triton autodiff activity for kernel argument {exc.args[0]!r}") from exc
    wrapper, pass_arg = _build_enzyme_module(ttir, entry_name, signature, spec, arg_activities)
    if spec.keep_temps:
        _write_temp_mlir(wrapper, "triton-enzyme-in-")
    enzyme_call = _load_enzyme()
    pipeline = spec.pipeline.replace(_WRAP, f"enzyme-wrap{{{pass_arg}}}")
    try:
        _, output = enzyme_call.run_pass_pipeline([], wrapper, pipeline)
    except ValueError as exc:
        raise RuntimeError(f"Enzyme-JAX failed while differentiating Triton TTIR:\n{exc}") from exc

    diff_name = _derivative_func_name(spec.mode, entry_name)
    diff_func = _make_public(_find_tt_func(output, diff_name))
    # Keep the location aliases used by the extracted function.
    locations = "\n".join(line for line in output.splitlines() if line.startswith("#loc"))
    diff_module = f"module {{\n{diff_func}\n}}\n{locations}\n"
    out_path = _write_temp_mlir(diff_module, "triton-enzyme-out-")
    try:
        parsed = ir.parse_mlir_module(out_path, mod.context)
        parsed.context = mod.context
        if not parsed.verify():
            raise RuntimeError("Triton autodiff produced invalid TTIR")
        return parsed
    finally:
        if not spec.keep_temps:
            os.unlink(out_path)


def _pipeline_cache_key(spec: _DiffSpec) -> tuple[str, str]:
    source = Path(__file__).read_text()
    key = f"triton-autodiff:{spec.key_material}:{source}"
    return key, hashlib.sha256(key.encode("utf-8")).hexdigest()


def _compose_pipeline_hook(previous_hook: knobs.PipelineStagesHook | None, spec: _DiffSpec) -> knobs.PipelineStagesHook:

    def autodiff_stages_hook(
        self: object | None = None,
        stages: knobs.PipelineStages | None = None,
        options: Any = None,
        language: Any = None,
        capability: Any = None,
    ) -> tuple[str, str] | None:
        key, digest = _pipeline_cache_key(spec)
        if stages is None:
            if not all(arg is None for arg in (options, language, capability)):
                raise TypeError("Triton autodiff stage hook expected stages when pipeline metadata is provided")
            if previous_hook is None:
                return key, digest
            previous_key, previous_digest = previous_hook()
            combined_key = previous_key + key
            combined_digest = hashlib.sha256((previous_digest + digest).encode("utf-8")).hexdigest()
            return combined_key, combined_digest

        if previous_hook is not None:
            previous_hook(self, stages, options, language, capability)

        original_ttir = stages.get("ttir")
        if original_ttir is None:
            return key, digest

        def custom_ttir(src: Any, metadata: dict[str, Any]) -> Any:
            mod = original_ttir(src, metadata)
            return _differentiate_ttir_module(mod, spec)

        stages["ttir"] = custom_ttir
        return key, digest

    return cast(knobs.PipelineStagesHook, autodiff_stages_hook)


@contextmanager
def _autodiff_pipeline(spec: _DiffSpec):
    previous_hook = knobs.runtime.add_stages_inspection_hook
    knobs.runtime.add_stages_inspection_hook = _compose_pipeline_hook(previous_hook, spec)
    try:
        yield
    finally:
        knobs.runtime.add_stages_inspection_hook = previous_hook


def _flatten_arg(arg: Any, configured_activity: str | None) -> tuple[Any, tuple[Any, ...], str]:
    if isinstance(arg, Duplicated):
        return arg.val, (arg.val, arg.dval), "enzyme_dup"
    if isinstance(arg, Const):
        return arg.val, (arg.val, ), "enzyme_const"

    if configured_activity == "enzyme_const":
        return arg, (arg, ), "enzyme_const"
    if configured_activity == "enzyme_dup":
        raise TypeError("Active Triton autodiff arguments must be wrapped as "
                        "triton.experimental.Duplicated(primal, derivative)")

    if hasattr(arg, "data_ptr") and hasattr(arg, "dtype"):
        raise TypeError("Tensor arguments to Triton autodiff must be wrapped as "
                        "triton.experimental.Duplicated(primal, derivative) or triton.experimental.Const(value)")
    return arg, (arg, ), "enzyme_const"


def _normalize_activity(activity: str | None) -> str | None:
    if activity is None:
        return None
    aliases = {
        "dup": "enzyme_dup",
        "duplicated": "enzyme_dup",
        "active": "enzyme_dup",
        "enzyme_dup": "enzyme_dup",
        "const": "enzyme_const",
        "constant": "enzyme_const",
        "enzyme_const": "enzyme_const",
    }
    try:
        return aliases[activity]
    except KeyError as exc:
        raise ValueError(f"Unknown Triton autodiff activity {activity!r}") from exc


def _normalize_activities(arg_activities: Iterable[str | None] | None) -> tuple[str | None, ...] | None:
    if arg_activities is None:
        return None
    return tuple(_normalize_activity(activity) for activity in arg_activities)


class _AutodiffKernel:

    def __init__(self, kernel, *, mode: str = _REVERSE_MODE, arg_activities: Iterable[str | None] | None = None,
                 tensor_shape: int | Sequence[int] | None = None, keep_temps: bool = False, pass_pipeline: str | None = None,
                 stages: tuple[str, ...] | None = None):
        self._kernel = kernel
        if mode not in (_FORWARD_MODE, _REVERSE_MODE):
            raise ValueError(f"Unsupported Triton autodiff mode {mode!r}. "
                             "Use 'ForwardMode' or 'ReverseModeCombined'.")
        self._mode = mode
        if pass_pipeline is not None:
            if not isinstance(pass_pipeline, str):
                raise TypeError("pass_pipeline must be an MLIR pass pipeline string")
            if pass_pipeline.count(_WRAP) != 1:
                raise ValueError(f"pass_pipeline must contain exactly one {_WRAP}")
        self._stages = stages
        self._pass_pipeline = pass_pipeline
        self._configured_arg_activities = _normalize_activities(arg_activities)
        if isinstance(tensor_shape, int):
            self._tensor_shape = (tensor_shape, )
        elif tensor_shape is None:
            self._tensor_shape = None
        else:
            self._tensor_shape = tuple(tensor_shape)
        self._keep_temps = keep_temps
        functools.update_wrapper(self, kernel, updated=())  # pyright: ignore[reportArgumentType]

    @property
    def primal(self):
        return self._kernel

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def _flatten_args(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any], dict[str, Any], dict[str, tuple[Any, ...]], tuple[str, ...], tuple[
            str, ...]]:
        if self._configured_arg_activities is not None and len(self._configured_arg_activities) != len(args):
            raise TypeError(
                f"Expected {len(self._configured_arg_activities)} runtime arguments for configured autodiff "
                f"activities, got {len(args)}")

        arg_names = tuple(self._kernel.arg_names)
        kernel_arg_names = set(arg_names)
        kernel_kwargs = {name: value for name, value in kwargs.items() if name in kernel_arg_names}
        compile_kwargs = {name: value for name, value in kwargs.items() if name not in kernel_arg_names}
        bound = self._kernel.signature.bind(*args, **kernel_kwargs)
        bound.apply_defaults()

        flat_args_by_name = {}
        activities = []
        for idx, name in enumerate(arg_names):
            arg = bound.arguments[name]
            configured = None
            if self._configured_arg_activities is not None and idx < len(args):
                configured = self._configured_arg_activities[idx]
            compile_arg, flat_args, activity = _flatten_arg(arg, configured)
            bound.arguments[name] = compile_arg
            flat_args_by_name[name] = flat_args
            activities.append(activity)
        compile_kwargs.update(bound.kwargs)
        primal_bound_args = dict(bound.arguments)
        return bound.args, compile_kwargs, primal_bound_args, flat_args_by_name, arg_names, tuple(activities)

    @staticmethod
    def _patch_launcher_signature(
        kernel,
        activity_by_name: dict[str, str],
        expected_runtime_arg_names: tuple[str, ...],
    ) -> tuple[str, ...]:
        primal_signature = getattr(kernel.src, "_triton_autodiff_primal_signature", None)
        if primal_signature is None:
            primal_signature = dict(kernel.src.signature)
            kernel.src._triton_autodiff_primal_signature = primal_signature

        expanded = []
        runtime_arg_names = []
        for name, ty in primal_signature.items():
            if ty == "constexpr":
                continue
            runtime_arg_names.append(name)
            activity = activity_by_name[name]
            expanded.append(ty)
            if activity == "enzyme_dup":
                expanded.append(ty)
        runtime_arg_names = tuple(runtime_arg_names)
        if runtime_arg_names != expected_runtime_arg_names:
            raise RuntimeError("Triton autodiff specialization mismatch between the JIT binder and compiled source: "
                               f"{expected_runtime_arg_names!r} != {runtime_arg_names!r}")
        kernel.src.signature = {idx: ty for idx, ty in enumerate(expanded)}
        return runtime_arg_names

    def run(self, *args, grid, warmup, **kwargs):
        from ..runtime.driver import driver

        _load_enzyme()
        compile_args, compile_kwargs, bound_args, flat_args_by_name, arg_names, activities = self._flatten_args(
            args, kwargs)
        device = driver.active.get_current_device()
        # Reuse the same binder as JITFunction.run so arguments specialized to
        # constexpr values are omitted from both Enzyme activities and launch arguments.
        *_, binder = self._kernel.device_caches[device]
        _, specialization, _ = binder(*compile_args, **compile_kwargs)
        runtime_arg_names = tuple(name for name, specialized in zip(arg_names, specialization)
                                  if specialized[0] != "constexpr")
        if self._mode == _REVERSE_MODE:
            for name, activity in zip(arg_names, activities):
                if activity != "enzyme_const" and name not in runtime_arg_names:
                    raise TypeError(
                        f"Triton reverse mode cannot differentiate constexpr argument {name!r}. Use Const instead.")
        spec = _DiffSpec(
            mode=self._mode,
            arg_names=arg_names,
            arg_activities=activities,
            runtime_arg_names=runtime_arg_names,
            enzyme_version=_enzyme_version(),
            tensor_shape=self._tensor_shape,
            keep_temps=self._keep_temps,
            pass_pipeline=self._pass_pipeline,
            stages=self._stages,
        )

        with _autodiff_pipeline(spec):
            kernel = self._kernel.run(*compile_args, grid=grid, warmup=True, **compile_kwargs)
        activity_by_name = dict(zip(arg_names, activities))
        runtime_arg_names = self._patch_launcher_signature(kernel, activity_by_name, runtime_arg_names)

        if warmup:
            return kernel

        if callable(grid):
            grid = grid(bound_args)
        grid = cast(Sequence[int], grid)
        grid_size = len(grid)
        grid_0 = grid[0]
        grid_1 = grid[1] if grid_size > 1 else 1
        grid_2 = grid[2] if grid_size > 2 else 1

        active_driver = cast(Any, driver.active)
        device = active_driver.get_current_device()
        stream = active_driver.get_current_stream(device)
        launch_metadata = kernel.launch_metadata(grid, stream, *bound_args.values())
        launch_args = []
        for name in runtime_arg_names:
            launch_args.extend(flat_args_by_name[name])
        kernel.run(grid_0, grid_1, grid_2, stream, kernel.function, kernel.packed_metadata, launch_metadata,
                   knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *launch_args)
        return kernel

    def warmup(self, *args, grid, **kwargs):
        return self.run(*args, grid=grid, warmup=True, **kwargs)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(*args, grid=grid, warmup=False, **kwargs)


def autodiff(kernel=None, *, mode: str = _REVERSE_MODE, arg_activities: Iterable[str | None] | None = None,
             tensor_shape: int | Sequence[int] | None = None, keep_temps: bool = False, pass_pipeline: str | None = None):
    """Differentiate a kernel. The default mode is ``ReverseModeCombined``.

    Use this function as a decorator or pass a JIT kernel directly.
    The mode must be ``ForwardMode`` or ``ReverseModeCombined``.
    In reverse mode, use ``Duplicated(primal, gradient)`` for each active pointer.
    Initialize input gradients to zero unless you want to add to existing gradients.
    Set output gradients to the required seeds before each launch.
    The kernel adds input gradients and clears output seeds at stored addresses.
    Use ``Const(value)`` for scalar arguments and inactive pointers in reverse mode.
    By default Triton optimizes the primal and the public derivative TTIR.
    To replace this sequence, pass an Enzyme-JAX MLIR pipeline
    string with ``enzyme-wrap{...}`` at the point where AD should run. Triton
    fills in the entry, mode and argument activities for each specialization.
    """

    def decorator(fn):
        return _AutodiffKernel(
            fn,
            mode=mode,
            arg_activities=arg_activities,
            tensor_shape=tensor_shape,
            keep_temps=keep_temps,
            pass_pipeline=pass_pipeline,
        )

    if kernel is None:
        return decorator
    return decorator(kernel)


def fwddiff(kernel=None, **kwargs):
    """Differentiate a kernel in ``ForwardMode``.

    Use this function as a decorator or pass a JIT kernel directly.
    Use ``Duplicated(primal, tangent)`` for each active argument.
    This accepts the same ``pass_pipeline`` option as ``autodiff``.
    """
    return autodiff(kernel, mode=_FORWARD_MODE, **kwargs)
