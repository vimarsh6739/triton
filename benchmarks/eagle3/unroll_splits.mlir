// The split merge has one loop with a compile-time limit of four iterations.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.consumed}) {
    %loops = transform.structured.match ops{["scf.for"]} in %root : (!transform.any_op) -> !transform.any_op
    %four = transform.param.constant 4 : i32 -> !transform.param<i32>
    transform.annotate %loops "tt.loop_unroll_factor" = %four : !transform.any_op, !transform.param<i32>
    %unrolled = transform.apply_registered_pass "triton-loop-unroll" to %root : (!transform.any_op) -> !transform.any_op
    %clean = transform.apply_registered_pass "canonicalize" to %unrolled : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
