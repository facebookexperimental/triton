// Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#ifndef TRITONNVIDIAGPU_OPS
#define TRITONNVIDIAGPU_OPS

include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUDialect.td"
include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUAttrDefs.td"
include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUOpInterfaces.td"
include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUTypes.td"
include "mlir/Dialect/Arith/IR/ArithBase.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonAttrDefs.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "triton/Dialect/Triton/IR/TritonOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypeInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUMemoryEffects.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td" // Pure
include "mlir/Interfaces/InferTypeOpInterface.td" // SameOperandsAndResultType
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td" // ReturnLike

def GlobalMemory : Resource<"::mlir::triton::GlobalMemory">;
def TensorMemory : Resource<"::mlir::triton::nvidia_gpu::TensorMemory">;

class TTNG_Op<string mnemonic, list<Trait> traits = []>
    : Op<TritonNvidiaGPU_Dialect, mnemonic,
         !listconcat(
             traits, [VerifyTensorLayoutsTrait, VerifyMemDescLayoutsTrait,
                      VerifyMixedRadixSharedAccessesTrait])> {}

def TTNG_PackedArithOperandElement
    : AnyTypeOf<[I8, F8E8M0FNU, F8E4M3FN, F8E5M2, F16, BF16, F32],
                "packed arithmetic operand element">;
def TTNG_PackedArithResultElement
    : AnyTypeOf<[F8E4M3FN, F8E5M2, F16, BF16, F32],
                "packed arithmetic result element">;

def TTNG_PackedArithOp : TTNG_Op<"packed_arith", [Pure]> {
  let summary = "Apply elementwise arithmetic using a packed PTX instruction";

  let description = [{
    Applies packed x2, mixed-precision, and FP8/FP4/UE8M0 x4 arithmetic.
    Instruction types, modifiers, and grouping are inferred from tensor types.
    FP4 uses lower-nibble-first i8 values along the inferred halved dimension.
  }];

  let arguments = (ins TTNG_PackedArithOpKindAttr:$op_kind,
      Variadic<RankedTensorOf<[TTNG_PackedArithOperandElement]>>:$operands);
  let results = (outs RankedTensorOf<[TTNG_PackedArithResultElement]>:$result);

  let assemblyFormat = [{
    $op_kind $operands attr-dict `:` functional-type($operands, $result)
  }];

  let hasVerifier = 1;
}

def TTNG_FenceAsyncSharedOp : TTNG_Op<"fence_async_shared"> {
  let arguments = (ins BoolAttr:$bCluster);

  let summary = "fence proxy async";

  let assemblyFormat = "attr-dict";

  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return ::mlir::triton::nvidia_gpu::TargetFeatures(computeCapability)
          .supportClusterOps();
    }
  }];
}

def TTNG_FenceOp : TTNG_Op<"fence"> {
  let arguments = (ins StrAttr:$scope);

  let summary = "GPU or system scope memory fence";

  let assemblyFormat = "attr-dict";

  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return computeCapability >= 70;
    }
  }];
}

def TTNG_FenceMBarrierInitReleaseClusterOp
    : TTNG_Op<"fence_mbarrier_init_release_cluster"> {
  let summary = "fence mbarrier init release.cluster";

  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return computeCapability >= 90;
    }
  }];
}

def TTNG_ClusterArriveOp : TTNG_Op<"cluster_arrive", []> {
  let arguments = (ins DefaultValuedAttr<BoolAttr, "false">:$relaxed);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def TTNG_TwoCTAPeerGatherOp
    : TTNG_Op<
          "two_cta_peer_gather", [MemoryEffects<[MemRead<SharedMemory>,
                                                 MemWrite<SharedMemory>]>]> {
  let summary = "Abstract peer gather for a dependent 2-CTA MMA operand";

  let description = [{
    Represents the cross-CTA exchange needed to reconstruct a complete logical
    tensor from two CTA-owned slices. This is an explicit operation, rather
    than hidden transformation state, because its producer-consumer edge and
    result lifetime must be visible to partition scheduling, channel creation,
    and memory planning before the concrete DSMEM protocol can be selected.
    A later pass materializes local/remote stores and synchronization.

    `src` and `result` are rank-two tensors with the same element count and
    element type. The result may have a different shape to represent the
    physical layout consumed by the dependent MMA.
  }];

  let arguments = (ins TT_Tensor:$src, I32Attr:$splitDim, I32Attr:$numCTAs);
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $src `split_dim` `=` $splitDim `num_ctas` `=` $numCTAs attr-dict
    `:` type($src) `->` type($result)
  }];
  let hasVerifier = 1;
}

def TTNG_TwoCTAPeerRelayOp
    : TTNG_Op<"two_cta_peer_relay", [MemoryEffects<[MemRead<SharedMemory>,
                                                    MemWrite<SharedMemory>]>]> {
  let summary = "Relay completion of a dependent 2-CTA peer gather";

  let description = [{
    Marks the shared-memory destination of a two-CTA peer gather for a
    dedicated one-warp relay partition. AutoWS creates an independent channel
    from the gather producer to this consumer. The post-WS materialization
    pass redirects remote DSMEM completion to that channel and lowers this op
    to publication on the MMA consumer channel. Keeping the relay as an
    explicit operation makes that otherwise synchronization-only task visible
    to partition allocation and prevents it from being folded into a compute
    partition whose other warps do not participate.
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", [MemRead<SharedMemory>]>:$src);

  let assemblyFormat = "$src attr-dict `:` type($src)";
  let hasVerifier = 1;
}

def TTNG_ClusterWaitOp : TTNG_Op<"cluster_wait", []> {
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

def TTNG_ClusterReduceOp
    : TTNG_Op<"cluster_reduce", [SingleBlock, IsolatedFromAbove,
                                 MemoryEffects<[MemRead<SharedMemory>,
                                                MemWrite<SharedMemory>]>]> {
  let summary = "Reduce a CTA-local state across a physical CTA cluster";
  let arguments = (ins Variadic<TT_Type>:$partials, I32Attr:$cluster_axis,
      I32Attr:$group_size);
  let results = (outs Variadic<TT_Type>:$results);
  let regions = (region SizedRegion<1>:$combine_op);
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def TTNG_ClusterReduceReturnOp
    : TTNG_Op<"cluster_reduce.return", [HasParent<"ClusterReduceOp">, Pure,
                                        Terminator, ReturnLike]> {
  let arguments = (ins Variadic<AnyType>:$results);
  let assemblyFormat = "$results attr-dict `:` type($results)";
}

def TTNG_ClusterSize1DOp : TTNG_Op<"cluster_size_1d", [Pure]> {
  let summary = "Returns the number of CTAs in a cluster across all dimensions";
  let description = [{
    Returns the total number of CTAs in the current cluster, equal to the
    product of the cluster dimensions across all axes. Maps to the PTX
    special register `%cluster_nctarank`.
  }];
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict";
}

def TTNG_MapToRemoteBufferOp
    : TTNG_Op<"map_to_remote_buffer", [Pure, MemDescViewTrait]> {
  let summary =
      "Map shared memory buffer to the corresponding buffer in the target CTA";
  let description = [{
    Given a shared memory buffer mem desc `src`, return a mem desc referring to the corresponding buffer in the specified
    target CTA.

    `$ctaRank` refers to the unique CTA id in a cluster acorss all dims. e.g. For a 2x4 CTA cluster, a valid CTA rank
    will be 0~7.
  }];

  let arguments = (ins TTG_MemDescType:$src, I32:$ctaRank);

  let results = (outs TTG_MemDescType:$result);

  let assemblyFormat =
      [{$src`,` $ctaRank attr-dict `:` qualified(type($src)) `->` qualified(type($result))}];

  let hasVerifier = 1;
}

def TTNG_ClusterBarrierOp : TTNG_Op<"cluster_barrier", []> {
  let arguments = (ins DefaultValuedAttr<BoolAttr, "false">:$relaxed);
  let summary = "Synchronize all warps at cluster scope";
  let description = [{
    Lowers to a cluster arrive/wait pair.

    In warp-specialized kernels, lowering wraps the barrier in a synthetic
    `ttg.warp_specialize` region so worker warps also execute a barrier outside
    existing warp-specialized code. A barrier inside `ttg.warp_specialize`
    lowers through a cluster-scoped mbarrier.
  }];
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

//
// Cluster Launch Control (CLC) Ops - Blackwell SM100+
//
def TTNG_CLCTryCancelSyncOp : TTNG_Op<"clc_try_cancel_sync"> {
  let summary = "Request cancellation of a pending cluster";
  let results = (outs TT_Tensor:$response);
  let assemblyFormat = "attr-dict `:` type($response)";
  let hasVerifier = 1;
}

def TTNG_CLCTryCancelOp
    : TTNG_Op<"clc_try_cancel", [DeclareOpInterfaceMethods<
                                    MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Issue CLC try_cancel to cancel a pending cluster";

  let description = [{
    Issues a clusterlaunchcontrol.try_cancel instruction to atomically cancel
    a pending cluster launch. The result is written asynchronously to the
    result buffer and the mbarrier is signaled on completion.

    This is used for dynamic persistent kernels on Blackwell (SM100+).

    The result buffer must be a 16-byte aligned `2xi64` shared memory memdesc.
    The mbarrier must be 8-byte aligned shared memory.
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", AsyncSharedWrite>:$result,
      Arg<TTG_MemDescType, "", BarrierSharedWrite>:$mbarrier);

  let assemblyFormat = [{
    $result `,` $mbarrier attr-dict `:` qualified(type($result)) `,` qualified(type($mbarrier))
  }];
  let hasVerifier = 1;
}

def TTNG_CLCLoadResultOp : TTNG_Op<"clc_load_result", []> {
  let summary = "Load CLC response from shared memory into registers";

  let description = [{
    Loads the 128-bit CLC response from shared memory into an i128 value.
    This allows subsequent clc_is_canceled and clc_get_program_id operations to
    operate on registers without re-reading shared memory.
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", GenericSharedRead>:$src);

  let results = (outs I128:$clcResult);

  let assemblyFormat = [{
    $src attr-dict `:` qualified(type($src)) `->` type($clcResult)
  }];
  let hasVerifier = 1;
}

def TTNG_CLCIsCanceledOp : TTNG_Op<"clc_is_canceled", [Pure]> {
  let summary = "Check if CLC response indicates successful cancellation";

  let description = [{
    Decodes the CLC response to check if a cluster was successfully
    canceled. Returns true if canceled, false otherwise.
  }];

  let arguments = (ins I128:$clcResult);

  let results = (outs I1:$is_canceled);

  let assemblyFormat = [{
    $clcResult attr-dict `:` type($clcResult) `->` type($is_canceled)
  }];
}

def TTNG_CLCGetProgramIdOp : TTNG_Op<"clc_get_program_id", [Pure]> {
  let summary = "Get program ID coordinate from CLC response";

  let description = [{
    Decodes the CLC response to get the program ID coordinate of the
    canceled cluster. The dim attribute specifies which dimension (0=x, 1=y, 2=z).
  }];

  let arguments = (ins I128:$clcResult, TT_ProgramDim:$dim);

  let results = (outs I32:$result);

  let assemblyFormat = [{
    $clcResult `,` $dim attr-dict `:` type($clcResult) `->` type($result)
  }];

  let builders = [OpBuilder<(ins "Value":$clcResult, "int":$axis), [{
      build($_builder, $_state, clcResult, ProgramIDDim(axis));
    }]>];
}

//
// High-level CLC scheduler op (barrier-free; lowered later)
//
// `clc_advance` expresses a dynamic-persistent CLC fetch WITHOUT any mbarrier /
// response buffer / phase, so pre-warp-specialization IR stays clean. It
// returns the decoded next tile directly: an `is_valid` predicate plus the (x,
// y, z) program-id coordinates. The initial tile needs no op -- it is just this
// CTA's `program_id` with is_valid = true. A later lowering pass materializes
// the response buffer + mbarrier, expands `clc_advance` into the low-level
// `clc_try_cancel` + `barrier_expect` (issue) and `wait_barrier` +
// `clc_load_result` + `clc_is_canceled` / `clc_get_program_id` (consume +
// decode), pulls the issue up to overlap the CLC latency with compute, infers
// the phase, and drops any unused coordinate (dead loop-carried value
// elimination).

def TTNG_CLCAdvanceOp
    : TTNG_Op<"clc_advance", [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let summary = "High-level CLC advance: fetch the next tile (decoded)";

  let description = [{
    Fetches the next work tile via Cluster Launch Control and returns it decoded:
    `isValid` (a tile was successfully claimed) and its (`x`, `y`, `z`)
    program-id coordinates.

    References no mbarrier or buffer -- a later lowering pass materializes them,
    splits the fetch into an (overlap-hoisted) async issue and a wait+load+decode,
    infers the phase, and drops unused coordinates. One per persistent-loop
    iteration.

    In a clustered launch, this operation represents one cluster-scoped claim.
    Lowering elects exactly one CTA to issue the request and distributes the
    response to every CTA in the cluster. `isValid` is therefore
    cluster-uniform. The (`x`, `y`, `z`) results are reconstructed for each CTA
    from the claimed cluster base and may differ along clustered dimensions.
    Which CTA issues the request is a lowering detail and is not observable in
    the operation semantics.
  }];

  let results = (outs I1:$isValid, I32:$x, I32:$y, I32:$z);

  let assemblyFormat =
      [{ attr-dict `:` type($isValid) `,` type($x) `,` type($y) `,` type($z) }];
}

//
// Token form of the CLC fetch (produced by the Stage-1 split of clc_advance)
//
// `clc_advance` is remapped to `clc_try_cancel_async` (async issue -> token) +
// `clc_read` (await the token -> decoded tile). The token is
// `!ttg.async.token`, reusing the same async-dependency model as cp.async /
// TMA, so the issue can be hoisted for overlap without introducing any
// mbarrier. A later pass materializes the token into the low-level barrier
// form.

def TTNG_CLCTryCancelAsyncOp
    : TTNG_Op<
          "clc_try_cancel_async", [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let summary = "Issue an async CLC request; returns a token (issue half)";

  let description = [{
    Issues an asynchronous Cluster Launch Control request to fetch the next work
    tile (cancelling a pending cluster). Returns only an async token; the paired
    `clc_read` awaits it and returns the decoded tile. References no mbarrier or
    buffer. Effectful (claims a pending cluster) so it is neither DCE'd nor
    hoisted out of the persistent loop.

    In a clustered launch, the token represents one cluster-scoped request.
    Exactly one CTA issues it; CTA election is a lowering detail.
  }];

  let results = (outs TTG_AsyncToken:$token);

  let assemblyFormat = [{ attr-dict `:` type($token) }];
}

def TTNG_CLCReadOp
    : TTNG_Op<"clc_read", [MemoryEffects<[MemRead<GlobalMemory>]>]> {
  let summary = "Await a CLC token and return the decoded tile (read half)";

  let description = [{
    Consumer half of the async CLC fetch started by `clc_try_cancel_async`: awaits
    the token and returns the decoded tile -- `isValid` plus the (`x`, `y`, `z`)
    program-id coordinates. References no mbarrier or buffer.

    For a cluster-scoped token, the response is distributed to every CTA in the
    cluster. `isValid` is identical for every CTA, while (`x`, `y`, `z`) are
    reconstructed per CTA from the claimed cluster base. The identity of the
    issuing CTA is not part of this operation's semantics.
  }];

  let arguments = (ins TTG_AsyncToken:$token);

  let results = (outs I1:$isValid, I32:$x, I32:$y, I32:$z);

  let assemblyFormat = [{
    $token attr-dict `:` type($token) `->` type($isValid) `,` type($x) `,` type($y) `,` type($z)
  }];
}

//
// WarpGroupDot Op
//
def TTNG_WarpGroupDotOp
    : TTNG_Op<"warp_group_dot",
              [DeclareOpInterfaceMethods<InferTypeOpInterface>,
               DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
               DeclareOpInterfaceMethods<DotOpInterface>,
               MixedRadixLayoutTrait,
               TypesMatchWith<"result's type matches accumulator's type", "d",
                              "c", "$_self">]> {
  let summary = "warp group dot";

  let description = [{
    $d = matrix_multiply($a, $b) + $c. For docs on InputPrecisionAttr, see TT_DotOp
  }];

  let arguments = (ins TTG_TensorOrMemDesc:$a, TTG_MemDescType:$b,
      TT_FpIntTensor:$c, Optional<I1>:$useC,
      DefaultValuedAttr<TT_InputPrecisionAttr,
                        "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
      DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc,
      DefaultValuedAttr<BoolAttr, "false">:$isAsync);

  let results = (outs TT_FpIntTensor:$d);

  let assemblyFormat = [{
    $a`,` $b`,` $c (`,` $useC^)? attr-dict
    `:` type($a) `*` qualified(type($b)) `->` type($d)
  }];

  let extraClassDeclaration = [{
    bool needsPartialAccumulator();
  }];

  let hasVerifier = 1;
}

def TTNG_WarpGroupDotWaitOp
    : TTNG_Op<"warp_group_dot_wait", [DeclareOpInterfaceMethods<
                                          InferTypeOpInterface>,
                                      MixedRadixLayoutTrait,
                                      AllTypesMatch<["inputs", "outputs"]>]> {
  let summary = "warp group dot wait";
  let arguments = (ins Variadic<TTG_TensorOrMemDesc>:$inputs, I32Attr:$pendings,
      UnitAttr:$warpGroupLocal);
  let results = (outs Variadic<TTG_TensorOrMemDesc>:$outputs);
  let description = [{
    Waits until there are $pendings or fewer outstanding async dot operations.

    $inputs must be the tensors corresponding to the async dot ops that we're
    waiting on. For example, if there are N pending async dot ops and we wait
    until one remains pending, then $inputs must include the results of the
    first N - 1 dot ops.

    The `warpGroupLocal` attribute specifies that we only wait for the local
    warp group, and if num_warps > 4 then shared memory inputs may still be in
    use by other warp groups. This is useful when only the result register
    values need to be ready and the shared memory inputs will not be overwritten.
  }];

  let assemblyFormat = "$inputs attr-dict `:` type($inputs)";
  let hasVerifier = 1;
}

def TTNG_InitBarrierOp
    : TTNG_Op<"init_barrier", [DeclareOpInterfaceMethods<
                                  MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Initialize a barrier in the given shared memory allocation.";

  let description = [{
      Initializes a shared memory allocation with mbarrier information.
      `alloc` is a descriptor to the shared memory allocation. `count` is the
      number of arrives expected by the barrier. `bCluster` requests compiler-owned
      kernel-entry initialization visibility and rendezvous on SM90+ clusters.
      It does not change storage, arrival counts, or transaction semantics.

      This lowers to PTX mbarrier.init.shared::cta.b64.
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", GenericSharedWrite>:$alloc,
      I32Attr:$count, DefaultValuedAttr<BoolAttr, "false">:$bCluster);
  // ODS defaults the trailing attribute in both generated builder forms.
  let assemblyFormat =
      "$alloc `,` $count attr-dict `:` qualified(type($alloc))";
  let hasVerifier = 1;
}

def TTNG_InvalBarrierOp
    : TTNG_Op<"inval_barrier", [DeclareOpInterfaceMethods<
                                   MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Invalidate a barrier allocation.";

  let description = [{
    Invalidate a barrier allocation so that it can be re-used. According to PTX
    spec this has to be done before any reuse of the memory used by mbarrier.

    https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-inval
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", GenericSharedWrite>:$alloc);
  let assemblyFormat = "$alloc attr-dict `:` qualified(type($alloc))";
}

def TTNG_BarrierExpectOp : TTNG_Op<"barrier_expect", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier", "isPerWarp"]>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "Signal a barrier of an expected number of bytes to be copied.";

  let description = [{
    This signals the barrier that `size` bytes are expected to be copied. The
    associated barrier wait will block until the expected number of bytes has
    been copied. The optional `fromCTA` attribute is a CTA-ID
    basis-selection mask: set bits are preserved and unset bits are zeroed
    when selecting the CTA that routes the arrival to each per-CTA barrier.

    The compiler-owned `per_warp` flag distributes each contributing CTA's
    expectation across its execution region's warps. Each warp publishes its
    prior effects and contributes one arrival and an equal share of the
    expected bytes. The barrier's initialization count must be scaled to match;
    `size` remains the byte count per contributing CTA and target barrier.
  }];

  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$alloc,
    I32Attr:$size,
    I1:$pred,
    OptionalAttr<I32Attr>:$fromCTA,
    UnitAttr:$per_warp
  );

  let builders = [
    OpBuilder<(ins "Value":$alloc, "uint32_t":$size, "Value":$pred), [{
      build($_builder, $_state, alloc, size, pred, /*fromCTA=*/IntegerAttr(),
            /*per_warp=*/false);
    }]>
  ];

  let assemblyFormat = [{
    $alloc `,` $size attr-dict `,` $pred `:` qualified(type($alloc))
  }];
}

def TTNG_WaitBarrierOp
    : TTNG_Op<"wait_barrier", [AttrSizedOperandSegments,
                               MemoryEffects<[MemRead<TensorMemory>,
                                              MemWrite<TensorMemory>]>,
                               FoldTruePredicate,
                               DeclareOpInterfaceMethods<PredicatedOpInterface>,
                               DeclareOpInterfaceMethods<
                                   MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "wait until the mbarrier phase completes.";
  let hasCanonicalizeMethod = 1;

  let description = [{
    Blocks the program progress until the mbarrier object in `alloc` completes
    its current phase.

    This lowers a waitloop using PTX instruction
    mbarrier.try_wait.parity.shared::cta.b64.

    Accepts an optional list of memory dependencies. If present, it is assumed
    that any of the dependencies may be accessed until the barrier completes.

    The barrier behavior is described here:
    https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
      I32:$phase, Optional<I1>:$pred, Variadic<TTG_MemDescType>:$deps,
      OptionalAttr<DictionaryAttr>:$constraints);

  let builders =
      [OpBuilder<(ins "Value":$alloc, "Value":$phase), [{
    build($_builder, $_state, alloc, phase, /*pred=*/static_cast<mlir::Value>(nullptr), /*deps=*/{}, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "Value":$phase, "Value":$pred), [{
    build($_builder, $_state, alloc, phase, pred, /*deps=*/{}, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "Value":$phase, "ValueRange":$deps), [{
    build($_builder, $_state, alloc, phase, /*pred=*/static_cast<mlir::Value>(nullptr), deps, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "Value":$phase, "Value":$pred,
                     "ValueRange":$deps),
                 [{
    build($_builder, $_state, alloc, phase, pred, deps, /*constraints=*/DictionaryAttr());
    }]>,
  ];

  let assemblyFormat = [{
    $alloc `,` $phase (`,` $pred^)? (`deps` $deps^)?
    attr-dict `:` qualified(type($alloc)) (`,` type($deps)^)?
  }];
}

def TTNG_ArriveBarrierOp : TTNG_Op<"arrive_barrier", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier", "isPerWarp"]>,
    FoldTruePredicate, DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "perform the arrive operation on an mbarrier";
  let description = [{
    The `ttng.arrive_barrier` operation performs the "arrive" operation on an
    mbarrier object in shared memory. The operation requires a `count` attribute
    of at least 1 and decreases the pending arrival count of the mbarrier by
    the specified count.

    The compiler-owned `per_warp` flag selects an arrival from each of the
    execution region's warps. The compiler may set this flag before final count
    scaling. Before lowering, the count must be divisible by the warp count;
    it remains the total decrement per source CTA and target barrier. Membar
    inserts the required warp synchronization before each warp contributes its
    equal share to every routed target.

    When `multicastCTA` is non-zero, the arrive is multicast across the cluster.
    Each bit set in the mask identifies a CTA ID dimension to multicast
    along. CTA IDs `a` and `b` belong to the same equivalence class iff
    `a & ~multicastCTA == b & ~multicastCTA`; all CTAs in a class multicast to each
    other. Multicast requires `numCTAs > 1`, `0 < multicastCTA <= numCTAs - 1`,
    and the barrier must have the identity CGA layout `[[1], [2], ...]`. The
    default value of `multicastCTA` is 0 (no multicast).

    The operation accepts an optional predicate and `fromCTA` attribute. The
    latter is a CTA-ID basis-selection mask: set bits are preserved and unset
    bits are zeroed when selecting the CTA that routes the arrival to each
    per-CTA barrier. A non-identity `fromCTA` cannot be combined with
    multicast.

    Example:

    ```mlir
    ttng.arrive_barrier %barrier, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %barrier, 1, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %barrier, 1 {multicastCTA = 1 : i32} : !ttg.memdesc<2xi64, #shared, #smem, mutable>
    ```
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
    I32Attr:$count,
    Optional<I1>:$pred,
    OptionalAttr<I32Attr>:$fromCTA,
    DefaultValuedOptionalAttr<I32Attr, "0">:$multicastCTA,
    UnitAttr:$perThread,
    UnitAttr:$per_warp,
    OptionalAttr<DictionaryAttr>:$constraints
  );

  let assemblyFormat = [{
    $alloc `,` $count (`,` $pred^)? attr-dict `:` qualified(type($alloc))
  }];

  let builders =
      [OpBuilder<(ins "Value":$alloc, "uint32_t":$count), [{
      return build($_builder, $_state, alloc, count, /*pred=*/Value(), /*fromCTA=*/IntegerAttr(), /*multicastCTA=*/0u, /*perThread=*/false, /*per_warp=*/false, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "uint32_t":$count, "Value":$pred), [{
      return build($_builder, $_state, alloc, count, pred, /*fromCTA=*/IntegerAttr(), /*multicastCTA=*/0u, /*perThread=*/false, /*per_warp=*/false, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "uint32_t":$count,
                     "uint32_t":$multicastCTA, "Value":$pred),
                 [{
      return build($_builder, $_state, alloc, count, pred, /*fromCTA=*/IntegerAttr(), multicastCTA, /*perThread=*/false, /*per_warp=*/false, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "uint32_t":$count, "Value":$pred,
                     "IntegerAttr":$fromCTA, "uint32_t":$multicastCTA),
                 [{
      return build($_builder, $_state, alloc, count, pred, fromCTA, multicastCTA, /*perThread=*/false, /*per_warp=*/false, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "uint32_t":$count, "bool":$perThread), [{
      return build($_builder, $_state, alloc, count, /*pred=*/Value(), /*fromCTA=*/IntegerAttr(), /*multicastCTA=*/0u, perThread, /*per_warp=*/false, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "uint32_t":$count, "Value":$pred,
                     "bool":$perThread),
                 [{
      return build($_builder, $_state, alloc, count, pred, /*fromCTA=*/IntegerAttr(), /*multicastCTA=*/0u, perThread, /*per_warp=*/false, /*constraints=*/DictionaryAttr());
    }]>,
       OpBuilder<(ins "Value":$alloc, "uint32_t":$count, "Value":$pred,
                     "bool":$perThread, "DictionaryAttr":$constraints),
                 [{
      return build($_builder, $_state, alloc, count, pred, /*fromCTA=*/IntegerAttr(), /*multicastCTA=*/0u, perThread, /*per_warp=*/false, constraints);
    }]>];

  let extraClassDeclaration = [{
    bool isMulticast() { return getMulticastCTA() != 0; }
  }];

  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
}

def TTNG_AsyncCopyMbarrierArriveOp
    : TTNG_Op<"async_copy_mbarrier_arrive", [DeclareOpInterfaceMethods<
                                                MBarrierOpInterface>]> {
  let summary =
      "arrive on mbarrier once all previously issued copies are completed";
  let arguments = (ins Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
      UnitAttr:$noIncrement);
  let assemblyFormat = "$barrier attr-dict `:` qualified(type($barrier))";
}

def TTNG_UserNamedBarrierIdOp : TTNG_Op<"user_named_barrier_id", [Pure]> {
  let summary = "wrap a user-provided named barrier identifier";

  let arguments = (ins I32:$value);
  let results = (outs TTNG_NamedBarrierIdType:$result);

  let assemblyFormat = "$value attr-dict `:` type($value)";
  let hasVerifier = 1;
}

def TTNG_CompilerNamedBarrierIdOp
    : TTNG_Op<"compiler_named_barrier_id", [Pure]> {
  let summary = "wrap a compiler-allocated named barrier identifier";

  let arguments = (ins I32:$value);
  let results = (outs TTNG_NamedBarrierIdType:$result);

  let assemblyFormat = "$value attr-dict `:` type($value)";
  let hasVerifier = 1;
}

def TTNG_NamedBarrierArriveOp : TTNG_Op<"arrive_barrier_named", []> {
  let summary = "named barrier arrive";

  let arguments = (ins TTNG_NamedBarrierIdType:$bar, I32:$numThreads);

  let assemblyFormat = "$bar `,` $numThreads attr-dict `:` type(operands)";
}

def TTNG_NamedBarrierWaitOp : TTNG_Op<"wait_barrier_named", []> {
  let summary = "named barrier wait";

  let arguments = (ins TTNG_NamedBarrierIdType:$bar, I32:$numThreads);

  let assemblyFormat = "$bar `,` $numThreads attr-dict `:` type(operands)";
}

def TTNG_AsyncCLCTryCancelOp : TTNG_Op<"async_clc_try_cancel", []> {
  let summary = "Requests cancellation of cluster which is not launched yet";

  let description = [{
    Requests atomically cancelling the launch of a cluster that has not started running yet.

    This lowers using PTX instruction
    clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128

    It asynchronously writes an opaque response (16-byte CLC response) to shared memory. The completion of the asynchronous operation is tracked using the mbarrier object in `alloc`.

    https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-try-cancel
  }];

  let arguments =
      (ins Arg<TTG_MemDescType, "", [MemWrite<SharedMemory>]>:$mbarAlloc,
          Arg<TTG_MemDescType, "", [MemWrite<SharedMemory>]>:$clcResAlloc);

  let assemblyFormat =
      "$mbarAlloc`,` $clcResAlloc attr-dict `:` type(operands)";
}

def TTNG_CLCQueryCancelOp : TTNG_Op<"clc_query_cancel", []> {
  let summary = "Extract CTA ID from CLC response";

  let description = [{
    Extract CTA ID from CLC response if try_cancel was successful.
    Otherwise, returns -1.

    https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-query-cancel
  }];

  let arguments =
      (ins Arg<TTG_MemDescType, "", GenericSharedRead>:$clcResAlloc);

  let results = (outs I32:$ctaIdX, I32:$ctaIdY, I32:$ctaIdZ);

  let assemblyFormat =
      "$clcResAlloc attr-dict `:` functional-type(operands, results)";
}

def TTNG_VoteBallotSyncOp : TTNG_Op<"vote_ballot_sync", [Pure]> {
  let summary = "Warp-level vote ballot synchronization";

  let description = [{
    Performs a warp-level vote ballot operation that collects a predicate from
    each thread in the warp and returns a 32-bit mask where each bit represents
    the predicate value from the corresponding lane.

    The `mask` operand specifies which threads participate in the vote. Threads
    with their corresponding bit set in the mask must execute the instruction
    with the same mask value.

    The `pred` operand can be either:
    - A scalar i1: Each thread contributes this predicate, returns scalar i32
    - A tensor of i1: Each thread contributes its element(s), returns tensor of i32
      with the same shape. All threads in a warp receive the same ballot value.

    When pred is a tensor, each thread contributes the OR of all its owned
    elements to the ballot. The result tensor has the same shape, with each
    element containing the warp's ballot result.

    This lowers to PTX instruction:
    vote.sync.ballot.b32 dest, predicate, membermask;

    https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-vote-sync
  }];

  let arguments = (ins I32:$mask, AnyTypeOf<[I1, TT_BoolTensor]>:$pred);

  let results = (outs AnyTypeOf<[I32, TT_IntTensor]>:$result);

  let assemblyFormat =
      "$mask `,` $pred attr-dict `:` type($pred) `->` type($result)";

  let hasVerifier = 1;
}

def TTNG_AsyncSharedStoreOp
    : TTNG_Op<"async_shared_store", [DeclareOpInterfaceMethods<
                                        MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "store a distributed tensor to shared memory asynchronously";

  let description = [{
    Store a distributed tensor into shared memory using PTX st.async.shared.
    The store completion decrements the transaction count of `mbarrier`.
    This op requires a CTA cluster with at least two CTAs.
  }];

  let arguments = (ins TT_Tensor:$src,
      Arg<TTG_MemDescType, "", GenericSharedWrite>:$dst,
      Arg<TTG_MemDescType, "", BarrierSharedWrite>:$mbarrier);

  let assemblyFormat = [{
    $src `,` $dst `,` $mbarrier attr-dict `:` type($src) `->`
    qualified(type($dst)) `,` qualified(type($mbarrier))
  }];
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return ::mlir::triton::nvidia_gpu::TargetFeatures(computeCapability)
          .supportClusterOps();
    }
  }];
}

def TTNG_AsyncBulkCopyGlobalToLocalOp : TTNG_Op<"async_bulk_copy_global_to_local", [
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>, AsyncLoadOpInterface]> {
  let summary = "copy a linear global-memory range to shared memory asynchronously";
  let description = [{
    Copies numBytes bytes in total, guarded by the scalar predicate, using
    cp.async.bulk with mbarrier completion. The total is divided equally among
    the distinct CTA tiles of the destination; replicated CTAs do not increase
    the total. Each per-CTA count must be a positive multiple of 16 and fit in
    the contiguous destination view. With multiple CTAs, including replicated
    layouts, the copy must fill the entire destination view. Partial copies
    are supported only with one CTA. Source and destination addresses must be
    16-byte aligned.

    Source tiles are packed in increasing CTA-id order, omitting broadcast
    bits, with a stride of numBytes / numTiles.
    This is a raw physical byte copy: a swizzled destination is supported, but
    the source must already have the desired physical ordering. With multicast,
    only the representative CTA issues a copy to the destination replicas.
    The CGA layout may partition, replicate, or combine both; it need not be
    the identity layout. Each CTA must have its own completion barrier.

    The destination effect conservatively covers the entire view. Completion
    decrements each barrier's transaction count by numBytes / numTiles; users
    must wait on the barrier before consuming or reusing the memory.
  }];
  let arguments = (ins
    Arg<TTG_MemDescType, "", AsyncSharedWrite>:$dst,
    Arg<TT_Ptr, "", [MemRead<GlobalMemory>]>:$src,
    I32Attr:$numBytes,
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
    I1:$pred,
    UnitAttr:$multicast
  );
  let assemblyFormat = [{
    $src `,` $dst `,` $numBytes `,` $barrier `,` $pred attr-dict `:`
    type($src) `,` qualified(type($dst)) `,` qualified(type($barrier))
  }];
  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
  let extraClassDeclaration = [{
    Value getResult() { return getDst(); }
    int64_t getNumBytesPerCTA();
    static bool isSupported(int computeCapability) {
      return computeCapability >= 90;
    }
  }];
}

def TTNG_AsyncBulkCopyLocalToGlobalOp : TTNG_Op<"async_bulk_copy_local_to_global", [
    DeclareOpInterfaceMethods<PredicatedOpInterface>, AsyncStoreOpInterface]> {
  let summary = "copy a linear shared-memory range to global memory asynchronously";
  let description = [{
    Copies numBytes bytes in total, guarded by the scalar predicate, using
    cp.async.bulk with bulk async-group completion. The size and physical
    layout requirements match async_bulk_copy_global_to_local. Source tiles
    are packed into global memory in increasing CTA-id order, omitting
    broadcast bits. Only the representative of each replicated tile issues
    the store. This is a raw physical byte copy without unswizzling.

    Each executed store commits one group to the same queue as TMA stores.
    A false predicate neither copies nor commits a group. Wait using
    async_tma_store_wait before reusing shared memory or accessing the global
    destination; global visibility requires a wait without read_only.
    The source effect conservatively covers the entire view.
  }];
  let arguments = (ins
    Arg<TT_Ptr, "", [MemWrite<GlobalMemory>]>:$dst,
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
    I32Attr:$numBytes,
    I1:$pred
  );
  let assemblyFormat = [{
    $dst `,` $src `,` $numBytes `,` $pred attr-dict `:`
    type($dst) `,` qualified(type($src))
  }];
  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
  let extraClassDeclaration = [{
    int64_t getNumBytesPerCTA();
    static bool isSupported(int computeCapability) {
      return computeCapability >= 90;
    }
  }];
}

def TTNG_AsyncTMACopyGlobalToLocalOp
    : TTNG_Op<"async_tma_copy_global_to_local",
              [AttrSizedOperandSegments, TMALoadLikeOpInterface,
               DeclareOpInterfaceMethods<PredicatedOpInterface>,
               DeclareOpInterfaceMethods<MBarrierOpInterface>]> {
  let summary = "copy data based on descriptor from global memory to local "
                "memory asynchronously";
  let hasCanonicalizeMethod = 1;

  let description = [{
    This operation copies data from global memory to local memory
    asynchronously. This is analogous to tt.load except the data is copied to
    local memory pointed to by the memory descriptor instead of to a distributed
    tensor. The copied data depends on the global memory descriptor pointed to
    by `desc`. If `multicastTargets` is provided, it represents a bitmask
    specifying the destination CTA indices in a cluster for TMA multicast.

    The optional `cachePolicy` attribute accepts a generic `tt.cache_policy`
    or an NVIDIA `ttng.cache_policy` with only an L2 eviction policy. Generic
    first/last eviction policies apply to all lines (fraction 1.0). An absent
    policy emits no cache hint. Explicit detailed L2 policies, including
    `evict_normal`, are preserved. Cache modifiers, L1 policies, L2 prefetch
    sizes, and volatile accesses are not supported. Hints do not change memory
    effects or synchronization.

    The tensor mode is determined by the descriptor type:
    - tt.tensordesc: TILED mode - Regular tiled tensor memory access
      - See: https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-tiled-mode
    - ttng.tensordesc_im2col: IM2COL mode - Im2col mode for convolution-friendly access patterns
      - In IM2COL mode, 'coord' is the coordinate in the input tensor
        - For example, for a 4D tensor (NHWC), 'coord' is [batch_idx, channel_idx, h, w]
      - In IM2COL mode, additional `offsets` must be provided (uint16 values)
        - For 3D tensors (NWC): 1 offset (offset_w)
        - For 4D tensors (NHWC): 2 offsets (offset_w, offset_h)
        - For 5D tensors (NDHWC): 3 offsets (offset_w, offset_h, offset_d)
        - General rule: number of offsets = coord.size() - 2
      - See: https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-im2col-mode
  }];

  let hasVerifier = 1;
  let arguments = (ins Optional<I32>:$multicastTargets,
      Arg<TT_AnyTensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
      Variadic<I32>:$coord, Variadic<I16>:$offsets,
      Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
      Arg<TTG_MemDescType, "", AsyncSharedWrite>:$result, I1:$pred,
      UnitAttr:$multicast,
      OptionalAttr<AnyAttr>:$cachePolicy,
      DefaultValuedAttr<BoolAttr, "false">:$isVolatile,
      DefaultValuedAttr<BoolAttr, "false">:$two_cta,
      DefaultValuedAttr<TTNG_TensorModeAttr,
                        "triton::nvidia_gpu::TensorMode::TILED">:$tensorMode);

  let builders = [
      // Builder for TILED mode (no offsets required, attributes default to
      // standard values)
      OpBuilder<(ins "Value":$desc, "ValueRange":$coord, "Value":$barrier,
                    "Value":$result, "Value":$pred,
                    CArg<"bool", "false">:$multicast,
                    CArg<"Attribute", "{}">:$cachePolicy,
                    CArg<"bool", "false">:$isVolatile),
                [{
      multicast &= ::mlir::triton::nvidia_gpu::hasCGABroadcast(
                                   ::mlir::cast<::mlir::triton::gpu::MemDescType>(
                                       result.getType()));
      build($_builder, $_state, /*multicastTargets=*/Value(), desc, coord,
            /*offsets=*/ValueRange{}, barrier, result, pred, multicast,
            cachePolicy, isVolatile, /*two_cta=*/false,
            triton::nvidia_gpu::TensorMode::TILED);
    }]>];

  let assemblyFormat = [{
    $desc `[` $coord `]` (`offsets` `=` `[` $offsets^ `]`)? $result `,` $barrier `,` $pred (`,` $multicastTargets^)?
    oilist(`tensorMode` `=` $tensorMode)
    attr-dict `:` qualified(type($desc)) `,` qualified(type($barrier)) `->` qualified(type($result))
  }];
}

def TTNG_AsyncTMAPrefetchOp
    : TTNG_Op<"async_tma_prefetch", [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let summary = "prefetch data based on descriptor from global memory to L2 "
                "cache asynchronously";

  let description = [{
    This operation prefetches data from global memory into L2 cache
    asynchronously using TMA.  Unlike `async_tma_copy_global_to_local`, this does
    not copy data to shared memory and does not use an mbarrier.  It issues a
    `cp.async.bulk.prefetch.tensor` instruction which is a performance hint to
    fill the L2 cache before a subsequent TMA load.
  }];

  let arguments =
      (ins Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
          Variadic<I32>:$coord, I1:$pred,
          DefaultValuedAttr<TT_EvictionPolicyAttr,
                            "triton::EvictionPolicy::NORMAL">:$evict);

  let assemblyFormat = [{
    $desc `[` $coord `]` `,` $pred
    oilist(`evictionPolicy` `=` $evict)
    attr-dict `:` qualified(type($desc))
  }];
}

def TTNG_PrefetchOp
    : TTNG_Op<"prefetch", [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let summary = "prefetch data from global memory into cache using pointer";

  let description = [{
    This operation issues a non-blocking prefetch hint for pointer-based
    scattered/gather loads.  Unlike `async_tma_prefetch` which works on tensor
    descriptors, this supports raw pointer tensors.  It emits a per-element
    `prefetch.global.{L1|L2}` PTX instruction.

    The `cache` attribute controls the cache level:
    - CA (cache-all) → `prefetch.global.L1` (prefetch into L1 and L2)
    - CG (cache-global) → `prefetch.global.L2` (prefetch into L2 only)
  }];

  let arguments = (ins TT_PtrLike:$ptr, Optional<TT_BoolLike>:$mask,
      DefaultValuedAttr<TT_CacheModifierAttr,
                        "::mlir::triton::CacheModifier::CG">:$cache);

  let assemblyFormat = [{
    $ptr (`,` $mask^)?
    oilist(`cacheModifier` `=` $cache)
    attr-dict `:` type($ptr) (`,` type($mask)^)?
  }];
}

def TTNG_AsyncTMACopyLocalToGlobalOp
    : TTNG_Op<"async_tma_copy_local_to_global", [TMAStoreLikeOpInterface]> {
  let summary = "copy data based on descriptor from local memory to global "
                "memory asynchronously";

  let description = [{
    This operation copies data from local memory to global memory
    asynchronously. This is analogous to tt.store except the data is copied from
    local memory pointed to by the memory descriptor instead of from a
    distributed tensor. The copied data depends on the global memory descriptor
    pointed to by `desc`.

    When the optional token result is present, the token can be passed to
    `async_tma_store_token_wait` to wait for this specific TMA store to finish
    reading from shared memory.

    The optional `cachePolicy` attribute has the same L2-only policy contract
    as `async_tma_copy_global_to_local`. An absent policy emits no hint;
    explicit detailed policies, including `evict_normal`, are preserved.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
    Variadic<I32>:$coord,
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
    OptionalAttr<AnyAttr>:$cachePolicy
  );

  let results = (outs Optional<TTG_AsyncToken>:$token);

  let builders = [
      OpBuilder<(ins "Value":$desc, "ValueRange":$coord, "Value":$src,
                     "Attribute":$cachePolicy),
                 [{
      build($_builder, $_state, Type(), desc, coord, src, cachePolicy);
    }]>,
       OpBuilder<(ins "Value":$desc, "ValueRange":$coord, "Value":$src), [{
      build($_builder, $_state, Type(), desc, coord, src, Attribute{});
    }]>];

  let assemblyFormat = [{
    $desc `[` $coord `]` $src
    attr-dict `:` qualified(type($desc)) `,` qualified(type($src)) (`->` type($token)^)?
  }];
  let hasVerifier = 1;
}

def TTNG_AsyncTMAReduceOp
    : TTNG_Op<"async_tma_reduce", [AtomicOpInterface,
                                   MemoryEffects<[MemRead<GlobalMemory>,
                                                  MemWrite<GlobalMemory>]>,
                                   TMAStoreLikeOpInterface]> {
  let summary = "reduce result in gmem based on a TMA descriptor";

  let description = [{
    This operation copies data from local memory to global memory
    asynchronously, and atomically performs the specified reduction kind.
    Atomicity is at the granularity of individual elements, and only relaxed
    semantics are implied.

    When the optional token result is present, the token can be passed to
    `async_tma_store_token_wait` to wait for this specific TMA reduce to
    finish reading from shared memory.
  }];

  let arguments = (ins TT_DescriptorReduceKindAttr:$kind,
      Arg<TT_TensorDescType,
          "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
      Variadic<I32>:$coord, Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
      DefaultValuedAttr<TT_EvictionPolicyAttr,
                        "triton::EvictionPolicy::NORMAL">:$evict);

  let results = (outs Optional<TTG_AsyncToken>:$token);

  let builders = [OpBuilder<(ins "triton::DescriptorReduceKind":$kind,
                                "Value":$desc, "ValueRange":$coord,
                                "Value":$src, "triton::EvictionPolicy":$evict),
                            [{
      build($_builder, $_state, Type(), kind, desc, coord, src, evict);
    }]>,
                  OpBuilder<(ins "triton::DescriptorReduceKind":$kind,
                                "Value":$desc, "ValueRange":$coord,
                                "Value":$src),
                            [{
      build($_builder, $_state, Type(), kind, desc, coord, src,
            triton::EvictionPolicy::NORMAL);
    }]>];

  let assemblyFormat = [{
    $kind `,` $desc `[` $coord `]` $src
    oilist(`evictionPolicy` `=` $evict)
    attr-dict `:` qualified(type($desc)) `,` qualified(type($src)) (`->` type($token)^)?
  }];
  let extraClassDeclaration = [{
    ::mlir::Value getPtr() { return getDesc(); }
    ::mlir::triton::MemSemantic getMemSemantic() {
      return ::mlir::triton::MemSemantic::RELAXED;
    }
    static bool isSupportedReduceKind(::mlir::triton::DescriptorReduceKind kind,
                                      ::mlir::Type elementType);
  }];
  let hasVerifier = 1;
}

def TTNG_AsyncTMAGatherOp
    : TTNG_Op<"async_tma_gather",
              [TMALoadLikeOpInterface,
               DeclareOpInterfaceMethods<PredicatedOpInterface>,
               DeclareOpInterfaceMethods<MBarrierOpInterface>]> {
  let summary = "gather data based on descriptor from global memory to local "
                "memory asynchronously";
  let hasCanonicalizeMethod = 1;

  let description = [{
    This operation gathers multiple rows of data from a global memory matrix to
    local memory asynchronously. This is similar to
    async_tma_copy_global_to_local except that each row is indexed independently.

    The optional `cachePolicy` attribute has the same L2-only policy contract
    as `async_tma_copy_global_to_local`. An absent policy emits no hint;
    explicit detailed policies, including `evict_normal`, are preserved.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
    RankedTensorOf<[I32]>:$x_offsets,
    I32:$y_offset,
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
    Arg<TTG_MemDescType, "", AsyncSharedWrite>:$result,
    I1:$pred,
    UnitAttr:$multicast,
    OptionalAttr<AnyAttr>:$cachePolicy
  );

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$xOffsets, "Value":$yOffset,
                   "Value":$barrier, "Value":$result, "Value":$pred,
                   CArg<"bool", "false">:$multicast), [{
      build($_builder, $_state, desc, xOffsets, yOffset, barrier, result, pred, multicast, Attribute{});
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $x_offsets `,` $y_offset `]` $result `,` $barrier `,` $pred
    attr-dict `:` type(operands)
  }];

  let hasVerifier = 1;
}

def TTNG_AsyncTMAScatterOp
    : TTNG_Op<"async_tma_scatter", [TMAStoreLikeOpInterface]> {
  let summary = "scatter data from local memory into global memory based on a "
                "descriptor asynchronously";

  let description = [{
    The `ttng.async_tma_scatter` operation scatters multiple separately-indexed
    rows of data from local memory into global memory asynchronously. The
    operation scatters a 2D tensor in shared memory, laid out using the core
    tensor tiles nvmma_shared layout, into separately indexed rows in global
    memory at a given `y` offset.

    The optional `cachePolicy` attribute has the same L2-only policy contract
    as `async_tma_copy_global_to_local`. An absent policy emits no hint;
    explicit detailed policies, including `evict_normal`, are preserved.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
    RankedTensorOf<[I32]>:$x_offsets,
    I32:$y_offset,
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
    OptionalAttr<AnyAttr>:$cachePolicy
  );

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$xOffsets, "Value":$yOffset, "Value":$src), [{
      build($_builder, $_state, desc, xOffsets, yOffset, src, Attribute{});
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $x_offsets `,` $y_offset `]` $src
    attr-dict `:` type(operands)
  }];

  let hasVerifier = 1;
}

def TTNG_TMAStoreWaitOp : TTNG_Op<"async_tma_store_wait", [MemWaitOpTrait]> {
  let summary = "wait for pending bulk and TMA store operations.";
  let arguments = (ins I32Attr:$pendings, UnitAttr:$read_only);
  let description = [{
    Wait for the associated store operations to complete. When `read_only` is
    set, only wait until their reads from shared memory have completed. This is
    needed before shared memory can be written to again.
  }];

  let assemblyFormat = "attr-dict";
}

def TTNG_TMAStoreTokenWaitOp
    : TTNG_Op<"async_tma_store_token_wait", [AttrSizedOperandSegments]> {
  let summary =
      "wait for a specific TMA store to finish reading from shared memory.";
  let arguments = (ins TTG_AsyncToken:$token,
      Variadic<TTG_MemDescType>:$barriers, Variadic<I1>:$barrier_preds,
      Variadic<AnyType>:$nvws_tokens, Variadic<I32>:$nvws_token_indices);
  let description = [{
    Wait for a specific TMA store (identified by its token) to finish reading
    from shared memory. This allows the shared memory buffer to be rewritten.

    Optionally, after the wait completes, arrive on the given barriers. This
    is used by warp specialization to embed the consumer release barrier
    directly into the wait op.

    nvws_tokens / nvws_token_indices carry deferred consumer-release tokens
    that are resolved into real mbarriers during token lowering.
  }];
  let assemblyFormat =
      "$token custom<BarriersAndPreds>($barriers, $barrier_preds) "
      "custom<NvwsTokensAndIndices>($nvws_tokens, $nvws_token_indices) "
      "attr-dict `:` type($token) (`,` qualified(type($barriers))^)? (`,` "
      "type($nvws_tokens)^)?";
  let extraClassDeclaration = [{
    void addBarrier(Value barrier, Value pred);
    void addToken(Value token, Value idx);
    // Set the planned ring pending count computed by doTMAStoreWaitReorder,
    // but only when this wait carries no barriers or deferred nvws tokens.
    // Barrierful waits rotate differently and must use program-order counting,
    // so the planned count does not apply to them.
    void trySetPlannedPendingCount(int count);
  }];
}

def TTNG_TCGen5MMAOp
    : TTNG_Op<"tc_gen5_mma",
              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
               DeclareOpInterfaceMethods<DotOpInterface, ["verifyOutputDims"]>,
               DeclareOpInterfaceMethods<MMAv5OpInterface>,
               DeclareOpInterfaceMethods<PredicatedOpInterface>,
               DeclareOpInterfaceMethods<MBarrierOpInterface>,
               AttrSizedOperandSegments]> {
  let summary = "block-level op mapping to Tensor Core Gen5 MMA";

  let description = [{
    $d += matrix_multiply($a, $b).
    If `is_async` is false, the op executes synchronously. The barrier operands
    must not be present in that case. Otherwise, if a barrier is given, the op
    will trigger a commit/arrive on it. The result will be safe to read after a
    barrier wait. If `$two_ctas` is set, the op will execute a matmul across two
    contiguous CTAs and read the data distributed across the two CTAs. It will
    also synchronize both CTAs if the op is synchronous.

    This operation takes and produces an optional token to indicate TMEM read
    and write on its accumulator operand. When the tokens are present, they can
    be used to check aliasing and modref on the accumulator memory.

    The `isUnsigned` attribute is only relevant when performing an integer MMA operation.
    If true, the integer values are treated as unsigned, otherwise they are treated as signed.
  }];

  let arguments = (ins TTG_MemDescType:$a, TTG_MemDescType:$b,
      TTG_MemDescType:$d, Optional<TTG_AsyncToken>:$acc_dep, I1:$useD, I1:$pred,
      Variadic<TTG_MemDescType>:$barriers, Variadic<I1>:$barrier_preds,
      UnitAttr:$is_async, UnitAttr:$two_ctas, UnitAttr:$multicast,
      UnitAttr:$is_unsigned, OptionalAttr<TT_ScaleDotElemTypeAttr>:$a_type,
      OptionalAttr<TT_ScaleDotElemTypeAttr>:$b_type);
  let results = (outs Optional<TTG_AsyncToken>:$token);

  let builders = [OpBuilder<(ins "Type":$token, "Value":$a, "Value":$b,
      "Value":$d, "Value":$acc_dep, "Value":$useD, "Value":$pred,
      CArg<"bool", "false">:$two_ctas, CArg<"bool", "false">:$multicast,
      CArg<"ValueRange", "{}">:$barriers,
      CArg<"ValueRange", "{}">:$barrier_preds, CArg<"bool", "false">:$is_async,
      CArg<"bool", "false">:$is_unsigned,
      CArg<"::mlir::triton::ScaleDotElemTypeAttr", "{}">:$a_type,
      CArg<"::mlir::triton::ScaleDotElemTypeAttr", "{}">:$b_type)>];

  let assemblyFormat = [{
    $a `,` $b `,` $d `` custom<Token>($acc_dep, type($token)) `,` $useD`,`
    $pred `` custom<BarriersAndPreds>($barriers, $barrier_preds)
    attr-dict `:` qualified(type($a)) `,` qualified(type($b)) `,`
    qualified(type($d)) (`,` qualified(type($barriers))^)?
  }];

  let extraClassDeclaration = [{
    Type getAElementType();
    Type getBElementType();
  }];
  let hasVerifier = 1;
}

def TTNG_TCGen5MMAScaledOp
    : TTNG_Op<"tc_gen5_mma_scaled",
              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
               DeclareOpInterfaceMethods<DotOpInterface, ["verifyDims",
                                                          "verifyOutputDims"]>,
               DeclareOpInterfaceMethods<MMAv5OpInterface>,
               DeclareOpInterfaceMethods<PredicatedOpInterface>,
               DeclareOpInterfaceMethods<MBarrierOpInterface>,
               AttrSizedOperandSegments]> {
  let summary = "block-level op mapping to Tensor Core Gen5 MMA";

  let description = [{
    $d += matrix_multiply(scale($a, $a_scale), scale($b, $b_scale))
    If `$two_ctas` is set, the op will execute a matmul across two contiguous
    CTAs, read the data distributed across the two CTAs, and synchronize both
    CTAs if the op is synchronous.
    If `is_async` is false, the op executes synchronously. The barrier operands
    must not be present in that case.
    Otherwise, if a barrier is given, the op will trigger a commit/arrive on it.
    The result will be safe to read after a barrier wait.

    This operation takes and produces an optional token to indicate TMEM read
    and write on its accumulator operand. When the tokens are present, they can
    be used to check aliasing and modref on the accumulator memory.
  }];

  let arguments = (ins TTG_MemDescType:$a, TTG_MemDescType:$b,
      TTG_MemDescType:$d, Optional<TTG_AsyncToken>:$acc_dep,
      TTG_MemDescType:$a_scale, TTG_MemDescType:$b_scale,
      TT_ScaleDotElemTypeAttr:$a_type, TT_ScaleDotElemTypeAttr:$b_type,
      I1:$useD, I1:$pred, Variadic<TTG_MemDescType>:$barriers,
      Variadic<I1>:$barrier_preds, UnitAttr:$is_async, UnitAttr:$two_ctas,
      UnitAttr:$multicast);
  let results = (outs Optional<TTG_AsyncToken>:$token);

  let extraClassDeclaration = [{
    int64_t getBlockM();
    int64_t getBlockN();
    int64_t getBlockK();
  }];

  let builders = [
      // Namespaces need to be prefixed so ODS prefers our
      // custom builder signature over the default-generated one.
      OpBuilder<(ins "::mlir::Type":$token, "::mlir::Value":$a,
          "::mlir::Value":$b, "::mlir::Value":$d, "::mlir::Value":$acc_dep,
          "::mlir::Value":$a_scale, "::mlir::Value":$b_scale,
          "::mlir::triton::ScaleDotElemType":$a_type,
          "::mlir::triton::ScaleDotElemType":$b_type, "::mlir::Value":$useD,
          "::mlir::Value":$pred, CArg<"bool", "false">:$two_ctas,
          CArg<"::mlir::ValueRange", "{}">:$barriers,
          CArg<"::mlir::ValueRange", "{}">:$barrier_preds,
          CArg<"bool", "false">:$is_async, CArg<"bool", "false">:$multicast)>];

  let assemblyFormat = [{
    $a `,` $b `,` $d `` custom<Token>($acc_dep, type($token)) `,` $a_scale `,`
    $b_scale `,` $useD `,` $pred `lhs` `=` $a_type `rhs` `=` $b_type
    `` custom<BarriersAndPreds>($barriers, $barrier_preds)
    attr-dict `:` qualified(type($a)) `,` qualified(type($b)) `,`
    qualified(type($d)) `,` qualified(type($a_scale)) `,`
    qualified(type($b_scale)) (`,` qualified(type($barriers))^)?
  }];

  let hasVerifier = 1;
}

def TTNG_TCGen5CommitOp
    : TTNG_Op<
          "tc_gen5_commit", [AttrSizedOperandSegments,
                             FoldTruePredicate,
                             DeclareOpInterfaceMethods<PredicatedOpInterface>,
                             DeclareOpInterfaceMethods<MBarrierOpInterface>]> {
  let summary =
      "make an mbarrier track completion of all prior async tcgen5 ops";
  let hasCanonicalizeMethod = 1;

  let description = [{
    The `ttng.tc_gen5_commit` is an asynchronous operation that makes the
    mbarrier object track the completion of prior asynchronous tcgen5
    operations. Upon completion of the asynchronous operations, the mbarrier
    arrive operation is performed on the mbarrier with a count of 1.

    By default, this operation tracks completion of all prior asynchronous
    tcgen5 operations. On Rubin, `early_a_release` modifies the operation
    to track only the completion of the A operand read from shared memory for
    a tcgen5 MMA operation.

    If `descs` are provided, the commit will be multicast across the CTA cluster
    based on the shared layouts of those descriptors. This should be used when
    the inputs to the tcgen5 MMA, including scaled-MMA scale inputs, come from
    TMA descriptors using multicast.

    Note that the completion mechanisms are guaranteed to occur sequentially in
    the order the commit operations were issued. This means, for example:

    ```mlir
    ttng.tmem_copy
    ttng.tc_gen5_mma
    ttng.tc_gen5_commit %barrierA
    ttng.tc_gen5_commit %barrierB
    ```

    `%barrierA` tracks the completion of the previous TMEM copy and MMA
    operations, but since the commit groups are sequential, the arrive-on
    operation on `%barrierA` is guaranteed to be performed before the arrive-on
    operation on `%barrierB`, even though its commit group is empty.
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
      Optional<I1>:$pred, Variadic<TTG_MemDescType>:$descs,
      UnitAttr:$early_a_release);

  let assemblyFormat = [{
    $barrier (`,` $pred^)? (`descs` $descs^)? attr-dict `:`
    qualified(type($barrier)) (`,` qualified(type($descs))^)?
  }];

  let hasVerifier = 1;
}

// Inserted by TMEM synchronization and instrumentation before lowering.
def TTNG_TMEMWaitOp : TTNG_Op<"tmem_wait"> {
  let summary = "Wait for tensor memory loads or stores to complete";
  let description = [{
    Waits for all prior tensor memory loads or stores issued by the executing
    threads, as selected by `kind`. All threads in each executing warp must
    execute this operation. It does not synchronize different warps or wait for
    asynchronous MMA or tensor memory copy operations.

    Lowers to `tcgen05.wait::ld.sync.aligned` or
    `tcgen05.wait::st.sync.aligned`.
  }];
  let arguments = (ins TTNG_TMEMWaitKindAttr:$kind);
  let assemblyFormat = "$kind attr-dict";
  let hasVerifier = 1;
}

def TTNG_TMEMLoadOp : TTNG_Op<"tmem_load", [AttrSizedResultSegments,
                                            MixedRadixLayoutTrait]> {
  let summary = "Load a buffer from tensor memory into a distributed tensor";

  let description = [{
    This is similar to ttg.local_load except the result layout is restricted to
    only a few possibilities. Therefore, we cannot combine this op with layout
    conversions like local_load.

    This operation takes and produces an optional token to indicate TMEM read
    on its source operand. When the tokens are present, they can
    be used to check aliasing and modref on the TMEM buffer.

    Optional reduction modifier:
    When `redOp` is specified, the load operation additionally performs an
    element-wise reduction along the N-dimension of the input and produces a
    second result tensor `red`. For an input of shape `[M, N]`, the
    reduced result has shape `[M]`, containing one reduced value per "slice"
    of the N-dimension.

    Currently restricted to f32 element type.

    - redOp: Specifies the reduction operation (MIN or MAX) to apply along
             the N-dimension. When set, the `red` result must be present.
    - abs:   When true, applies absolute value to each element before performing
             the reduction. Only valid when `redOp` is specified.
    - NaN:   When true, the reduction propagates NaN values (if any input element
             in a slice is NaN, the corresponding reduced value is NaN).
             When false, NaN values are ignored during reduction.
             Only valid when `redOp` is specified.

    Example:
      Input in TMEM of shape [M=2, N=4]:
        [[ 1.0, 3.0, 2.0, 4.0],
         [-5.0, 1.0, 8.0, 2.0]]

      With redOp=MAX:
        result = [[ 1.0, 3.0, 2.0, 4.0],   // unchanged
                  [-5.0, 1.0, 8.0, 2.0]]
        red    = [4.0, 8.0]               // max along N per row

      With redOp=MIN, abs=true:
        red    = [1.0, 1.0]               // min of |values| per row

    This operation lowers to hardware-accelerated reduction via the PTX
    tcgen05.ld.red instruction on supported architectures, e.g. Blackwell Ultra.
  }];
  let arguments = (ins Arg<TTG_MemDescType, "", [MemRead<TensorMemory>]>:$src,
      Optional<TTG_AsyncToken>:$dep,
      OptionalAttr<TTNG_TMEMLoadReduceModifierEnum>:$redOp,
      OptionalAttr<BoolAttr>:$abs, OptionalAttr<BoolAttr>:$NaN);
  let results = (outs TT_Tensor:$result, Optional<TTG_AsyncToken>:$token,
      Optional<TT_Tensor>:$red);

  let assemblyFormat = [{
    $src `` custom<Token>($dep, type($token))
    attr-dict `:` qualified(type($src)) `->` type($result) (`,` type($red)^)?
  }];

  let builders = [
      // Basic builder: result type, optional token type, src, optional dep
      OpBuilder<(ins "Type":$result, "Type":$token, "Value":$src, "Value":$dep),
                [{
      build($_builder, $_state, result, token, /*red=*/Type(), src, dep,
            /*redOp=*/nullptr, /*abs=*/nullptr, /*NaN=*/nullptr);
    }]>,
      // Builder without token
      OpBuilder<(ins "Type":$result, "Value":$src), [{
      build($_builder, $_state, result, /*token=*/Type(), /*red=*/Type(), src,
            /*dep=*/Value(), /*redOp=*/nullptr, /*abs=*/nullptr, /*NaN=*/nullptr);
    }]>,
      // Builder with reduction - infers red type from result type
      OpBuilder<
          (ins "Type":$result, "Type":$token, "Value":$src, "Value":$dep,
              "::mlir::triton::nvidia_gpu::TMEMLoadReduceModifierAttr":$redOp,
              "BoolAttr":$abs, "BoolAttr":$NaN),
          [{
      Type redTy;
      if (redOp) {
        auto tensorTy = ::mlir::cast<RankedTensorType>(result);
        SmallVector<int64_t> redShape = {tensorTy.getShape()[0]};
        auto parentEnc = ::mlir::cast<::mlir::triton::gpu::DistributedEncodingTrait>(
            tensorTy.getEncoding());
        auto sliceEnc = ::mlir::triton::gpu::SliceEncodingAttr::get(
            $_builder.getContext(), 1, parentEnc);
        redTy = RankedTensorType::get(redShape, tensorTy.getElementType(), sliceEnc);
      }
      build($_builder, $_state, result, token, redTy, src, dep, redOp, abs, NaN);
    }]>,
  ];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    RankedTensorType getType() { return getResult().getType(); }
    operator TypedValue<RankedTensorType>() { return getResult(); }
  }];
}

def TTNG_TMEMStoreOp
    : TTNG_Op<
          "tmem_store", [DeclareOpInterfaceMethods<PredicatedOpInterface>,
                         MixedRadixLayoutTrait]> {
  let summary = "Store a distributed tensor into a buffer in tensor memory";
  let hasCanonicalizeMethod = 1;

  let description = [{
    This is similar to ttg.local_store except the source layout is restricted to
    only a few possibilities.

    This operation takes and produces an optional token to indicate TMEM write
    on its destination operand. When the tokens are present, they can
    be used to check aliasing and modref on the TMEM buffer.
  }];
  let arguments = (ins Arg<TTG_MemDescType, "", [MemWrite<TensorMemory>]>:$dst,
      Optional<TTG_AsyncToken>:$dep, TT_Tensor:$src, I1:$pred);
  let results = (outs Optional<TTG_AsyncToken>:$token);

  let builders = [OpBuilder<(ins "Value":$dst, "Value":$src, "Value":$pred), [{
      build($_builder, $_state, Type(), dst, Value(), src, pred);
    }]>];

  let assemblyFormat = [{
    $src `,` $dst `` custom<Token>($dep, type($token)) `,` $pred
    attr-dict `:` type($src) `->` qualified(type($dst))
  }];
  let hasVerifier = 1;
}

def TTNG_TMEMAllocOp
    : TTNG_Op<
          "tmem_alloc", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
                         MixedRadixLayoutTrait]> {
  let summary = "allocate tensor memory";
  let description = [{
    This operation allocates a buffer in tensor memory and returns a descriptor
    containing the address and a view of the buffer.
    This is similar to ttg.local_alloc except the buffer is allocated in tensor memory.

    Explicitly deallocating a buffer is optional; see local_dealloc.
  }];
  let arguments = (ins Optional<TT_Tensor>:$src);
  let results = (outs TTG_MemDescType:$result, Optional<TTG_AsyncToken>:$token);

  let assemblyFormat = [{
    ($src^)? attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    triton::gpu::MemDescType getType() { return getResult().getType(); }
    operator TypedValue<triton::gpu::MemDescType>() { return getResult(); }
  }];
}

def TTNG_TCGen5GlobalAllocOp : TTNG_Op<"tcgen5_global_alloc", []> {
  let summary = "Global tensor memory allocation for the kernel";
  let description = [{
    Represents the single tcgen05.alloc instruction for the entire kernel.
    Created by TensorMemoryAllocationPass before the first tmem_alloc op.
    All individual tmem_alloc ops is a slice view from this single allocation,
    each at a different offset.

    Uses a 4-byte shared memory buffer for address broadcast across warps.
    Visible to cluster sync insertion passes at TTGIR level
    in 2-CTA mode.
  }];

  let arguments = (ins I32Attr:$tensor_memory_size,
      DefaultValuedAttr<BoolAttr, "false">:$two_ctas);

  let assemblyFormat = "attr-dict";
}

def TTNG_TMEMSubSliceOp : TTNG_Op<"tmem_subslice", [Pure, MemDescViewTrait]> {
  let summary = "Take a subslice of a tensor memory allocation";
  let description = [{
    This operation takes a subslice of a tensor memory allocation and returns a
    new descriptor containing the address and a view of the subslice.
    This is similar to ttg.memdesc_subslice and can slice either physical-layout
    dimension or the leading pipeline dimension of an ordinary descriptor. Scale
    descriptors support their two physical-layout dimensions.
  }];
  let arguments = (ins TTG_MemDescType:$src, I32Attr:$offset,
      DefaultValuedAttr<I32Attr, "1">:$dim);

  let assemblyFormat = [{
    $src attr-dict `:` qualified(type($src)) `->` qualified(type($result))
  }];

  let builders = [OpBuilder<(ins "Value":$alloc, "int":$offset, "int":$size)>,
                  OpBuilder<(ins "Value":$alloc, "int":$offset, "int":$size,
                      "int":$dim)>,
  ];
  let results = (outs TTG_MemDescType:$result);
  let hasVerifier = 1;
}

def TTNG_TMEMShiftOp : TTNG_Op<"tmem_shift"> {
  let summary = "Shift tensor-memory rows down by one row";
  let description = [{
    Initiates asynchronous in-place shifts across every 32-byte column segment
    in the tensor-memory buffer. Within each 32-row TMEM group, destination row
    `r` receives the previous contents of source row `r + 1` for `r` in 0
    through 30, while destination row 31 retains its previous contents.

    This op lowers to one `tcgen05.shift.down` instruction per 32-byte column
    segment. Completion must be tracked with `tcgen05.commit` and an mbarrier
    before the buffer is consumed.
  }];

  let arguments =
      (ins Arg<TTG_MemDescType,
               "", [MemRead<TensorMemory>, MemWrite<TensorMemory>]>:$buffer);

  let assemblyFormat = [{$buffer attr-dict `:` qualified(type($buffer))}];
  let hasVerifier = 1;
}

def TTNG_TMEMCopyOp : TTNG_Op<"tmem_copy", [
    FoldTruePredicate, DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "Initiate an asynchronous copy operation from shared memory to "
                "tensor memory.";

  let description = [{
    2D blocks stored contiguously in SMEM are copied into TMEM as specified by the destination address.
    This op lowers to the PTX instruction tcgen05.cp. This supports writing to
    the scales TMEM layout as well as the default TMEM layout.
    The copy is skipped when the optional predicate is false. An omitted
    predicate is equivalent to true.
    For the default layout, each contiguous TMEM row segment must contain at
    least 128 bits, the minimum width supported by tcgen05.cp.
    Currently, the semantics are different when writing to the TMEM scale layout.

    In the case of the default layout, the copy doesn't change the logical
    elements between the source and destination memdesc.

    In the case of the scale layout:
    Each 32x128b block in SMEM is duplicated over 4 warps and stored into 128 rows
    and 4 columns of TMEM. The primary use case of this op is to copy blocked scales from SMEM to TMEM.

    The shape of the input SMEM can be flexibly chosen depending on use cases. In the simplest case (e.g. unit test),
    the source SMEM can be of shape (32 x num_blocks, 16), and the destination TMEM should be of shape (128, 16 x num_blocks),
    for copying 8-bit values. For scaled GEMM, rep_m x rep_k copies of a 32x128b block need to be stored in SMEM, where
    rep_m = BLOCK_M / 128, rep_k = BLOCK_K / scale_vec_size / 4, and scale_vec_size = 32 for MXFP.
    Conceptually, the SMEM is organized in a high-dimensional layout, (rep_m, rep_k, 32, 4, 4B).
    Some axes can be flattened into one to reduce the rank of the load. For example, the following patterns are supported:
     * (rep_m, rep_k * 32 x 4 x 4B), 2D scale load with cp.async
     * (rep_m, rep_k, 32, 16B), 4D scale load with TMA
     * (1, rep_m, rep_k, 2, 256B), 5D scale load with TMA
     * (rep_m, rep_k, 32, 4, 4B), 5D scale load with cp.async
    Since rep_m blocks are not contiguous in SMEM, this axis cannot be flattened into inner ones.

    In Triton, the TMEM memdesc for blocked scales must be of the following form:
    * Its shape must be (BLOCK_MN, BLOCK_K / scale_vec_size), representing the logical shape of blocked scales.
    * It must be attached with `tensor_memory_scales_encoding` to indicate the chunk-based layout and its duplication over 4 warps.

    In contrast, the source SMEM must be in the explicit chunk-based layout as
    described above. Therefore, the IR might look like this:

    %0 = ttng.tmem_alloc : () -> !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>
    ttng.tmem_copy %1, %0 : !ttg.memdesc<1x1x32x4x4xi8, #shared1, #smem>, !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>

    We interpret the semantics of this copy operation as follows. The chunk-based layout in SMEM implies that
    the logical shape (BLOCK_MN, BLOCK_K / scale_vec_size) in TMEM is the result of certain reshape and transpose operations.
    In practice, to take advantage of the native scale layout and the TMEM copy op, users need to do
    `scales5D.trans(0, 3, 2, 1, 4).reshape(BLOCK_M, BLOCK_K // scale_vec_size)` before feeding scales into dot_scaled.
    When we use tmem_copy in the IR, such reshape and transpose operations are removed. But the change in the logical shape they have caused in
    registers is now understood to be incorporated into tmem_copy itself. Ideally, we would lift reshape / transpose done on registers onto
    the SMEM memdesc, making tmem_copy a straightforward 2D copy operation: (BLOCK_MN, BLOCK_K / scale_vec_size) -> (BLOCK_MN, BLOCK_K / scale_vec_size).
    In the absence of such operations on memdesc, we resort to implicitly encoding the reshape/transpose semantics in tmem_copy.

  }];
  let arguments = (ins
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
    Arg<TTG_MemDescType, "", [MemWrite<TensorMemory>]>:$dst,
    Optional<I1>:$pred
  );

  let assemblyFormat = [{
    $src `,` $dst (`,` $pred^)? attr-dict `:`
    qualified(type($src)) `,` qualified(type($dst))
  }];
  let hasVerifier = 1;
}

def TTNG_ReinterpretTensorDescOp
    : TTNG_Op<"reinterpret_tensor_descriptor", [Pure]> {
  let summary = "Reinterpret a pointer as a tensor descriptor";

  let description = [{
     This op exists to help the transition from untyped raw TMA objects to typed tensor descriptor objects.
     Ideally, we can remove this once the APIs are fully fleshed out.
  }];

  let arguments = (ins TT_Ptr:$rawDesc);
  let results = (outs TT_TensorDescType:$result);

  let assemblyFormat = [{
    $rawDesc attr-dict `:` qualified(type($rawDesc))  `to` qualified(type($result))
  }];
}

def TTNG_TensormapCreateOp
    : TTNG_Op<"tensormap_create", [MemoryEffects<[MemRead<GlobalMemory>,
                                                  MemWrite<GlobalMemory>]>,
                                   AttrSizedOperandSegments,
]> {
  let summary = "Create a new TMA descriptor on device";
  let arguments = (ins TT_PtrType:$desc_ptr, TT_PtrType:$global_address,
      Variadic<I32>:$box_dim, Variadic<I32>:$global_dim,
      Variadic<I64>:$global_stride, Variadic<I32>:$element_stride,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<15>]>:$elem_type,
      ConfinedAttr<I32Attr, [IntNonNegative,
                             IntMaxValue<2>]>:$interleave_layout,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<3>]>:$swizzle_mode,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<1>]>:$fill_mode);
  let extraClassDeclaration = [{
      int32_t getRank() {
          return getBoxDim().size();
      }
  }];
  let assemblyFormat = [{
    $desc_ptr `,` $global_address `,`
    `[` $box_dim `]` `,`
    `[` $global_dim `]` `,`
    `[` $global_stride `]` `,`
    `[` $element_stride `]`
    attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

def TTNG_AsyncStoreOp
    : TTNG_Op<"async_store",
              [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Async store or reduce from shared to global memory";
  let description = [{
    Copies `size` bytes from shared memory to global memory using
    cp.async.bulk.global.shared::cta.bulk_group. Completion tracked
    via cp.async.bulk.commit_group / cp.async.bulk.wait_group.
    The predicate (threadIdx.x == 0) is auto-generated in the LLVM lowering.

    A `store_reduce` other than NONE instead reduces the source elements into
    global memory with cp.reduce.async.bulk (no tensor map). The source and
    destination element types must match and select the PTX type.
    `store_reduce_signed` selects signed integer MIN/MAX; ADD and bitwise
    reductions operate on the same bits for signed and unsigned integers, and
    INC/DEC require unsigned 32-bit elements.
  }];
  let arguments = (ins TTG_MemDescType:$src, TT_Ptr:$dst, I32:$size,
      DefaultValuedAttr<TT_DescriptorReduceKindAttr,
                       "::mlir::triton::DescriptorReduceKind::NONE">:$store_reduce,
      DefaultValuedAttr<BoolAttr, "false">:$store_reduce_signed);
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    // Returns the PTX type suffix of a cp.reduce.async.bulk (including
    // `noftz.` for f16/bf16 ADD), or failure if the reduction is unsupported.
    static ::mlir::FailureOr<std::string>
    getReducePtxType(::mlir::triton::DescriptorReduceKind kind,
                     ::mlir::Type elementType, bool isSigned);
  }];

  let assemblyFormat = [{
    $src `,` $dst `,` $size
    attr-dict `:` qualified(type($src)) `,` qualified(type($dst))
  }];
}

def TTNG_TensormapFenceproxyAcquireOp
    : TTNG_Op<"tensormap_fenceproxy_acquire",
              [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let summary = "Acquire fence on a tensormap object";
  let arguments = (ins TT_PtrType:$desc_ptr);
  let assemblyFormat = [{
    $desc_ptr attr-dict `:` qualified(type($desc_ptr))
  }];
}

def TTNG_PrefetchTensormapOp
    : TTNG_Op<"prefetch_tensormap", [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let summary = "Prefetch a tensormap descriptor object into cache";

  let description = [{
    Prefetches a TMA tensor map descriptor into cache. This is a
    performance hint that warms the cache for a subsequent TMA operation
    that references the same descriptor.
  }];

  let arguments =
      (ins Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc);
  let assemblyFormat = [{
    $desc attr-dict `:` qualified(type($desc))
  }];
}

//===----------------------------------------------------------------------===//
// SubtiledRegionOp
//===----------------------------------------------------------------------===//

def TTNG_SubtiledRegionOp
    : TTNG_Op<"subtiled_region", [IsolatedFromAbove, RecursiveMemoryEffects,
                                  AttrSizedOperandSegments]> {
  let summary = "Encapsulates a subtiling pattern for epilogue operations";

  let description = [{
    The `ttng.subtiled_region` operation is `IsolatedFromAbove`: all values
    used in the tile body must be passed as `perTileArgs` or `sharedArgs`.

    - `perTileArgs`: `numTiles * K` operands grouped by position. For K
      per-tile arg positions and N tiles, operands [j*N .. (j+1)*N) are
      the values for position j across all tiles.
    - `sharedArgs`: M operands broadcast identically to all tiles.
    - `numTiles`: the number of tile replications during lowering.

    Tile block arguments are ordered:
      [perTile0, ..., perTileK-1, shared0, ..., sharedM-1, tileIdx?]

    The optional trailing `i32` tile index argument receives the concrete
    tile index (0, 1, ...) during lowering.

    If the tile body yields M values, the op produces `numTiles * M` results,
    grouped by yield position: for each yield position j, one result per tile
    in tile order. This matches the argument order of `tt.join`.
  }];

  let arguments = (ins Variadic<AnyType>:$perTileArgs,
      Variadic<AnyType>:$sharedArgs, I32Attr:$numTiles);

  let results = (outs Variadic<AnyType>:$results);

  let regions = (region SizedRegion<1>:$tileRegion);

  let extraClassDeclaration = [{
    /// Append a shared arg and add a corresponding tile block argument.
    /// Returns the new tile block argument.
    BlockArgument addSharedArg(Value value);

    /// Append a NEW per-tile arg position (the inverse of removePerTilePosition):
    /// `perTileValues` must have exactly numTiles entries (value for tile 0, 1,
    /// ...). Appends them as the last per-tile position (operands
    /// [K*numTiles + t]) and inserts one tile block argument at the end of the
    /// per-tile block args (before the shared args / tileIdx), preserving the
    /// [perTile.., shared.., tileIdx] ordering. All entries must share a type.
    /// Returns the new tile block argument (which lowering substitutes with
    /// `perTileValues[t]` for tile t). Used to thread a per-tile token/barrier
    /// for inside->outside subtiled channels whose numTiles siblings are
    /// distinct buffers (each tile handshakes only its own sibling's barrier).
    ::mlir::BlockArgument addPerTilePosition(::mlir::ValueRange perTileValues);

    /// Erase per-tile arg position `posIdx` (0-based among the K positions):
    /// removes its numTiles operands and the matching tile block argument,
    /// preserving the [perTile.., shared.., tileIdx] ordering and the
    /// [j*numTiles+t] layout of the remaining positions.
    void removePerTilePosition(unsigned posIdx);

    /// Number of per-tile arg positions (K). Each position has numTiles
    /// operands in perTileArgs.
    unsigned getNumPerTilePositions() {
      return getPerTileArgs().size() / getNumTiles();
    }

    /// True if the tile body has the trailing optional i32 tile-index block
    /// argument (set to `arith.constant t` per tile during lowering).
    bool hasTileIndex();

    /// Returns the trailing tile-index block argument, or null if absent.
    ::mlir::BlockArgument getTileIndexArg();
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// SubtiledRegionYieldOp
//===----------------------------------------------------------------------===//

def TTNG_SubtiledRegionYieldOp
    : TTNG_Op<"subtiled_region_yield", [Pure, Terminator, ReturnLike,
                                        ParentOneOf<["SubtiledRegionOp"]>]> {
  let summary =
      "Terminate a region of subtiled_region and optionally yield values";

  let description = [{
    Terminates the tile region of a `subtiled_region` op. The yielded
    values become per-tile results of the enclosing op.
  }];

  let arguments = (ins Variadic<AnyType>:$results);
  let assemblyFormat = "($results^ `:` type($results))? attr-dict";
}

#endif
