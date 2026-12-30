/*
 * Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TRITON_AMDGPU_OPS
#define TRITON_AMDGPU_OPS

include "mlir/IR/OpBase.td"
include "triton/Dialect/Triton/IR/TritonDialect.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonAttrDefs.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "triton/Dialect/Triton/IR/TritonOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUMemoryEffects.td"

include "mlir/IR/EnumAttr.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td" // Pure
include "TritonAMDGPUDialect.td"
include "TritonAMDGPUAttrDefs.td"
include "TritonAMDGPUTypes.td"
include "TritonAMDGPUOpInterfaces.td"


class TT_AMDGPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<TritonAMDGPU_Dialect, mnemonic, !listconcat(traits, [])>;

//
// Interfaces
//
def GlobalMemory : Resource<"::mlir::triton::GlobalMemory">;
def L2Cache : Resource<"::mlir::triton::amd::L2Cache">;

//===----------------------------------------------------------------------===//
// ExtractSliceOp
//===----------------------------------------------------------------------===//

def ExtractSliceOp : TT_AMDGPU_Op<"extract_slice", [Pure]> {
  let summary = "extract slice operation";
  let description = [{
    The "extract_slice" operation enables extracting a slice of a tensor in
    registers.

    The "extract_slice" operation supports the following arguments:

    * source: the base tensor on which to create a view tensor
    * offsets: offsets into the base tensor at which to create the view

    In distributed layouts, tensors are divided into CTA tiles.
    A CTA tile represents the smallest contiguous portion of a tensor that is
    distributed across all threads and warps within a workgroup.
    The ExtractSlice operation extracts a portion of the tensor that is a
    multiple of CTA tiles.

    The source and destination must have matching linear layouts at the CTA
    tile level. This ensures that the extract_slice is a no-op, meaning no data
    rearrangement between threads is required to extract the destination tensor
    with the given shape and layout.

      +-------+-------+
      |  W0   |  W1   |
      |       |       |
      |   +   |   +   |
      |  W2   |  W3   |  <-- Single CTA tile (distributed across warps W0-W3)
      |       |       |
      |   +   |   +   |
      |       |       |
      +-------+-------+
      |          Source Tensor                    Extracted Slice
      |             .                           +--------------+
      |             .                           |  W0  |  W1   |
      |             .                           |      |       |
      |                                         |  +   |   +   |
      |                                         |  W2  |  W3   |
      |                                         |      |       |
      |                                         |  +   |   +   |
      |                                         |      |       |
      |                                         +-------+------+
      |                                         |  W0  |   W1  |
      |                                         |      |       |
      |                                         |  +   |   +   |
      |                                         |  W2     W3   |
      |                                         |      |       |
      |                                         |  +   |   +   |
      |                                         |      |       |
      |                                         +--------------+


    This op is designed to work on logical tensors directly, avoiding the need
    for complex layout reinterpretation or reshaping. For example, the tt.split
    operation only supports splitting along the innermost dimension,
    and requires that the resulting innermost dimension provide 2 elements per thread,
    distributed across registers. In contrast, extract_slice op imposes no constraints
    on the extraction dimension or the size of dimensions.

    Example 1:

    ```mlir
    #blocked = #ttg.blocked<{sizePerThread = [1, 8],
        threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [0, 1]}>
    #blocked1 = #ttg.blocked<{sizePerThread = [1, 8],
        threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [0, 1]}>
    %1 = ttg.convert_layout %0 : tensor<128x128xf16, #blocked>
        -> tensor<128x128xf16, #blocked1>
    // create a slice of base tensor %1 with static offsets
    %2 = amdg.extract_slice %0 [0, 0] :
      tensor<128x128xf16, #blocked1> to tensor<128x32xf16, #blocked1>
    ```

    Example 1 shows how "extract_slice" operation may be used. In this example a
    new slice of 128x32 is created. "extract_slice" works on tensors
    where the desired slice has the same layout on a CTA tile as the source tensor.
    "%0" cannot be sliced directly as the resulting slice does not satisfy this condition.
    Therefore it needs to be converted to a layout suitable for slicing.
    "#blocked1" layout is appropriate for this as it keeps the
    sizePerThread the same thus keeping coalescing properties the same.
    In order to utilize all threads in a warp, "threadsPerWarp" is set to
    [16,4] for this new layout. This layout conversion carried out before
    using "extract_slice" ensures slicing still uses all threads efficiently. The
    size of the slice is determined by the result type.
    }];

  let arguments = (ins AnyRankedTensor:$source,
      DenseI64ArrayAttr:$static_offsets);
  let results = (outs AnyRankedTensor:$result);

  let extraClassDeclaration = [{
    std::array<unsigned, 3> getArrayAttrMaxRanks() {
      unsigned rank = getSource().getType().getRank();
      return {rank, rank, rank};
    }
  }];

  let assemblyFormat = [{
    $source $static_offsets attr-dict `:` type($source) `to` type($result)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def ConcatOp : TT_AMDGPU_Op<"concat", [Pure]> {
  let summary = "concat operation";
  let description = [{
    The "concat" operation combines a list of source n-dimensional tensors into a single larger destination tensor.

    All source tensors must have the same shape, element type, and encoding.
    The concatenation dimension is inferred from the source and destination shapes provided by the user.
    For example, two tensors of shape 64x128 can produce a destination shape of 128x128,
    indicating concatenation along dimension 0; or 64x256, indicating concatenation along dimension 1.

    Generally, source tensors passed as op arguments can be arranged into the resulting shape in multiple ways.
    For example, given four tensors of shape 64x64:
      concat s0<64x64>, s1<64x64>, s2<64x64>, s3<64x64> -> <128x128>

    They can be laid out in different configurations within the result tensor:
      1) s0 s1     2) s0 s2
         s2 s3        s1 s3

    From a logical tensor perspective, the source tensors are treated as elements of a tensor of tensors.
    In other words, the 1-D array of input tensors is conceptually reshaped into an n-D grid.
    The semantics of this op assume a row-major order (or its n-D generalization),
    meaning the fastest-varying dimension is filled first, and the slowest-varying dimension is filled last.
    In the example above, this corresponds to layout 1).

    The source and destination tensors must have identical linear layouts at the CTA tile level.
    That is, all base vectors for input dimensions must match, except for the register input dimension.
    The register basis must align on the subset that defines the logical tensor shape of a single CTA tile.

    This ensures that the concatenation is a no-op, meaning no data rearrangement among threads is required
    to assemble the destination tensor with the given shape and layout.
    However, the order of CTA tiles within the layout does not need to match between source and destination layouts.
    It is the responsibility of the op's lowering logic to handle this correctly.

    This op is designed to work on logical tensors directly, avoiding the need for complex layout reinterpretation or reshaping.
    For example, the `tt.join` operation only supports concatenation along the innermost dimension,
    and requires that the resulting innermost dimension provide 2 elements per thread, distributed across registers.
    In contrast, this `concat` op imposes no constraints on the concatenation dimension or the size of dimensions.

    * sources: a list of the input tensors.

    Example 1:

    ```mlir
    #blocked = #ttg.blocked<{sizePerThread = [1, 8],
        threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
    %0 = amdg.concat %arg0, %arg1: tensor<32x64xf32, #blocked>,tensor<32x64xf32, #blocked>,
      -> tensor<64x64xf32, #blocked>
    ```

    Example 2:
    ```mlir
    #src_layout = #ttg.linear<{register=[[0, 1], [0, 2], [0, 8], [0, 16], [0, 64], [64, 0]], lane=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]], warp=[[0, 32], [32, 0]], block=[]}>
    #dst_layout = #ttg.linear<{register=[[0, 1], [0, 2], [0, 8], [0, 16], [0, 64], [0, 128], [64, 0], [128, 0]], lane=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]], warp=[[0, 32], [32, 0]], block=[]}>
    %0 = amdg.concat %arg0, %arg1, %arg2, %arg3 : tensor<128x128xf16, #src_layout>, tensor<128x128xf16, #src_layout>, tensor<128x128xf16, #src_layout>,
                                                    tensor<128x128xf16, #src_layout> -> tensor<256x256xf16, #dst_layout>
    ```

    }];

  let arguments = (ins Variadic<TT_Tensor>:$sources);
  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $sources attr-dict `:` type($sources) `->` type($result)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// CondBarrierOp
//===----------------------------------------------------------------------===//

def CondBarrierOp : TT_AMDGPU_Op<"cond_barrier"> {
  let summary =
      "Conditionally set barriers to synchronize partial threads in a block";

  let description = [{
      condBarrierOp sets barrier instruction only when the given argument is true.
      This provides a way to synchronize partial threads in a block, deliberately
      diverges the execution sequences. However, user should guarantee all threads
      converge at the end by calling condBarrierOp(true) with the remaining threads.
      Conceptually, this is similar to having an execution barrier inside an if statement.
      This op allows us to avoid blocking the whole block when suitable to help scheduling.
      NB. This doesn't set any memory fence.
  }];

  let arguments = (ins I1:$pred);

  let assemblyFormat = "$pred attr-dict";
}

// The base of a buffer load or store: a scalar global pointer, from which the
// compiler builds a default descriptor, or an explicit buffer descriptor.
def TTAMDG_BufferBase : AnyTypeOf<[TT_Ptr, TritonAMDGPU_BufferDescType]>;

// The scalar offset of a buffer load or store: one i32 for every element, or
// an i32 tensor shaped like the offsets.
def TTAMDG_ScalarOffset : AnyTypeOf<[I32, I32Tensor]>;

//===----------------------------------------------------------------------===//
// MakeBufferDescOp
//===----------------------------------------------------------------------===//

def MakeBufferDescOp : TT_AMDGPU_Op<"make_buffer_desc", [
  Pure,
  TypesMatchWith<"result element type matches the pointee type of base", "base", "result",
                 "::mlir::triton::amdgpu::BufferDescType::get($_self.getContext(), "
                 "::mlir::cast<::mlir::triton::PointerType>($_self).getPointeeType())">,
]> {
  let summary = "Build a buffer resource descriptor";
  let description = [{
    Builds a buffer resource descriptor (V#) from the hardware fields the
    program controls. All operands are scalars, so the descriptor is uniform
    and lives in SGPRs.

    - `base`: the global base address.
    - `num_records`: the number of bytes accessible from `base`, read as an
      unsigned 32-bit value.

    The hardware checks each access, or each 4-byte piece of an access wider
    than 4 bytes, against `num_records`: in bytes from `base`, it is in bounds
    only if `soffset + offset + size <= num_records`.
    Out-of-bounds loads return zero and stores are dropped.

    The remaining descriptor bits (stride, data format, swizzling, thread-ID
    addressing, out-of-bounds mode) are set by the compiler for the target;
    the stride is zero, so accesses are raw (unstructured).
  }];
  let arguments = (ins
    TT_Ptr:$base,
    I32:$num_records
  );
  let results = (outs TritonAMDGPU_BufferDescType:$result);

  let hasVerifier = 1;

  let assemblyFormat = [{
    $base `,` $num_records attr-dict `:` qualified(type($base)) `->` qualified(type($result))
  }];
}

//===----------------------------------------------------------------------===//
// AssumeUniformOp
//===----------------------------------------------------------------------===//

def TT_AMDGPU_UniformScalar : AnyTypeOf<[I16, I32, I64, F16, BF16, F32, F64, TT_Ptr],
                                        "16/32/64-bit scalar or pointer">;

def AssumeUniformOp : TT_AMDGPU_Op<"assume_uniform", [Pure, SameOperandsAndResultType]> {
  let summary = "Assert that a scalar value is wave-uniform";

  let description = [{
    Returns `src` unchanged, but tells the backend that its value is the same in
    every lane of the wave. Lowers to `llvm.amdgcn.readfirstlane`, which makes
    the result uniform by construction as far as LLVM's uniformity analysis is
    concerned.
  }];

  let arguments = (ins TT_AMDGPU_UniformScalar:$src);
  let results = (outs TT_AMDGPU_UniformScalar:$result);

  let assemblyFormat = "$src attr-dict `:` type($src)";
}

//===----------------------------------------------------------------------===//
// BufferLoadOp
//===----------------------------------------------------------------------===//

def BufferLoadOp
    : TT_AMDGPU_Op<
          "buffer_load",
          [FoldTruePredicate, SameLoadStoreOperandsAndResultEncoding, AttrSizedOperandSegments,
           BufferOpInterface, DeclareOpInterfaceMethods<PredicatedOpInterface>,
           MixedRadixLayoutTrait,
           TypesMatchWith<"result element type matches the element type of ptr", "result", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
           TypesMatchWith<"result and offsets have the same shape", "result",
                          "offsets", "getI32SameShape($_self)">,
           TypesMatchWith<"result and mask have the same shape", "result",
                          "mask", "getI1SameShape($_self)",
                          "(cast<BufferLoadOp>($_op).getMask() == nullptr) || "
                          "std::equal_to<>()">,
           TypesMatchWith<"result and other have the same type", "result",
                          "other", "$_self",
                          "(cast<BufferLoadOp>($_op).getOther() == nullptr) || "
                          "std::equal_to<>()">,
]> {
  let summary = "Load from a scalar base pointer and a tensor offset";
  let description = [{
      AMD Buffer load operation. Buffer store is similar to
      a normal store but it accesses global memory via a scalar base pointer
      and a tensor of offsets instead of a tensor of pointers. The other fields
      are similar to a normal load, i.e., the `mask` is a boolean vector that
      determines if a given element should be read from memory, and `other` is the
      element that should be returned on lane `i` when `mask[i] == 0`.
      Stride is the distance between the beginning of contiguous memory chunks.
      When performing a load of a block, the `stride` is the address difference between
      the first elements of each row in bytes. Compiler tries to obtain the `stride`
      when it converts to the buffer ops because it is important for optimizing
      the cache memory access.
      Contiguity is the maximum number of elements that can be loaded in a single vector
      with the given layout and mask.
      This allows to use buffer_load even if the alignment cannot be proven based on IR.

      `ptr` and `soffset` are described in BufferOpInterface.
      `scope` makes the loaded data visible at that scope (it is not atomic
      and orders nothing).
    }];
  let arguments = (ins
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to load from", [MemRead<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<I32>:$stride,
      OptionalAttr<AnyAttr>:$cachePolicy,
      Optional<TT_BoolTensor>:$mask,
      Optional<TT_Tensor>:$other,
      DefaultValuedAttr<I32Attr, "1">:$contiguity,
      Optional<TTAMDG_ScalarOffset>:$soffset,
      OptionalAttr<TT_MemSyncScopeAttr>:$scope
    );
  let results = (outs TT_Tensor:$result);

  let hasVerifier = 1;

  let assemblyFormat = [{
      $ptr `[` $offsets `]` (`,` $mask^)? (`,` $other^)?
      (`stride` `=` $stride^)? (`soffset` `=` $soffset^ `:` type($soffset))?
      attr-dict `:` qualified(type($ptr)) `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// BufferLoadToLocalOp
//===----------------------------------------------------------------------===//

def BufferLoadToLocalOp
    : TT_AMDGPU_Op<
          "buffer_load_to_local",
          [FoldTruePredicate, GlobalToLocalCopyTrait, CommitGroupCopyToLocalTrait, AttrSizedOperandSegments, BufferOpInterface,
           DeclareOpInterfaceMethods<PredicatedOpInterface>,
           MixedRadixLayoutTrait,
           TypesMatchWith<"dest element type matches the element type of ptr", "dest", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
           TypesMatchWith<"infer mask shape from offsets",
                          "offsets", "mask", "getI1SameShape($_self)",
                          "(cast<BufferLoadToLocalOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
           TypesMatchWith<"other matches shape and layout of offsets and the element type matches the element type of ptr",
                          "offsets", "other", "cast<TensorType>($_self).clone(::mlir::triton::amdgpu::getBufferElementType($ptr.getType()))",
                          "(cast<BufferLoadToLocalOp>($_op).getOther() == nullptr) || std::equal_to<>()">,
]> {
  let summary =
      "Load from a scalar base pointer and a tensor offset to shared memory";
  let description = [{
      AMD Buffer load operation. Similar to amdg.buffer_load op but directly writes to shared memory instead of into registers.
      Contiguity is a trusted positive power-of-two lower bound on consecutive
      elements available in the final offsets and mask layout. This allows
      buffer_load_to_local to vectorize when alignment or mask uniformity cannot be proven from the IR.

      `ptr` and `soffset` are described in BufferOpInterface; an
      out-of-bounds element writes zero to `dest`. `scope` makes the loaded
      data visible at that scope.
    }];
  let arguments = (ins
      Arg<TTG_MemDescType, "Shared memory slice to write to", GenericSharedWrite>:$dest,
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to load from", [MemRead<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<TT_BoolTensor>:$mask,
      Optional<TT_Tensor>:$other,
      Optional<I32>:$stride,
      OptionalAttr<AnyAttr>:$cachePolicy,
      DefaultValuedAttr<I32Attr, "1">:$contiguity,
      Optional<I32>:$soffset,
      OptionalAttr<TT_MemSyncScopeAttr>:$scope
    );
  let results = (outs TTG_AsyncToken:$token);

  let hasVerifier = 1;

  let assemblyFormat = [{
      $ptr `[` $offsets `]` (`mask` `=` $mask^)? (`other` `=` $other^)? (`stride` `=` $stride^)?
      (`soffset` `=` $soffset^)?
      oilist(`cachePolicy` `=` $cachePolicy) `into` $dest
      attr-dict `:` qualified(type($ptr)) `[` type($offsets) `]` type($other) `->` type($dest)
    }];
}

//===----------------------------------------------------------------------===//
// GlobalReduceOp
//===----------------------------------------------------------------------===//

def GlobalReduceOp : TT_AMDGPU_Op<"global_reduce", [
  AtomicOpInterface,
  SameOperandsShape,
  SameOperandsEncoding,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"ptr type matches value type", "val", "ptr",
                 "getPointerTypeSameShape($_self)">,
  TypesMatchWith<"mask type matches value type", "val", "mask",
                 "getI1SameShape($_self)",
                 "($_op.getOperands().size() <= 2) || std::equal_to<>()">
]> {
  let summary = "Global reduction for TDM emulation";
  let description = [{
    Atomically reduces each active value into its global pointer, with release
    ordering and GPU scope. The global-reduction lowering pass orders the
    operation against asynchronous TDM accesses and replaces it with atomics.
  }];
  let arguments = (ins
    TT_AtomicRMWAttr:$atomic_rmw_op,
    Arg<TT_PtrTensor, "Global element pointers", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
    TT_Tensor:$val,
    Optional<TT_BoolTensor>:$mask
  );
  let assemblyFormat = [{
    $atomic_rmw_op `,` $ptr `,` $val (`,` $mask^)? attr-dict `:` type(operands)
  }];
  let extraClassDeclaration = [{
    ::mlir::triton::MemSemantic getSem() { return ::mlir::triton::MemSemantic::RELEASE; }
  }];
}

//===----------------------------------------------------------------------===//
// BufferAtomicRMWOp
//===----------------------------------------------------------------------===//

def BufferAtomicRMWOp
    : TT_AMDGPU_Op<
          "buffer_atomic_rmw",
          [AtomicOpInterface, FoldTruePredicate, AttrSizedOperandSegments,
           SameLoadStoreOperandsAndResultEncoding,
           BufferOpInterface, DeclareOpInterfaceMethods<PredicatedOpInterface>,
           TypesMatchWith<"result element type matches the value type",
                          "result", "value", "$_self">,
           TypesMatchWith<"result element type matches the pointed type of ptr",
                          "result", "ptr", "$_self",
                          "::mlir::triton::elementTypeMatchesPointee">,
           TypesMatchWith<"result and offsets have the same shape", "result",
                          "offsets", "getI32SameShape($_self)">,
           TypesMatchWith<"result and mask have the same shape", "result",
                          "mask", "getI1SameShape($_self)",
                          "(cast<BufferAtomicRMWOp>($_op).getMask() == "
                          "nullptr) || std::equal_to<>()">,
           TypesMatchWith<"value element type matches the pointed type of ptr",
                          "value", "ptr", "$_self",
                          "::mlir::triton::elementTypeMatchesPointee">,
           TypesMatchWith<"value and offsets have the same shape", "value",
                          "offsets", "getI32SameShape($_self)">,
           TypesMatchWith<"value and mask have the same shape", "value", "mask",
                          "getI1SameShape($_self)",
                          "(cast<BufferAtomicRMWOp>($_op).getMask() == "
                          "nullptr) || std::equal_to<>()">,
]> {
  let summary = "Atomic RMW op which reads, modifies, and writes to a scalar "
                "base pointer and a tensor offset";
  let description = [{
        AMD Buffer atomic RMW operation. Buffer atomics are similar to normal atomics, but access global memory via a
        scalar base pointer and a tensor of offsets instead of a tensor of pointers.
        Similar to other buffer ops, the `mask` is a boolean vector that determines if a given element should be processed with
        the atomic RMW op. Elements with `mask[i] == 0` are dropped (i.e., the atomic is not executed).
        Similar to TT_AtomicRMWOp: Buffer atomic RMW ops load data at $ptr, do $rmw_op with $val, and store result to $ptr with
        the specified memory semantics and scope. Atomic RMW ops return the pre-op value if used, otherwise the value is implicitly dropped.
        Stride is the distance between the beginning of contiguous memory chunks. When performing a RMW, the `stride` is
        the address difference between the first elements of each row in bytes. Compiler tries to obtain the `stride`
        when it converts to the buffer ops because it is important for optimizing the cache memory access.
        Contiguity is the maximum number of elements that can be processed by one vector atomic with the given layout
        and mask. This preserves alignment information proven before canonicalizing the pointer to buffer form.
        On gfx1250, cluster_scope opts into shader-engine scope instead of the default device scope.
        The caller must place all workgroups updating each location in one cluster. Other targets reject this opt-in.
    }];
  let arguments = (ins TT_AtomicRMWAttr:$atomic_rmw_op,
      Arg<TT_Ptr, "Global memory pointer",
          [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets, TT_Tensor:$value, Optional<I32>:$stride,
      TT_MemSemanticAttr:$sem, TT_MemSyncScopeAttr:$scope,
      Optional<TT_BoolTensor>:$mask,
      DefaultValuedAttr<I32Attr, "1">:$contiguity,
      DefaultValuedAttr<BoolAttr, "false">:$cluster_scope);
  let results = (outs TT_Tensor:$result);

  let hasVerifier = 1;

  let assemblyFormat = [{
        $atomic_rmw_op `,` $sem `,` $scope `,` $value `,` $ptr `[` $offsets `]` (`,` $mask^)?
        (`stride` `=` $stride^)?
        attr-dict `:` qualified(type($ptr)) `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// BufferAtomicCASOp
//===----------------------------------------------------------------------===//
def BufferAtomicCASOp
    : TT_AMDGPU_Op<
          "buffer_atomic_cas",
          [AtomicOpInterface, SameLoadStoreOperandsAndResultEncoding,
           BufferOpInterface,
           TypesMatchWith<"result element type matches the val type", "result",
                          "val", "$_self">,
           TypesMatchWith<"result element type matches the cmp type", "result",
                          "cmp", "$_self">,
           TypesMatchWith<"result element type matches the pointed type of ptr",
                          "result", "ptr", "$_self",
                          "::mlir::triton::elementTypeMatchesPointee">,
           TypesMatchWith<"result and offsets have the same shape", "result",
                          "offsets", "getI32SameShape($_self)">,
           TypesMatchWith<"val and offsets have the same shape", "val",
                          "offsets", "getI32SameShape($_self)">,
           TypesMatchWith<"val and cmp have the same shape", "val", "cmp",
                          "$_self">,
]> {
  let summary = "Atomic CAS op which does compare-exchange to a scalar base "
                "pointer and a tensor offset";
  let description = [{
        AMD Buffer Atomic CAS operation. Buffer atomics are similar to normal atomics, but access global memory via a
        scalar base pointer and a tensor of offsets instead of a tensor of pointers.
        Similar to TT_AtomicCASOp: Buffer atomic CAS op loads data at $ptr, and stores $val to $ptr atomically if value at $ptr equals $cmp, with
        the specified memory semantics and scope. Atomic CAS ops return the pre-op value if used, otherwise the value is implicitly dropped.
        Stride is the distance between the beginning of contiguous memory chunks. When performing a CAS, the `stride` is
        the address difference between the first elements of each row in bytes. Compiler tries to obtain the `stride`
        when it converts to the buffer ops because it is important for optimizing the cache memory access.
    }];
  let arguments =
      (ins Arg<TT_Ptr, "Global memory pointer",
               [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
          I32Tensor:$offsets, TT_Tensor:$cmp, TT_Tensor:$val,
          Optional<I32>:$stride, TT_MemSemanticAttr:$sem,
          TT_MemSyncScopeAttr:$scope);
  let results = (outs TT_Tensor:$result);

  let hasVerifier = 1;

  let assemblyFormat = [{
        $sem `,` $scope `,` $cmp `,` $val `,` $ptr `[` $offsets `]`
        (`stride` `=` $stride^)?
        attr-dict `:` qualified(type($ptr)) `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// BufferStoreOp
//===----------------------------------------------------------------------===//

def BufferStoreOp
    : TT_AMDGPU_Op<
          "buffer_store",
          [FoldTruePredicate, AttrSizedOperandSegments, SameLoadStoreOperandsEncoding,
           BufferOpInterface, DeclareOpInterfaceMethods<PredicatedOpInterface>,
           MixedRadixLayoutTrait,
           TypesMatchWith<"value element type matches the element type of ptr", "value", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
           TypesMatchWith<"value and offsets have the same shape", "value",
                          "offsets", "getI32SameShape($_self)">,
           TypesMatchWith<"value and mask have the same shape", "value", "mask",
                          "getI1SameShape($_self)",
                          "(cast<BufferStoreOp>($_op).getMask() == nullptr) || "
                          "std::equal_to<>()">,
]> {
  let summary = "Store into scalar base pointer and a tensor offset";
  let description = [{
      AMD Buffer store operation. Buffer store is similar to
      normal store but it accesses global memory via a scalar base pointer
      and a tensor of offsets instead of a tensor of pointers. The other fields
      are similar to a normal store , i.e., the `mask` is a boolean vector that
      determines if a given element should be written to memory, and `value` is the
      tensor of elements that should be written on lane `i` when `mask[i] == 1`.
      Stride is the distance between the beginning of contiguous memory chunks.
      When performing a block store, the `stride` is the address difference between
      the first elements of each row in bytes. Compiler tries to obtain the `stride`
      when it converts to the buffer ops because it is important for optimizing
      the cache memory access.
      Contiguity is the maximum number of elements that can be stored in a single vector
      with the given layout and mask.
      This allows to use buffer_store even if the alignment cannot be proven based on IR.

      `ptr` and `soffset` are described in BufferOpInterface; an
      out-of-bounds element is dropped. `scope` makes the stored data available at
      that scope (it is not atomic and orders nothing).
    }];
  let arguments = (ins
      TT_Tensor:$value,
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to write to", [MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<I32>:$stride,
      OptionalAttr<AnyAttr>:$cachePolicy,
      Optional<TT_BoolTensor>:$mask,
      DefaultValuedAttr<I32Attr, "1">:$contiguity,
      Optional<TTAMDG_ScalarOffset>:$soffset,
      OptionalAttr<TT_MemSyncScopeAttr>:$scope
    );

  let assemblyFormat = [{
      $value `,` $ptr `[` $offsets `]` (`,` $mask^)?
      (`stride` `=` $stride^)? (`soffset` `=` $soffset^ `:` type($soffset))?
      attr-dict `:` qualified(type($ptr)) `->` type($value)
    }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// BufferAtomicLoadOp
//===----------------------------------------------------------------------===//

def BufferAtomicLoadOp : TT_AMDGPU_Op<"buffer_atomic_load", [
  FoldTruePredicate,
  AttrSizedOperandSegments,
  SameLoadStoreOperandsAndResultEncoding,
  DeclareOpInterfaceMethods<AtomicOpInterface, ["loadsResultOnAllLanes"]>,
  TypesMatchWith<"result element type matches the element type of ptr", "result", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"result and offsets have the same shape", "result", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"result and mask have the same shape", "result", "mask", "getI1SameShape($_self)",
                 "(cast<BufferAtomicLoadOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
]>{
    let summary = "Atomically load from a buffer";
    let description = [{
      The buffer counterpart of `tt.atomic_load`: each element is loaded
      atomically, as a relaxed or acquire load at `scope`. Addressing and
      bounds follow `amdg.buffer_load` (`ptr` is a scalar pointer or a buffer
      descriptor; `offsets` and `soffset` count elements). Masked-off and
      out-of-bounds elements read zero. The load is never removed, merged or
      hoisted, so it can poll a flag.

      By default one thread loads each logical element and the compiler
      distributes that value to every register replicating the element, so
      all replicas agree. With `load_all_lanes`, every thread owning a
      register copy issues its own relaxed load instead, across lanes, waves
      and CTAs alike: there is no replica deduplication, shuffle,
      shared-memory broadcast, or barrier. Replicas may therefore observe
      different values while another agent is updating memory, so this form
      is for protocols that accept that, such as repeating the load until
      each owner's copy carries an expected tag.
    }];
    let arguments = (ins
      // Like tt.atomic_load, model the load as also writing so that
      // canonicalization and LICM keep polling loads.
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to load from",
          [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<TT_BoolTensor>:$mask,
      Optional<TTAMDG_ScalarOffset>:$soffset,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope,
      DefaultValuedAttr<BoolAttr, "false">:$load_all_lanes
    );
    let results = (outs TT_Tensor:$result);

    let hasVerifier = 1;

    let assemblyFormat = [{
      $sem `,` $scope `,` $ptr `[` $offsets `]` (`,` $mask^)? (`soffset` `=` $soffset^ `:` type($soffset))?
      attr-dict `:` qualified(type($ptr)) `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// BufferAtomicStoreOp
//===----------------------------------------------------------------------===//

def BufferAtomicStoreOp : TT_AMDGPU_Op<"buffer_atomic_store", [
  FoldTruePredicate,
  AttrSizedOperandSegments,
  SameLoadStoreOperandsEncoding,
  AtomicOpInterface,
  TypesMatchWith<"value element type matches the element type of ptr", "value", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"value and offsets have the same shape", "value", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"value and mask have the same shape", "value", "mask", "getI1SameShape($_self)",
                 "(cast<BufferAtomicStoreOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
]>{
    let summary = "Atomically store to a buffer";
    let description = [{
      The buffer counterpart of `tt.atomic_store`: each element is stored
      atomically, as a relaxed or release store at `scope`. Addressing and
      bounds follow `amdg.buffer_store`; masked-off and out-of-bounds elements
      are dropped.
    }];
    let arguments = (ins
      TT_Tensor:$value,
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to store to",
          [MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<TT_BoolTensor>:$mask,
      Optional<TTAMDG_ScalarOffset>:$soffset,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope
    );

    let hasVerifier = 1;

    let assemblyFormat = [{
      $sem `,` $scope `,` $value `,` $ptr `[` $offsets `]` (`,` $mask^)? (`soffset` `=` $soffset^ `:` type($soffset))?
      attr-dict `:` qualified(type($ptr)) `->` type($value)
    }];
}

//===----------------------------------------------------------------------===//
// MaskedLoadOp
//===----------------------------------------------------------------------===//
def MaskedLoadOp : TT_AMDGPU_Op<"masked_load", []> {
  let summary = "Masked load operation";
  let description = [{
    Load operation with masking and multicast support. If the mask is true, loads from the given pointer. Works with LLVM types as a utility op for making LLVM conversion easier.
    On architectures supporting multicast, the `multicastMask`specifies which CTAs in the cluster request the same data. This allows the hardware to efficiently broadcast the
    data to multiple CTAs in the cluster.
  }];
  let arguments = (ins LLVM_AnyPointer:$ptr, I1:$mask, LLVM_Type:$falseVal,
      Optional<I32>:$multicastMask,
      DefaultValuedAttr<TT_CacheModifierAttr,
                        "::mlir::triton::CacheModifier::NONE">:$cache,
      DefaultValuedAttr<TT_EvictionPolicyAttr,
                        "triton::EvictionPolicy::NORMAL">:$evict,
      DefaultValuedAttr<BoolAttr, "false">:$isVolatile,
      DefaultValuedAttr<BoolAttr, "false">:$forceNoAlias);

  let results = (outs LLVM_Type:$result);

  let assemblyFormat = [{
    $ptr `,` $mask `,` $falseVal (`,` $multicastMask^)?
    oilist(`cacheModifier` `=` $cache | `evictionPolicy` `=` $evict)
    (`volatile` $isVolatile^)?
    (`forceNoAlias` $forceNoAlias^)?
    attr-dict `:` functional-type(operands, results)
  }];
}

//===----------------------------------------------------------------------===//
// MaskedStoreOp
//===----------------------------------------------------------------------===//
def MaskedStoreOp : TT_AMDGPU_Op<"masked_store", []> {
  let summary = "Masked Store operation";
  let description = [{
    Store operation with masking support. If the mask is true, Store from the given pointer. Works with LLVM types as a utility op for making LLVM conversion easier.
  }];
  let arguments = (ins LLVM_AnyPointer:$ptr, LLVM_Type:$value, I1:$mask,
      DefaultValuedAttr<TT_CacheModifierAttr,
                        "::mlir::triton::CacheModifier::NONE">:$cache,
      DefaultValuedAttr<TT_EvictionPolicyAttr,
                        "triton::EvictionPolicy::NORMAL">:$evict,
      DefaultValuedAttr<BoolAttr, "false">:$forceNoAlias);

  let assemblyFormat = [{
    $ptr `,` $value `,` $mask
    oilist(`cacheModifier` `=` $cache | `evictionPolicy` `=` $evict)
    (`forceNoAlias` $forceNoAlias^)?
    attr-dict `:` type(operands)
  }];
}

//===----------------------------------------------------------------------===//
// PackedDot2Op
//===----------------------------------------------------------------------===//

def PackedDot2Op
    : TT_AMDGPU_Op<"packed_dot2",
                   [Pure, Elementwise, SameOperandsAndResultShape,
                    SameOperandsAndResultEncoding]> {
  let summary = "Compute an FP32 dot product of two packed FP16 or BF16 pairs";

  let description = [{
    Interpret each i32 element of `lhs` and `rhs` as two packed values of
    `input_type` and compute
    `lhs[0] * rhs[0] + lhs[1] * rhs[1] + acc` in FP32.

    FP16 lowers to `llvm.amdgcn.fdot2`; BF16 lowers to
    `llvm.amdgcn.fdot2.f32.bf16`. LLVM therefore retains the DOT instruction
    semantics needed by AMDGPU scheduling and hazard recognition.
  }];

  let arguments = (ins RankedTensorOf<[I32]>:$lhs,
                       RankedTensorOf<[I32]>:$rhs,
                       RankedTensorOf<[F32]>:$acc,
                       TypeAttr:$input_type);
  let results = (outs RankedTensorOf<[F32]>:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs `,` $acc attr-dict
        `:` type($lhs) `,` type($rhs) `,` type($acc) `->` type($result)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScaledUpcastFp4Op
//===----------------------------------------------------------------------===//

def ScaledUpcastFp4Op : TT_AMDGPU_Op<"scaled_upcast_fp4", [Pure, EfficientLayoutOpInterface, DeclareOpInterfaceMethods<CastFpOpInterface>]> {
  let summary = "Upcast fp4 and then multiply scale";

  let description = [{
    Upcast fp4 (e2m1) values packed as i8 values and multiply with the given
    E8M0 scale encoded as BF16. This maps to `v_cvt_scalef32_*` intrinsics
    on the AMD CDNA4 architecture.

    The lower 4 bits of the i8s represent the first fp4 element, and the upper
    4 bits the second fp4 element.

    The `axis` attribute specifies the axis along which the fp4 elements are
    packed.

    The result encoding is always a layout constraint: the conversion consumes
    register-consecutive groups along `axis`, so layout conversion will not
    rewrite this op.
  }];

  let arguments = (ins RankedTensorOf<[I8, TT_FP4E2M1x2]>:$input,
      RankedTensorOf<[BF16, I8, F8E8M0FNU]>:$scale, I32Attr:$axis);
  let results = (outs RankedTensorOf<[AnyTypeOf<[F16, BF16]>]>:$output);

  let builders = [OpBuilder<(ins "Value":$input, "Value":$scale,
                                "Type":$elemType, "int32_t":$axis),
                            [{
        auto inputTy = cast<RankedTensorType>(input.getType());
        auto resultTy = mlir::triton::gpu::inferFp4ToFpResultType(
            inputTy, elemType, axis, $_state.location);
        assert(succeeded(resultTy));
        build($_builder, $_state, *resultTy, input, scale, axis);
      }]>];

  let assemblyFormat = [{
    $input `scale` $scale attr-dict
        `:` type($input) `,` type($scale) `->` type($output)
  }];

  let extraClassDeclaration = [{
    bool getEfficientLayout() { return true; }

    static std::optional<mlir::triton::LinearLayout>
    computeScaleLayout(const mlir::triton::LinearLayout &outputLayout,
                       int64_t axis, int64_t elementsPerScale);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScaledUpcastFp8Op
//===----------------------------------------------------------------------===//

def ScaledUpcastFp8Op
    : TT_AMDGPU_Op<"scaled_upcast_fp8",
                   [Pure, Elementwise, SameOperandsAndResultShape,
                    SameOperandsAndResultEncoding, EfficientLayoutOpInterface,
                    DeclareOpInterfaceMethods<CastFpOpInterface>]> {
  let summary = "Upcast Fp8 and then multiply scale";

  let description = [{
    Upcast fp8 (e4m3/e5m2) values and multiply with the given E8M0 scale
    encoded as BF16. This maps to `v_cvt_scalef32_*` intrinsics
    on the AMD CDNA4 architecture.

    The result encoding is always a layout constraint: the conversion consumes
    register-consecutive groups, so layout conversion will not rewrite this op.
  }];

  let arguments = (ins RankedTensorOf<[AnyTypeOf<[F8E4M3FN, F8E5M2]>]>:$input,
      RankedTensorOf<[AnyTypeOf<[BF16, I8, F8E8M0FNU]>]>:$scale);
  let results = (outs RankedTensorOf<[AnyTypeOf<[F16, BF16]>]>:$output);

  let extraClassDeclaration = [{
    bool getEfficientLayout() { return true; }
  }];

  let assemblyFormat = [{
    $input `scale` $scale attr-dict
        `:` type($input) `,` type($scale) `->` type($output)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScaledUpcastFp6Op
//===----------------------------------------------------------------------===//

def ScaledUpcastFp6Op : TT_AMDGPU_Op<"scaled_upcast_fp6",
                                     [Pure, MixedRadixLayoutTrait]> {
  let summary = "Upcast dense-packed fp6 and then multiply scale";

  let description = [{
    Upcast fp6 (e2m3/e3m2) values densely packed as i8 (16 values per
    12 bytes along `axis`) and multiply with the given compact E8M0 scale
    (one scale per 32 output values along `axis`). The output extent
    along `axis` is 4/3 of the input extent. This maps to
    `v_cvt_scale_pk16_*_fp6` intrinsics on gfx1250 and to a register-local
    software decode on gfx950. The `ebits` attribute selects the format:
    2 for e2m3 (bias 1) and 3 for e3m2 (bias 3).
  }];

  let arguments = (ins RankedTensorOf<[I8]>:$input,
      RankedTensorOf<[I8]>:$scale, I32Attr:$axis, I32Attr:$ebits);
  let results = (outs RankedTensorOf<[AnyTypeOf<[F16, BF16]>]>:$output);

  let builders = [OpBuilder<(ins "Value":$input, "Value":$scale,
                                "Type":$elemType, "int32_t":$axis,
                                "int32_t":$ebits),
                            [{
        auto inputTy = cast<RankedTensorType>(input.getType());
        auto shape = to_vector(inputTy.getShape());
        shape[axis] = shape[axis] * 4 / 3;
        auto resultTy = RankedTensorType::get(shape, elemType,
                                              inputTy.getEncoding());
        build($_builder, $_state, resultTy, input, scale, axis, ebits);
      }]>];

  let assemblyFormat = [{
    $input `scale` $scale attr-dict
        `:` type($input) `,` type($scale) `->` type($output)
  }];

  let extraClassDeclaration = [{
    static std::optional<mlir::triton::LinearLayout>
    computeScaleLayout(const mlir::triton::LinearLayout &outputLayout,
                       int64_t axis, int64_t elementsPerScale);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScaledDowncastFp4Op
//===----------------------------------------------------------------------===//

def ScaledDowncastFp4Op : TT_AMDGPU_Op<"scaled_downcast_fp4", [
    Pure,
    DeclareOpInterfaceMethods<CastFpOpInterface>]> {
  let summary = "Scale and downcast floating-point values to packed FP4";

  let description = [{
    Divide FP16, BF16, or FP32 values by an E8M0 scale and convert them to
    packed e2m1 values. The result packs two consecutive fp4 values per i8
    along `axis`: the element at even position provides the low nibble and the
    following element the high nibble, so the result extent along `axis` is
    half the input extent (the inverse of `scaled_upcast_fp4`).

    The `axis` attribute identifies the dimension along which the fp4 elements
    are packed and along which scales are shared. The scale must be compact
    along `axis`: one raw E8M0 i8 payload covers multiple consecutive packed
    bytes along that axis (unlike :func:`scaled_upcast_fp4`, expanded scales
    with one scale per output element are not supported). Each scale block along
    `axis` must cover a multiple of 8 fp4 values.

    This will be hardware accelerated on architectures supporting
    `v_cvt_scalef32_pk_*` instructions (e.g. CDNA4 and CDNA5).
  }];

  let arguments = (ins
    RankedTensorOf<[F16, BF16, F32]>:$input,
    RankedTensorOf<[I8, F8E8M0FNU]>:$scale,
    I32Attr:$axis);
  let results = (outs RankedTensorOf<[I8, TT_FP4E2M1x2]>:$output);

  let builders = [
      OpBuilder<(ins "Value":$input, "Value":$scale, "int32_t":$axis), [{
        auto inputTy = cast<RankedTensorType>(input.getType());
        auto resultTy = mlir::triton::gpu::inferFpToFp4ResultType(
            inputTy, axis, $_state.location);
        assert(succeeded(resultTy));
        build($_builder, $_state, *resultTy, input, scale, axis);
      }]>
  ];

  let assemblyFormat = [{
    $input `scale` $scale attr-dict
        `:` type($input) `,` type($scale) `->` type($output)
  }];

  let extraClassDeclaration = [{
    static std::optional<mlir::triton::LinearLayout>
    computeScaleLayout(const mlir::triton::LinearLayout &outputLayout,
                       int64_t axis, int64_t pairsPerScale);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScaledDowncastFp8Op
//===----------------------------------------------------------------------===//

def ScaledDowncastFp8Op : TT_AMDGPU_Op<"scaled_downcast_fp8", [
    Pure,
    DeclareOpInterfaceMethods<CastFpOpInterface>]> {
  let summary = "Scale and downcast floating-point values to fp8";

  let description = [{
    Divide FP16, BF16, or FP32 values by an E8M0 scale and convert them to
    fp8 (e4m3) or bf8 (e5m2) values. This is the elementwise inverse of
    `scaled_upcast_fp8`: input and result share the same shape and encoding,
    and each fp8 result occupies its own byte (no packing).

    The `axis` attribute identifies the dimension along which scales are
    shared. The scale must be compact along `axis`: one raw E8M0 i8 payload
    covers multiple consecutive output elements along that axis (unlike
    :func:`scaled_upcast_fp8`, expanded scales with one scale per output element
    are not supported). Each scale block along `axis` must cover a multiple of 8
    output elements.

    This will be hardware accelerated on architectures supporting
    `v_cvt_scalef32_pk_{fp8,bf8}_*` instructions (e.g. CDNA4 and CDNA5).

    Instead of a scale tensor, `scale_const` can give one raw E8M0 byte shared
    by every element. The conversion then takes the constant directly, so the
    scale imposes no layout constraint and `axis` is not used.
  }];

  let arguments = (ins
    RankedTensorOf<[F16, BF16, F32]>:$input,
    Optional<RankedTensorOf<[I8, F8E8M0FNU]>>:$scale,
    I32Attr:$axis,
    OptionalAttr<I8Attr>:$scale_const);
  let results = (outs RankedTensorOf<[AnyTypeOf<[F8E4M3FN, F8E5M2]>]>:$output);

  let builders = [
      OpBuilder<(ins "Value":$input, "Value":$scale, "Type":$elemType,
                     "int32_t":$axis), [{
        auto inputTy = cast<RankedTensorType>(input.getType());
        auto resultTy = inputTy.clone(elemType);
        build($_builder, $_state, resultTy, input, scale, axis,
              /*scale_const=*/IntegerAttr());
      }]>,
      OpBuilder<(ins "Value":$input, "Type":$elemType,
                     "uint8_t":$scaleConst), [{
        auto inputTy = cast<RankedTensorType>(input.getType());
        auto resultTy = inputTy.clone(elemType);
        build($_builder, $_state, resultTy, input, /*scale=*/Value(),
              /*axis=*/inputTy.getRank() - 1,
              $_builder.getIntegerAttr($_builder.getIntegerType(8),
                                       scaleConst));
      }]>
  ];

  let assemblyFormat = [{
    $input (`scale` $scale^)? attr-dict
        `:` type($input) (`,` type($scale)^)? `->` type($output)
  }];

  let extraClassDeclaration = [{
    static std::optional<mlir::triton::LinearLayout>
    computeScaleLayout(const mlir::triton::LinearLayout &outputLayout,
                       int64_t axis, int64_t elementsPerScale);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// InThreadTransposeOp
//===----------------------------------------------------------------------===//

def InThreadTransposeOp : TT_AMDGPU_Op<"in_thread_transpose", [Pure]> {
  let summary =
      "Perform transpose of register values belonging to each threads";

  let hasVerifier = 1;

  let description = [{
    This operation performs a layout transpose over values in registers per thread.
    Specifically, given the input layout's blocked layout, it transposes the two last dimensions(rank-1 and rank-2)
    along the register dimension of the underlying linear layout.

    Conversion example:
    * input layout: blocked layout with sizePerThread=[2, 2], order=[0, 1]. It's linear layout register bases = [[1, 0], [2, 0], [0, 1], [0, 2]]
    * output layout: same thread and warp bases as in input, register bases = [[0, 1], [0, 2], [1, 0], [2, 0]]

    This operation enables efficient coalesced loading from HBM with following vectorized writing to shared memory
    in cases when HBM and shared memory order differ and target AMD hardware does not natively support this transposition.
    This is a specific variant of ttg.convert_layout and will be converted to ttg.convert_layout when lowering to llvm.
    We do not want this conversion to be optimized out, because we need to explicitly materialize instructions
    to transpose within each thread after loading from HBM and before writing to shared memory.
  }];

  let arguments = (ins TT_Tensor:$src);

  let results = (outs TT_Tensor:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";

  let extraClassDeclaration = [{
    static mlir::triton::LinearLayout deduceOutputLayout(mlir::ArrayRef<int64_t> shape,
                                 mlir::triton::gpu::BlockedEncodingAttr srcEncoding);
  }];
}

//===----------------------------------------------------------------------===//
// LocalLoadPackedTransposedOp
//===----------------------------------------------------------------------===//

def LocalLoadPackedTransposedOp
    : TT_AMDGPU_Op<"local_load_packed_transposed", [LocalLoadTrait]> {
  let summary = "Load a transposed packed tensor from shared memory into a "
                "distributed tensor";
  let description = [{
      Requires a M/N packed and M/N contiguous tensor in shared memory and will yield a K packed K contiguous tensor in registers.
      The packing change will change the shape of the tensor by doubling the M/N dimension and halving the K dimension.
      For example if A is 16x64 in shared memory, the result of this operation will be 32x32.
    }];
  let arguments = (ins Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
      Optional<TTG_AsyncToken>:$token);
  let results = (outs TT_Tensor:$result);

  let builders = [OpBuilder<(ins "Type":$retType, "Value":$src), [{
      build($_builder, $_state, retType, src, /*token=*/static_cast<mlir::Value>(nullptr));
      }]>];

  // Use qualified() otherwise "!ttg.memdesc<X>" is printed as "<X>".
  let assemblyFormat =
      [{$src (`token` $token^)? attr-dict `:` qualified(type($src)) `->` type($result)}];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// RematerializedRangeOp
//===----------------------------------------------------------------------===//

def RematerializedRangeOp : TT_AMDGPU_Op<"rematerialized_range", [
    SameOperandsAndResultEncoding, Pure]> {
  let summary = "Prefer rematerializing a distributed range at this point";
  let description = [{
    Produces the same logical values as a rank-one `tt.make_range`, but records
    that recomputing the lane/warp coordinates at this source point is
    preferable to carrying them through a long software pipeline.

    Each source instance has an explicit identity attribute. This keeps
    intentionally separate source instances distinct under CSE while `Pure`
    allows layout propagation's unused clones to be deleted. The scalar
    `placement` operand is a non-numerical scheduling dependency: tying it to
    a loop induction value keeps the range at that loop-local source point.
    Target lowering then starts fresh coordinate live ranges at the surviving
    source location. The operation neither names physical registers nor changes
    numerical results.
  }];

  let arguments = (ins I32:$placement, I32Attr:$start, I32Attr:$end,
      I32Attr:$identity);
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $start `to` $end `identity` $identity `at` $placement
    attr-dict `:` type($result)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// RegisterResidentOp
//===----------------------------------------------------------------------===//

def RegisterResidentOp : TT_AMDGPU_Op<"register_resident", [
    Pure, SameOperandsAndResultType]> {
  let summary = "Constrain native AMD register tuples at one allocation point";
  let description = [{
    Returns `input` unchanged while exposing all packed per-thread groups to
    the allocator at one common point in the requested AMD vector register
    class. `registers_per_group` is the number of consecutive 32-bit registers
    in each tuple; separate tuples need not be adjacent. The distributed tensor
    encoding is preserved exactly, so this identity does not introduce a
    layout conversion or an LDS round trip.

    This does not prescribe physical register numbers, reserve the registers
    for the value's entire lifetime, prevent copies or spills, or guarantee an
    occupancy level. The empty target-assembly boundary itself emits no ISA
    instruction, although satisfying its constraints can affect allocation.
  }];

  let arguments = (ins TT_Tensor:$input, StrAttr:$register_class,
      I32Attr:$registers_per_group);
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $input `class` $register_class `groups` $registers_per_group
    attr-dict `:` type($input)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// RegisterClassAnchorOp
//===----------------------------------------------------------------------===//

def RegisterClassAnchorOp : TT_AMDGPU_Op<"register_class_anchor", [
    SameOperandsAndResultType]> {
  let summary = "Apply independent native AMD register-class anchors";
  let description = [{
    Returns `input` unchanged while passing each per-thread 32-bit native
    register value through an independent tied register constraint. This
    creates a source-local allocation and scheduling anchor without requiring
    the complete tensor to be resident at one point. A tied input and output
    may be coalesced, so the operation does not guarantee a distinct physical
    live interval, a copy, a shorter live range, spill avoidance, or an
    occupancy level.

    Use `register_resident` when simultaneous whole-tensor residency is the
    software-pipeline contract. Neither operation changes numerical results.
    The operation is intentionally side-effecting: distinct source occurrences
    are distinct anchors and must not be merged by CSE or moved out of their
    surrounding software-pipeline stage.
  }];

  let arguments = (ins TT_Tensor:$input, StrAttr:$register_class);
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $input `class` $register_class attr-dict `:` type($input)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// MfmaCommitOp
//===----------------------------------------------------------------------===//

def MfmaCommitOp : TT_AMDGPU_Op<"mfma_commit", [
    DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Commit native vector MFMA fragments with live dependencies";
  let description = [{
    Returns every input unchanged after applying the architecture-defined MFMA
    result hazard. Inputs may be direct transient `scheduled_mfma` or
    `scheduled_mfma_scaled` results followed by dot-operand live dependencies
    (BF16/F16 for unscaled layouts, i8 for scaled layouts), or a set of
    direct persistent results at an epilogue boundary. Multiple independent
    native results can therefore share one completion boundary without first
    assembling a logical tensor. CDNA4 scaled accumulator layouts
    (16x16x128 and 32x32x64) are supported alongside the unscaled shapes.

    Distributed MFMA and dot layouts determine storage roles and native
    fragment widths for rank-two or rank-three tensors. Source code does not
    provide physical register classes, tuple sizes, or wait-state counts.

    A boundary that carries a live dot operand hands its F32 results out in
    VGPRs, so its accumulators must already be VGPR-resident. Committing an
    AGPR-resident accumulator alongside a live operand places the resulting
    `v_accvgpr_read_b32` ahead of the hazard padding and is rejected during
    lowering.

    The operation is intentionally side-effecting so the completion and
    liveness boundary cannot be deleted or moved across memory operations.
    It is a wave-local MFMA boundary, not a waitcnt, hardware memory fence,
    workgroup barrier, or cross-wave synchronization operation.
  }];

  let arguments = (ins Variadic<TT_Tensor>:$inputs);
  let results = (outs Variadic<TT_Tensor>:$outputs);

  let assemblyFormat = "$inputs attr-dict `:` type($inputs)";

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScheduledMfmaOp
//===----------------------------------------------------------------------===//

def ScheduledMfmaOp : TT_AMDGPU_Op<"scheduled_mfma"> {
  let summary = "Execute native MFMA fragments with explicit lifetime contracts";
  let description = [{
    Computes the full per-wave Cartesian product of the native fragments in
    `a` and `b`, replacing every corresponding fragment in `acc`. Native
    MFMA intrinsics are created in K-major, N-major, M-minor order. This
    round-robins each K slice over the independent output fragments before
    returning to an accumulator dependency chain, while preserving one SSA
    chain per output fragment. LLVM determines the final instruction schedule.

    `accumulator_role` is `transient` for a phase-local result or `persistent`
    for an accumulator carried across phases. A persistent chain has two
    guarantees that a transient chain does not: its accumulator keeps one
    register class across phases, anchored by side-effecting accumulator pins,
    and its result pins carry the MFMA completion wait when a result reaches
    an unmodeled consumer (both described below). A transient result relies
    on LLVM's hazard recognizer for native consumers and on `mfma_commit`
    otherwise.

    `resident_operand` is a separate operand-placement control, which only
    the persistent path applies. It does not change either guarantee. `lhs` or
    `rhs` constrains that input to AGPRs and the other input to VGPRs; `none`
    constrains both inputs to VGPRs. `unconstrained` adds no input
    register-class constraints and leaves input placement to LLVM. The
    transient intrinsic path does not add those source-class constraints, so a
    carried source needs a separate `register_resident` boundary when hard
    residency is required.

    `accumulator_register_class` is `auto`, `agpr`, or `vgpr`. Persistent
    lowering honors this field: `auto` selects AGPRs, while an explicit class
    supports kernels whose persistent accumulator sets intentionally occupy
    complementary register classes. The
    transient intrinsic path leaves physical accumulator placement to LLVM.
    CDNA3 retains its VGPR-only accumulator contract and rejects any AGPR
    accumulator request, including persistent `auto`: a persistent accumulator
    must request `vgpr`.
    `initialize` starts the native accumulators from zero. To interleave work
    between output subtiles, use separate operations with explicit input panels
    and independent accumulator tensors. Commit those chains before joining
    their results into a larger output tile. Completion of transient result
    fragments is represented separately by `mfma_commit`.

    An AGPR-resident accumulator must not reach an `mfma_commit` that also
    carries a live dot operand: that boundary constrains its F32 results to
    VGPRs, so the AGPR read is materialized as operand setup and precedes the
    boundary's hazard padding. Lowering reports this whenever the producing
    `scheduled_mfma` is visible from the commit.

    Both accumulator roles lower arithmetic to native ROCDL MFMA intrinsics.
    Persistent operand register classes, when requested, are constrained with
    inline assembly. Persistent accumulator tuples are pinned after all K updates;
    nonconstant input accumulators are also pinned before the updates when
    `initialize` is false. These side-effecting accumulator pins constrain
    compiler-side ordering. Kernel chains with only native consumers and no
    calls retain empty pins that provide no hardware wait. If a persistent
    result reaches opaque inline assembly or an unmodeled escape, including
    through potentially aliasing memory reloads, without a sufficient explicit
    `mfma_commit`, affected result pins include a target-specific completion
    wait. Non-kernel helpers and functions with remaining calls conservatively
    complete every persistent result at its pin, including unused fragments.

    Functions containing persistent MFMAs also prefix nonempty opaque inline
    assembly with the largest required completion delay in that function. This
    includes pure assembly and writers unrelated to the result: register reuse
    can otherwise overlap an MFMA's in-flight accesses after a result becomes
    dead or partially unused. Keeping the delay inside the assembly preserves
    it through LLVM scheduling. Empty register pins and compiler-owned commits
    retain their separate handling. These conservative rules may add redundant
    waits around opaque code; MFMA arithmetic remains native, and the waits are
    not memory fences.

    All active lanes of a wave must execute this operation uniformly. This
    source contract covers the native arithmetic and register-pinning boundaries.

    The contract supports BF16 or F16 inputs and F32 accumulators on CDNA3 and
    CDNA4. Operands and accumulator must have matching rank two or three.
    Rank-three tensors have matching leading batch dimensions distributed
    over waves, with exactly one batch repetition per wave. The fragment grid
    remains local to each wave's batch.
    It accepts one or more K fragments per wave and the target's native
    instruction shapes: 32x32x8 or 16x16x16 on CDNA3, and 32x32x16 or
    16x16x32 on CDNA4. The logical K dimension must be a positive multiple
    of both the native instruction K and the dot-operand layout's K tile.
    On CDNA3, kWidth=8 makes the operand tile span two native K fragments.
  }];

  let arguments = (ins TT_Tensor:$a, TT_Tensor:$b, TT_Tensor:$acc,
      StrAttr:$resident_operand, StrAttr:$accumulator_role,
      StrAttr:$accumulator_register_class, BoolAttr:$initialize);
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $a `,` $b `,` $acc `resident` $resident_operand
    `accumulator` $accumulator_role
    `register_class` $accumulator_register_class `initialize` $initialize
    attr-dict `:` type($a) `,` type($b) `,` type($acc) `->` type($result)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScheduledMfmaScaledOp
//===----------------------------------------------------------------------===//

def ScheduledMfmaScaledOp : TT_AMDGPU_Op<"scheduled_mfma_scaled"> {
  let summary = "Execute native scaled MFMA fragments for microscaling operands";
  let description = [{
    Scaled twin of `scheduled_mfma`: computes the per-wave Cartesian product
    of native `v_mfma_scale_f32_*_f8f6f4` fragments in `a` and `b`, replacing
    every corresponding fragment in `acc`. LLVM determines the final
    instruction schedule, as in `scheduled_mfma`.

    `a` and `b` hold microscaling codes (formats named by
    `a_format`/`b_format`: `e4m3`/`e5m2`, `e2m3`/`e3m2`, or `e2m1`) in
    8-bit storage with logical-value shapes: each lane holds 32 values
    per native step in K order, the first 32/24/16 bytes packed for
    FP8/FP6/FP4 (16 FP6 values per 12 bytes; two FP4 codes per byte) and
    the remaining bytes zero padding (code 0 decodes to 0.0). A dense
    packed K layout needs a radix-3 repeat for FP6 that landed
    LinearLayout cannot express yet, so v1 uses this padded form; each
    lane feeds the packed bytes (8/6/4 x i32) per step through kWidth=8
    dot-operand windows. `a_scale` and `b_scale` normally hold one E8M0 byte
    per 32 logical values: shapes are [M, logicalK/32] and [N, logicalK/32]
    in i8 storage. A single native FP8 step may instead consume one packed
    i32 scale word per lane. In that form, `a_scale_selector` and
    `b_scale_selector` select the first E8M0 byte passed to the instruction
    without extracting it first. A two-step K128 chain reuses the word and
    adds two to each selector for its second K64 instruction.

    Packed-storage I8 operands use the transient contract. Typed FP8 dot
    operands also support persistent accumulator chains and explicit AGPR or
    VGPR placement, matching `scheduled_mfma`. Completion is represented
    separately by `mfma_commit`:
    `mfma_commit` accepts the scaled 16x16x128 and 32x32x64 accumulator
    layouts (and live scaled i8 dot operands) and applies the modeled
    scaled drain wait at the boundary.
    CDNA4 (gfx950) only. All active lanes of a wave must execute this
    operation uniformly.
  }];

  let arguments = (ins TT_Tensor:$a, TT_Tensor:$b, TT_Tensor:$acc,
      TT_Tensor:$a_scale, TT_Tensor:$b_scale, StrAttr:$a_format,
      StrAttr:$b_format, StrAttr:$resident_operand,
      StrAttr:$accumulator_role, StrAttr:$accumulator_register_class,
      BoolAttr:$initialize, OptionalAttr<I32Attr>:$a_scale_selector,
      OptionalAttr<I32Attr>:$b_scale_selector);
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $a `,` $b `,` $acc `scales` $a_scale `,` $b_scale
    `formats` $a_format `,` $b_format `resident` $resident_operand
    `accumulator` $accumulator_role
    `register_class` $accumulator_register_class `initialize` $initialize
    attr-dict `:` type($a) `,` type($b) `,` type($acc) `,` type($a_scale)
    `,` type($b_scale) `->` type($result)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncCopyLocalToGlobalOp
//===----------------------------------------------------------------------===//

def AsyncCopyLocalToGlobalOp
    : TT_AMDGPU_Op<
          "async_copy_local_to_global",
          [FoldTruePredicate, DeclareOpInterfaceMethods<PredicatedOpInterface>,
           OptionalTypesMatchWith<"infer mask type from dst type", "dst",
                                  "mask", "getI1SameShape($_self)">,
]> {
  let summary = "copy data from local memory to global memory asynchronously";

  let hasVerifier = 1;
  let description = [{
    This operation copies data from local memory to global memory asynchronously.
    This is analogue to tt.store except the data are copied from local memory pointed
    to by the memory descriptor instead of a distributed tensor.
    Contiguity is the maximum number of elements that can be stored in a single vector with
    the given layout and mask.
    This allows op to use async_copy_local_to_global even if the alignment cannot be proven based on IR.
    `scope` makes the stored data available at that scope (it is not atomic and
    orders nothing).
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
    Arg<TT_PtrTensor, "", [MemWrite<GlobalMemory>]>:$dst,
    Optional<I1Tensor>:$mask,
    OptionalAttr<AnyAttr>:$cachePolicy,
    DefaultValuedAttr<I32Attr, "1">:$contiguity,
    OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );

  let results = (outs TTG_AsyncToken:$token);

  let assemblyFormat = [{
    $src `,` $dst (`mask` $mask^)?
    oilist(`cachePolicy` `=` $cachePolicy)
    attr-dict `:` qualified(type($src)) `->` type($dst)
  }];
}

//===----------------------------------------------------------------------===//
// InitBarrierOp
//===----------------------------------------------------------------------===//
def InitBarrierOp
    : TT_AMDGPU_Op<"init_barrier", [DeclareOpInterfaceMethods<
                                        MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Initialize a barrier in the given shared memory allocation.";
  let description = [{
      Initializes a shared memory allocation with mbarrier information.
      `alloc` is a descriptor to the shared memory allocation. `count` is the
      number of arrives expected by the barrier.

  }];

  let arguments =
      (ins Arg<TTG_MemDescType, "", GenericSharedWrite>:$alloc,
          I32Attr:$count);
  let assemblyFormat =
      "$alloc `,` $count attr-dict `:` qualified(type($alloc))";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ReadBarrierPhaseOp
//===----------------------------------------------------------------------===//
def ReadBarrierPhaseOp
    : TT_AMDGPU_Op<
          "read_barrier_phase", [MemoryEffects<[MemRead<SharedMemory>]>]> {
  let summary = "Read phase";

  let description = [{ Read barrier phase}];

  let arguments =
      (ins Arg<TTG_MemDescType, "", [MemRead<SharedMemory>]>:$alloc);
  let results = (outs I32:$result);
  // let assemblyFormat = "operands attr-dict `:` type($result)";
}

//===----------------------------------------------------------------------===//
// AsyncTDMCopyGlobalToLocalOp
//===----------------------------------------------------------------------===//

def AsyncTDMCopyGlobalToLocalOp
    : TT_AMDGPU_Op<"async_tdm_copy_global_to_local",
                   [GlobalToLocalCopyTrait,
                    DeclareOpInterfaceMethods<MBarrierOpInterface>,
                    DeclareOpInterfaceMethods<TDMOpInterface>]> {
  let summary = "Copy data based on descriptor from global memory to local "
                "memory asynchronously";

  let description = [{
    This operation copies data from global memory to local memory
    asynchronously. This is analogue to tt.load except the data are copied to
    local memory pointed by `result` instead of a distributed tensor. The data
    copied depends on the global memory pointed to by `desc`. This operation
    does not support shared memory swizzling.

    The descriptor must be positioned beforehand by amdg.update_tensor_descriptor
    (global offset, bounds, pred); this op applies only the per-warp distribution
    and inherits `pred` from the descriptor.
    The operation can also take an optional 64bit LDS barrier address, in which case
    it sends an "LDS atomic arrive" to signal its completion.

    `warp_used_hint` is an optional i32 bitmask performance hint for
    partial TDM copy: bit `n` (LSB = warp 0) means warp `n` carries a
    real descriptor; bits above `num_warps - 1` must be zero. Same data
    lands in shared memory either way: `K = popcount(hint)` active warps
    cover the block, while inactive warps still issue the TDM instruction.
    Without a barrier, inactive warps use a null descriptor (`pred = 0`).
    With a barrier, they retain the descriptor's predicate and use a NOP
    descriptor (`tile_dim0 = 0`, workgroup mask cleared), so they copy no
    data but still arrive at the barrier when the predicate is enabled.

    For "all warps participate", omit the attribute (preferred) or pass
    a full bitmask `K = num_warps`; an explicit `warp_used_hint = 0` is
    rejected by the verifier.

    Restriction: the hint must be *axis-aligned*.  Pin some warpId bit
    positions to fixed values and leave the others free; the active
    warps are exactly those with the pinned bits set accordingly.
    K = `popcount(hint)` is therefore a power of two (= 2^(number of
    free bits)).  Legal: `0x0F` (warps 0..3), `0xF0` (warps 4..7),
    `0x55` / `0xAA` / `0xCC` (stride-by-`2^j`).  Rejected: non
    axis-aligned patterns like `0x69` or `0x1B`.

    Why this shape: power-of-two K keeps the per-warp tile recalc
    (`block / K`) integer-clean, and the bit-pinning shape lets the
    per-warp offset and active-mask predicate fall out of the same
    `getFreeVariableMasks` LL machinery the no-hint path uses.

    PartitionedSharedEncoding additionally requires `K = popcount(hint)`
    to be a multiple of `numLogicalPieces` (the hinted path doesn't
    support multi-instruction slicing).
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops; they can't be combined with a
    non-default `cache` modifier, which implies its own scope.
  }];

  let arguments =
      (ins Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
          Arg<TTG_MemDescType, "", GenericSharedWrite>:$result,
          Arg<Optional<TTG_MemDescType>, "", BarrierSharedWrite>:$barrier,
          DefaultValuedAttr<TT_CacheModifierAttr,
                            "triton::CacheModifier::NONE">:$cache,
          OptionalAttr<I32Attr>:$warp_used_hint,
          OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
          OptionalAttr<TT_MemSyncScopeAttr>:$scope);

  let results = (outs TTG_AsyncToken:$token);

  let builders =
      [OpBuilder<(ins "Value":$desc, "Value":$result), [{
      return build($_builder, $_state, desc, result,
                   /*barrier=*/static_cast<mlir::Value>(nullptr),
                   /*cache=*/triton::CacheModifier::NONE,
                   /*warp_used_hint=*/IntegerAttr(),
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>,
       OpBuilder<(ins "Value":$desc, "Value":$result, "Value":$barrier), [{
      return build($_builder, $_state, desc, result, barrier,
                   /*cache=*/triton::CacheModifier::NONE,
                   /*warp_used_hint=*/IntegerAttr(),
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>
  ];

  let assemblyFormat = [{
    $desc `into` $result (`,` `barrier` `=` $barrier^)?
    attr-dict `:` qualified(type($desc)) (`,` qualified(type($barrier))^)? `->` qualified(type($result))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMFusedCopyGlobalToLocalOp
//===----------------------------------------------------------------------===//

def AsyncTDMFusedCopyGlobalToLocalOp
    : TT_AMDGPU_Op<"async_tdm_fused_copy_global_to_local",
                   [GlobalToLocalCopyTrait, AttrSizedOperandSegments]> {
  let summary = "Fuse multiple TDM global-to-local copies into one async "
                "operation";

  let description = [{
    This operation represents an explicit 2-4 member fused TDM load. Each
    member provides a positioned tensor descriptor, destination shared-memory
    descriptor, and `warp_used_hint`. Member hints must be legal and pairwise
    disjoint. All members share one cache modifier.

    Optional `multicast_masks` specify one scalar i32 recipient bitmask per
    member, overriding layout-derived multicast. Bit n names CTA n in the
    physical cluster; zero disables multicast for that member.
    Each mask may select at most five recipients on gfx1250. Dynamic masks
    must satisfy the same range and recipient-count restrictions as constants.
    The caller must ensure every recipient issues the same source request to
    the same LDS offset and synchronize accesses to destination shared memory
    across recipient CTAs.
    When omitted, multicast is inferred from the descriptor's CGA layout.
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops; they can't be combined with a
    non-default `cache` modifier, which implies its own scope.
  }];

  let arguments = (ins
    Arg<Variadic<TT_TensorDescType>, "", [MemRead<GlobalMemory>]>:$descs,
    Arg<Variadic<TTG_MemDescType>, "", GenericSharedWrite>:$dests,
    Variadic<I32>:$multicast_masks,
    DenseI32ArrayAttr:$warp_used_hints,
    DefaultValuedAttr<TT_CacheModifierAttr,
                      "triton::CacheModifier::NONE">:$cache,
    OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
    OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );

  let results = (outs TTG_AsyncToken:$token);

  let assemblyFormat = [{
    $descs `into` $dests (`multicast` $multicast_masks^)? attr-dict `:` qualified(type($descs)) `->` qualified(type($dests))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMCopyLocalToGlobalOp
//===----------------------------------------------------------------------===//

def AsyncTDMCopyLocalToGlobalOp
    : TT_AMDGPU_Op<"async_tdm_copy_local_to_global",
                   [DeclareOpInterfaceMethods<MBarrierOpInterface>,
                    DeclareOpInterfaceMethods<TDMOpInterface>]> {
  let summary = "Copy data based on descriptor from local memory to global "
                "memory asynchronously";

  let description = [{
    This operation copies data from local memory to global memory
    asynchronously. This is analogue to tt.store except the data are copied from
    local memory pointed by `src` instead of a distributed tensor. The copy
    destination depends on the global memory pointed to by `desc`. This
    operation does not support shared memory padding or swizzling.

    The descriptor must be positioned beforehand by
    amdg.update_tensor_descriptor; this op applies only the per-warp distribution.
    The operation can also take an optional 64bit LDS barrier address, in which case
    it sends an "LDS atomic arrive" to signal its completion.
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops; they can't be combined with a
    non-default `cache` modifier, which implies its own scope.
  }];

  let arguments =
      (ins Arg<TT_TensorDescType, "", [MemWrite<GlobalMemory>]>:$desc,
          Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
          Arg<Optional<TTG_MemDescType>, "", BarrierSharedWrite>:$barrier,
          DefaultValuedAttr<TT_CacheModifierAttr,
                            "triton::CacheModifier::NONE">:$cache,
          OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
          OptionalAttr<TT_MemSyncScopeAttr>:$scope
      );

  let results = (outs TTG_AsyncToken:$token);

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$src, "Value":$barrier), [{
      return build($_builder, $_state, desc, src, barrier,
                   /*cache=*/triton::CacheModifier::NONE,
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>
  ];

  let assemblyFormat = [{
    $desc `from` $src (`,` `barrier` `=` $barrier^)?
    attr-dict `:` qualified(type($src)) (`,` qualified(type($barrier))^)? `->` qualified(type($desc))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMScatterOp
//===----------------------------------------------------------------------===//

def AsyncTDMScatterOp
    : TT_AMDGPU_Op<"async_tdm_scatter",
                   [DeclareOpInterfaceMethods<TDMOpInterface>,
                    DeclareOpInterfaceMethods<MBarrierOpInterface>]> {
  let summary = "Scatter data from local memory to non-contiguous global "
                "memory rows asynchronously";

  let description = [{
    This operation scatters data from local memory to non-contiguous rows in global
    memory using TDM scatter mode.
    Unlike the regular async_tdm_copy_local_to_global which copies to contiguous memory,
    this operation uses dst_row_indices to specify which rows in global memory to write to.

    The descriptor must be 2D. The dst_row_indices specify which rows in global memory
    to write to. The element type of dst_row_indices determines the index size:
    - I16: 16-bit indices, up to 16 rows per instruction
    - I32: 32-bit indices, up to 8 rows per instruction
    If more rows are needed, multiple TDM instructions will be issued.

    The descriptor must be positioned beforehand by amdg.update_tensor_descriptor
    (global offset / column via add_offsets, bounds); this op only supplies the
    per-instruction row slices (dst_row_indices) and the LDS source.

    The dst_row_indices must be broadcast across the lanes of a warp (every lane holds
    all indices of the warp), since the TDM instruction reads them from SGPRs. Different
    warps may handle different rows. Each CTA only writes the part of the source held in
    its own LDS, so the dst_row_indices must be distributed across CTAs the same way as
    the source rows (the block bases of both layouts must have the same dim0 components).
    If the source is split across CTAs along columns, those CTAs write to the same rows
    and must hold the same indices.
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops.
  }];

  let arguments = (ins Arg<TT_TensorDescType,
                           "", [MemWrite<GlobalMemory>]>:$desc,
      TensorOf<[I16, I32]>:$dst_row_indices,
      Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
      Arg<Optional<TTG_MemDescType>, "", BarrierSharedWrite>:$barrier,
      OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
      OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );
  let results = (outs TTG_AsyncToken:$retToken);

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$dst_row_indices, "Value":$src,
                   "Value":$barrier), [{
      return build($_builder, $_state, desc, dst_row_indices, src, barrier,
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $dst_row_indices `]` `from` $src (`,` `barrier` `=` $barrier^)?
    attr-dict `:` qualified(type($dst_row_indices)) `,` qualified(type($src)) (`,` qualified(type($barrier))^)? `->` qualified(type($desc))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMGatherOp
//===----------------------------------------------------------------------===//

def AsyncTDMGatherOp
    : TT_AMDGPU_Op<
          "async_tdm_gather", [GlobalToLocalCopyTrait,
                               DeclareOpInterfaceMethods<MBarrierOpInterface>,
                               DeclareOpInterfaceMethods<TDMOpInterface>]> {
  let summary = "Gather data from non-contiguous global memory rows to local "
                "memory asynchronously";

  let description = [{
    This operation gathers data from non-contiguous rows in global memory to local
    memory using TDM gather mode.
    Unlike the regular async_tdm_copy_global_to_local which reads from contiguous memory,
    this operation uses src_row_indices to specify which rows in global memory to read from.

    The descriptor must be 2D. The src_row_indices specify which rows in global memory
    to read from. The element type of src_row_indices determines the index size:
    - I16: 16-bit indices, up to 16 rows per instruction
    - I32: 32-bit indices, up to 8 rows per instruction
    If more rows are needed, multiple TDM instructions will be issued.

    The descriptor must be positioned beforehand by amdg.update_tensor_descriptor
    (global offset / column via add_offsets, bounds, pred); this op only supplies the
    per-instruction row slices (src_row_indices) and the LDS destination, and inherits
    `pred` from the descriptor.
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops.
  }];

  let arguments = (ins Arg<TT_TensorDescType,
                           "", [MemRead<GlobalMemory>]>:$desc,
      TensorOf<[I16, I32]>:$src_row_indices,
      Arg<TTG_MemDescType, "", GenericSharedWrite>:$dst,
      Arg<Optional<TTG_MemDescType>, "", BarrierSharedWrite>:$barrier,
      OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
      OptionalAttr<TT_MemSyncScopeAttr>:$scope);
  let results = (outs TTG_AsyncToken:$token);

  let builders = [OpBuilder<
      (ins "Value":$desc, "Value":$src_row_indices, "Value":$dst), [{
      return build($_builder, $_state, desc, src_row_indices, dst,
                   /*barrier=*/static_cast<mlir::Value>(nullptr),
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>];

  let assemblyFormat = [{
    $desc `[` $src_row_indices `]` `to` $dst (`,` `barrier` `=` $barrier^)?
    attr-dict `:` qualified(type($src_row_indices)) `,` qualified(type($dst)) (`,` qualified(type($barrier))^)? `->` qualified(type($desc))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMWait
//===----------------------------------------------------------------------===//

def AsyncTDMWait : TT_AMDGPU_Op<"async_tdm_wait", [MemWaitOpTrait]> {
  let summary = "Wait until there are less than or equal to the given number of outstanding TDM operations";
  let arguments = (ins Variadic<TTG_AsyncToken>:$asyncToken, ConfinedAttr<I32Attr, [IntNonNegative]>:$num);
  let description = [{
    This operation waits until there are less than or equal to the given number
    of outstanding async TDM operations.
    This is necessary to ensure that data is available in the LDS (load, gather)
    or HBM (store, scatter) before it is used.

    This operation counts the number of TDM IR operations
    (AsyncTDMCopyGlobalToLocalOp, AsyncTDMFusedCopyGlobalToLocalOp,
    AsyncTDMCopyLocalToGlobalOp, AsyncTDMScatterOp, AsyncTDMGatherOp).
  }];
  let results = (outs TTG_AsyncToken:$retToken);
  let assemblyFormat = "$asyncToken attr-dict";
}

def AsyncTDMIntrinsicWait : TT_AMDGPU_Op<"async_tdm_intrinsic_wait", [MemWaitOpTrait]> {
  let summary = "Wait until there are less than or equal to the given number of outstanding TDM intrinsics";
  let arguments = (ins Variadic<TTG_AsyncToken>:$asyncToken, ConfinedAttr<I32Attr, [IntNonNegative]>:$count);
  let description = [{
    This operation waits until there are less than or equal to the given number
    of outstanding TDM intrinsics (assembly instructions). This is necessary to
    ensure that data is available in LDS (load, gather) or HBM (store, scatter)
    before it is used.

    Unlike AsyncTDMWait which counts IR operations, this operation counts the
    actual number of TDM assembly instructions (e.g., tensor_load_to_lds,
    tensor_store_from_lds) that are emitted. Which is required for the lowering
    to LLVM.
  }];
  let results = (outs TTG_AsyncToken:$retToken);
  let assemblyFormat = "($asyncToken^)? attr-dict";
}

//===----------------------------------------------------------------------===//
// TDMPrefetchOp
//===----------------------------------------------------------------------===//

def TDMPrefetchOp : TT_AMDGPU_Op<"tdm_prefetch", [
    MemoryEffects<[MemWrite<L2Cache>]>,
    DeclareOpInterfaceMethods<InferTypeOpInterface>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>
  ]> {
  let hasVerifier = 1;

  let summary = "Prefetch data based on a TDM descriptor from global memory to L2.";

  let description = [{
    This operation prefetches data from global memory to L2. It is analogous to the AsyncTDMCopyGlobalToLocalOp,
    but it does not copy the data to local memory and instead only prefetches the data into the L2 cache.
    Speculative prefetches can generate more efficient assembly because they do not require out of bounds checks.
    However, they are dropped by the hardware in case the virtual address translation is not already cached at CU level.
  }];

  let arguments =
      (ins Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
          Variadic<I32>:$indices, I1:$pred, BoolAttr:$speculative,
          // Optional attribute (intended for testing) that, when set, causes
          // the prefetch operation to return the computed offsets. This should
          // not be used in production code and is only for validation or
          // debugging purposes.
          OptionalAttr<UnitAttr>:$returnOffsets);

  // Optional result type in case returnOffsets is set, see inferReturnTypes for
  // more details (testing only).
  let results = (outs Optional<TT_Tensor>:$maybeOffsets);

  let assemblyFormat = [{
    $desc `[` $indices `]` `,` $pred `,` `speculative` `=` $speculative
    (`returnOffsets` $returnOffsets^)?
    attr-dict `:` qualified(type($desc))
    (`->` type($maybeOffsets)^)?
  }];
}

//===----------------------------------------------------------------------===//
// UpdateTensorDescriptorOp
//===----------------------------------------------------------------------===//

def ExtractTensorDescriptorFieldsOp : TT_AMDGPU_Op<"extract_tensor_descriptor_fields", [Pure]> {
  let summary = "Decode scalar fields of a TDM descriptor";
  let description = [{
    Returns the global base pointer, rank i32 bounds, rank i64 element strides,
    and an i32 predicate, in that order. Dimensions use Triton's
    outermost-to-innermost order.
  }];
  let arguments = (ins TT_TensorDescType:$desc);
  let results = (outs Variadic<AnyType>:$fields);
  let assemblyFormat = "$desc attr-dict `:` qualified(type($desc)) `->` `(` type($fields) `)`";
  let hasVerifier = 1;
}

def UpdateTensorDescriptorOp
    : TT_AMDGPU_Op<"update_tensor_descriptor",
                   [Pure, AttrSizedOperandSegments,
                    TypesMatchWith<"result type matches desc type", "desc",
                                   "result", "$_self">]> {
  let summary = "Update selected fields of a TDM descriptor; produce a new "
                "descriptor SSA value";

  let description = [{
    Returns a new TDM descriptor with selected fields rewritten.  Each
    parameter is independently optional; only the fields the caller names
    are written.  Everything else is inherited from the input descriptor.

    | parameter      | kind        | effect on descriptor                                            |
    |----------------|-------------|-----------------------------------------------------------------|
    | `add_offsets`  | incremental | `global_addr += sum(add_offsets[i] * stride[i] * elem_size)`    |
    | `set_bounds`   | rewrite     | `tensor_dim[i] = set_bounds[i]` (absolute)                      |
    | `pred`         | rewrite     | `pred = pred`                                                   |
    | `clamp_bounds` | derive      | `tensor_dim[i] = max(0, tensor_dim[i] - add_offsets[i])`        |

    The LDS destination and the TDM barrier (mbarrier) are op-level operands
    on the async_tdm_copy ops, not descriptor fields, so they are not settable
    here.

    `add_offsets` is incremental (deltas in element units) and does not
    touch `tensor_dim` — for OOB-correct loops, set `set_bounds` once
    outside the loop (interior tiles see a loop-invariant tensor_dim
    that hoists), or set `set_bounds` per iteration when OOB must fire.

    `clamp_bounds` is a unit attribute that, when present, additionally
    shrinks `tensor_dim` by `add_offsets` so the descriptor carries the
    OOB extent of the advanced tile. It requires `add_offsets` and is
    mutually exclusive with `set_bounds`. It lets a descriptor derive its
    OOB bounds from the advance without a separate `set_bounds`, and works
    for host-built descriptors whose shape is only known at runtime.

    Examples:
    ```
    // K-loop interior: bump tile position only
    %d1 = amdg.update_tensor_descriptor %d, add_offsets=[%c0, %BLOCK_K]
            : !tt.tensordesc<64x64xf16, #shared>

    // Prologue: position at first tile + set the predicate
    %d1 = amdg.update_tensor_descriptor %d,
            add_offsets=[%pid_m_off, %c0],
            pred=%p
            : !tt.tensordesc<64x64xf16, #shared>

    // Peel epilogue: install real OOB extent for the partial last tile
    %d1 = amdg.update_tensor_descriptor %d, set_bounds=[%m_remain, %k_remain]
            : !tt.tensordesc<64x64xf16, #shared>
    ```
  }];

  let arguments = (ins TT_TensorDescType:$desc, Variadic<I32>:$add_offsets,
      Variadic<I32>:$set_bounds, Optional<I32>:$pred, UnitAttr:$clamp_bounds);

  let results = (outs TT_TensorDescType:$result);

  let assemblyFormat = [{
    $desc
    oilist(
        `add_offsets` `=` `[` $add_offsets `]`
      | `set_bounds` `=` `[` $set_bounds `]`
      | `pred` `=` $pred
    )
    attr-dict `:` qualified(type($desc))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncWait
//===----------------------------------------------------------------------===//

def AsyncWaitOp : TT_AMDGPU_Op<"async_wait", [MemWaitOpTrait]> {
  let summary = "Wait until there are less than or equal to the given number "
                "of outstanding async intrinsics";
  let description = [{
    Similar to ttg.async_wait but instead of waiting on outstanding
    ttg.async_commit_groups this op waits on the number of outstanding async
    instructions/intrinsics as required for the lowering to LLVM on the AMD
    backend.
  }];

  let arguments = (ins Variadic<TTG_AsyncToken>:$asyncToken, I32Attr:$num_inst);
  let results = (outs TTG_AsyncToken:$retToken);
  let assemblyFormat = "($asyncToken^)? attr-dict";
}

//===----------------------------------------------------------------------===//
// MemoryCounterWait
//===----------------------------------------------------------------------===//

def MemoryCounterWaitOp : TT_AMDGPU_Op<"memory_counter_wait"> {
  let summary = "Wait for specified hardware counters";
  let description = [{
    Wait for the specified counters to be less-than or equal-to the provided
    values before continuing.

    Counters can lower to different instructions on different architectires,
    including clamping to the some HW supported max value or combining multiple
    counters into one.
  }];

  let arguments = (ins OptionalAttr<I32Attr>:$load,
      OptionalAttr<I32Attr>:$store, OptionalAttr<I32Attr>:$ds);

  let assemblyFormat = [{
    oilist( `load` `(` $load `)` | `store` `(` $store `)` | `ds` `(` $ds `)` ) attr-dict
  }];
}

//===----------------------------------------------------------------------===//

// WaitBarrierOp
//===----------------------------------------------------------------------===//

def WaitBarrierOp
    : TT_AMDGPU_Op<"wait_barrier", [DeclareOpInterfaceMethods<
                                       MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "wait until the mbarrier phase completes.";

  let description = [{
    Blocks the program progress until the mbarrier object in `alloc` completes
    its current phase.
  }];

  let arguments =
      (ins Arg<TTG_MemDescType,
               "", BarrierSharedReadWrite>:$alloc,
          I32:$phase);

  let assemblyFormat = [{
    $alloc `,` $phase attr-dict `:` qualified(type($alloc))
  }];
}

//===----------------------------------------------------------------------===//
// ArriveBarrierOp
//===----------------------------------------------------------------------===//
def ArriveBarrierOp
    : TT_AMDGPU_Op<
          "arrive_barrier", [DeclareOpInterfaceMethods<
                                MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "perform the arrive operation on an mbarrier";
  let description = [{
    Performs the "arrive" operation on an mbarrier object in shared memory. The operation requires a `count` attribute
    of at least 1, and decreases the pending arrival count of the mbarrier by the specific count. If the pending count reaches
    zero, the phase changes (is decremented in a wraparound manner) and the pending count is reloaded with the init count value. Returns the phase
    parity (0 for even, 1 for odd) of the mbarrier object prior to the "arrive" operation.

    Example:

    ```mlir
    ttag.arrive_barrier %barrier, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ```
  }];

  let arguments =
      (ins Arg<TTG_MemDescType,
               "", BarrierSharedReadWrite>:$alloc,
          I32Attr:$count);

  let results = (outs I32:$result);

  let assemblyFormat = [{
    $alloc `,` $count attr-dict `:` qualified(type($alloc)) `->` type($result)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncCopyMbarrierArriveOp
//===----------------------------------------------------------------------===//

def AsyncCopyMbarrierArriveOp
    : TT_AMDGPU_Op<"async_copy_mbarrier_arrive", [DeclareOpInterfaceMethods<
                                                     MBarrierOpInterface>]> {
  let summary =
      "arrive on mbarrier once all previously issued copies are completed";
  let description = [{
    Performs the "async arrive" operation by decrementing pending account by 1 when all previous async load to LDS (particularly, not TDM) have completed.
    The instruction itself is asynchronous; it returns immediately. Decrements the barrier pending count. The update value for decrementing is fixed at 1.
    If the pending count becomes zero, the phase changes (is decremented in a wraparound manner) and the pending count is reloaded with the init count value.
  }];
  let arguments =
      (ins Arg<TTG_MemDescType,
               "", BarrierSharedReadWrite>:$barrier);
  let assemblyFormat = "$barrier attr-dict `:` qualified(type($barrier))";
}

//===----------------------------------------------------------------------===//
// ClusterBarrierArriveOp
//===----------------------------------------------------------------------===//

def ClusterBarrierArriveOp : TT_AMDGPU_Op<"cluster_barrier_arrive"> {
  let summary = "Arrive at a cluster barrier";
  let description = [{
    Signals that the cluster has arrived at a barrier, used to synchronize
    CTAs within a cluster.

    See ClusterBarrierWaitOp for how to wait on the arrived cluster barrier.
  }];
  let assemblyFormat = "attr-dict";
}

//===----------------------------------------------------------------------===//
// ClusterBarrierWaitOp
//===----------------------------------------------------------------------===//

def ClusterBarrierWaitOp : TT_AMDGPU_Op<"cluster_barrier_wait"> {
  let summary = "Wait on a cluster barrier";
  let description = [{
    Waits for all CTAs of the same cluster to have arrived at a cluster barrier.
    Arrive and wait operations must come in pairs. Waiting before arriving or arriving
    more than once without a corresponding wait will result in undefined behavior.
    This operation is a no-op for a single-CTA cluster.
  }];
  let assemblyFormat = "attr-dict";
}

//===----------------------------------------------------------------------===//
// WorkgroupBarrierSignalOp / WorkgroupBarrierWaitOp
//===----------------------------------------------------------------------===//

def WorkgroupBarrierSignalOp : TT_AMDGPU_Op<"workgroup_barrier_signal"> {
  let summary = "Arrive at the workgroup barrier without waiting";
  let description = [{
    First half of a split workgroup barrier. Shared-memory operations issued
    before the signal are visible to every thread of the workgroup after its
    matching `amdg.workgroup_barrier_wait`. Work between the signal and the
    wait overlaps the rendezvous.

    By convention, each signal is followed in the same block by its wait,
    with no other signal, wait, or shared-memory access in between. Membar
    relies on this and treats the pair as one workgroup barrier.
  }];
  let assemblyFormat = "attr-dict";
}

def WorkgroupBarrierWaitOp : TT_AMDGPU_Op<"workgroup_barrier_wait"> {
  let summary = "Wait for the workgroup barrier signalled earlier";
  let description = [{
    Second half of a split workgroup barrier: waits until every thread of
    the workgroup has executed its `amdg.workgroup_barrier_signal`. See
    `amdg.workgroup_barrier_signal` for the pairing convention.
  }];
  let assemblyFormat = "attr-dict";
}

//===----------------------------------------------------------------------===//
// FenceAsyncSharedOp
//===----------------------------------------------------------------------===//

def FenceAsyncSharedOp : TT_AMDGPU_Op<"fence_async_shared"> {
  let summary = "Make this wave's earlier LDS writes visible to async copies";
  let description = [{
    On gfx1250, makes the LDS writes that the executing wave issued before
    this op visible to asynchronous copies that read LDS, such as TDM stores.
    It does not synchronize waves, so a barrier is still required before the
    TDM store.

    On other AMD targets, this op has no effect.

    This op is the AMD counterpart of `ttng.fence_async_shared`, but it is
    narrower. It orders only DS writes before asynchronous reads of LDS, such
    as TDM stores. It does not order asynchronous writes to LDS, such as TDM
    loads, with DS accesses, and it has no cluster scope. Membar and fence
    insertion do not handle it as they handle `ttng.fence_async_shared`.
  }];
  let assemblyFormat = "attr-dict";
}

#endif
