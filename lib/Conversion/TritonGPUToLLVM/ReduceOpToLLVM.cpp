#include "ReduceScanCommon.h"

#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Support/LLVM.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/ClusterBarrierMbarAllocator.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::triton;

using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::DistributedEncodingTrait;
using ::mlir::triton::gpu::getOrder;
using ::mlir::triton::gpu::getThreadOrder;
using ::mlir::triton::gpu::getTotalElemsPerThread;

namespace {
struct ReduceOpConversion
    : public ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp> {
public:
  ReduceOpConversion(LLVMTypeConverter &typeConverter,
                     const TargetInfoBase &targetInfo, PatternBenefit benefit,
                     bool enableTreeReduction)
      : ConvertTritonGPUReduceScanToLLVMPattern<triton::ReduceOp>(typeConverter,
                                                                  benefit),
        targetInfo(targetInfo), enableTreeReduction(enableTreeReduction) {}

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isInnerTree(op))
      return rewriteInnerTree(op, adaptor, rewriter);

    ReduceOpHelper helper(op);
    auto regLl =
        ReduceOpHelper::reducedRegLaneLayout(helper.getSrcTy(), op.getAxis());
    auto kAxis = *(regLl.getOutDimNames().begin() + op.getAxis());
    if (regLl.getOutDimSize(kAxis) != 1) {
      return rewriteInnerTree(op, adaptor, rewriter);
    }

    return rewriteDefault(op, adaptor, rewriter);
  }

private:
  const TargetInfoBase &targetInfo;
  bool enableTreeReduction;

  bool isInnerTree(triton::ReduceOp op) const {
    auto attr = op.getReductionOrderingAttr();
    return attr && attr.getValue() == "inner_tree";
  }

  LogicalResult rewriteDefault(triton::ReduceOp op, OpAdaptor adaptor,
                               ConversionPatternRewriter &rewriter) const {
    ReduceOpHelper helper(op);
    Location loc = op->getLoc();
    auto accs = unpackInputsByOperand(loc, op, adaptor, rewriter);
    unsigned axis = op.getAxis();

    auto *ctx = op.getContext();

    LinearLayout regLl = triton::gpu::toLinearLayout(helper.getSrcTy());
    // Remove broadcasting in registers as SliceLayout removes them
    auto removeBroadcast = actionRemoveBroadcastedRegs(regLl);
    if (!removeBroadcast.isIdentity()) {
      regLl = removeBroadcast.apply(regLl);
      for (auto &vals : accs)
        vals = removeBroadcast.apply(vals);
    }

    // First reduce all the values along the axis within each thread.
    std::tie(regLl, accs) =
        reduceWithinThreads(op, std::move(regLl), std::move(accs), rewriter);
    std::tie(regLl, accs) =
        reduceWithinWarps(op, std::move(regLl), std::move(accs), rewriter);

    // reducedRegLaneLayout is used in the AllocationAnalysis to get the size
    // of the scratch space.
    assert(regLl ==
           ReduceOpHelper::reducedRegLaneLayout(helper.getSrcTy(), axis));

    // If we still need to reduce across warps / blocks:
    // Create a temporary layout for reduction within warps.
    // By construction of tmpLl, we will iterate at most 2 times, as the maximum
    // number of warps * blocks is 64 * 16 = 32 * 32.
    // That is, they fit in 2 rounds of warp reductions.
    // Moreover, if we do two rounds, getInterWarpReductionLayout will make sure
    // that the first one does not cross CTAs.
    auto kAxis = *(regLl.getOutDimNames().begin() + axis);
    auto kBlock = StringAttr::get(ctx, "block");
    bool lastCvtCrossesCTAs = false;
    int i = 0;
    while (regLl.getOutDimSize(kAxis) != 1) {
      LinearLayout tmpLl =
          ReduceOpHelper::getInterWarpReductionLayout(regLl, axis);

      // Emit a barrier if we are reusing the shmem
      if (i > 0) {
        sync(rewriter, loc, lastCvtCrossesCTAs, op);
      }
      accs = convertLayoutValues(loc, rewriter, op, regLl, tmpLl, accs);
      lastCvtCrossesCTAs = !mlir::isCvtDimSync(regLl, tmpLl, kBlock);

      std::tie(regLl, accs) =
          reduceWithinWarps(op, std::move(tmpLl), std::move(accs), rewriter);
      ++i;
    }
    assert(i <= 2 && "expected at most 2 rounds of warp reductions");

    // Remove the axis dimension, which at this point is of size 1.
    regLl = removeStandardDim(regLl, axis);

    if (auto resultTy =
            dyn_cast<RankedTensorType>(op.getResult()[0].getType())) {
      auto outputLayout = triton::gpu::toLinearLayout(resultTy);
      if (regLl != outputLayout) {
        // Reuse the shmem
        sync(rewriter, loc, lastCvtCrossesCTAs, op);
        accs =
            convertLayoutValues(loc, rewriter, op, regLl, outputLayout, accs);
      }
    }

    SmallVector<Value> results(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      if (auto resultTy =
              dyn_cast<RankedTensorType>(op.getResult()[i].getType())) {
        results[i] = packTensorElements(loc, getTypeConverter(), accs[i],
                                        rewriter, resultTy);
      } else {
        assert(accs[i].size() == 1 && "expected scalar reduce result");
        results[i] = accs[i][0];
      }
    }
    rewriter.replaceOp(op, results);
    return success();
  }

  LogicalResult rewriteInnerTree(triton::ReduceOp op, OpAdaptor adaptor,
                                 ConversionPatternRewriter &rewriter) const {
    ReduceOpHelper helper(op);
    // Multi-CTA reduction pass generates tt.reduce on 1-element tensors
    // loaded from DSM buffers. These are within-CTA (each CTA has its own
    // buffer copy), but the encoding may not reflect this if cluster_dims > 1.
    // Only allow these specific 1-element cases through.
    if (!helper.isReduceWithinCTA()) {
      auto srcTy = cast<RankedTensorType>(op.getOperands()[0].getType());
      if (srcTy.getShape()[op.getAxis()] != 1) {
        return op.emitError(
            "cross-CTA reduce on tensor with reduction axis size > 1 is not "
            "supported; only 1-element tensors from multi-CTA DSM exchange "
            "are allowed");
      }
      LDBG("Cross-CTA reduce on 1-element tensor (multi-CTA DSM exchange), "
           "proceeding with within-CTA lowering");
    }
    Location loc = op->getLoc();

    auto srcValues = unpackInputs(loc, op, adaptor, rewriter);
    std::map<SmallVector<unsigned>, SmallVector<Value>> accs;
    std::map<SmallVector<unsigned>, SmallVector<Value>> indices;
    // First reduce all the values along axis within each thread.
    reduceWithinThreads(helper, srcValues, accs, indices, rewriter);

    // Then reduce across threads within a warp. When the partial results go
    // through shared memory anyway, reduce-scatter them across the lanes of
    // the reduction axis instead of computing every output in every lane.
    std::optional<unsigned> dupLaneMask;
    if (!helper.isWarpSynchronous())
      dupLaneMask = reduceScatterWithinWarps(helper, accs, indices, rewriter);
    if (!dupLaneMask)
      reduceWithinWarps(helper, accs, rewriter);

    if (helper.isWarpSynchronous()) {
      // If all the values to be reduced are within the same warp there is
      // nothing left to do.
      packResults(helper, accs, rewriter);
      return success();
    }

    // Compute a shared memory base per operand.
    auto smemShape = helper.getScratchRepShape();

    SmallVector<Value> smemBases =
        getSmemBases(op, product<unsigned>(smemShape), rewriter, targetInfo);

    storeWarpReduceToSharedMemory(helper, accs, indices, smemBases, rewriter,
                                  dupLaneMask);

    sync(rewriter, loc, op);

    // The second round of shuffle reduction
    //   now the problem size: sizeInterWarps, s1, s2, .. , sn
    //   where sizeInterWarps is 2^m
    //
    // Each thread needs to process:
    //   elemsPerThread = sizeInterWarps * s1 * s2 .. Sn / numThreads
    accumulatePartialReductions(helper, smemBases, rewriter);

    // We could avoid this barrier in some of the layouts, however this is not
    // the general case.
    // TODO: optimize the barrier in case the layouts are accepted.
    sync(rewriter, loc, op);

    // set output values
    loadReductionAndPackResult(helper, smemShape, smemBases, rewriter);

    return success();
  }

  // Reduce values using a tree of the given arity. Arity=1 performs a linear
  // fold. Arity=3 generates combine(combine(a, b), c) groups that LLVM folds
  // into ternary instructions (e.g. v_maximum3_f32 on AMD).
  SmallVector<Value> treeReduce(Location loc,
                                ConversionPatternRewriter &rewriter,
                                Region &combineOp,
                                SmallVector<SmallVector<Value>> values,
                                unsigned arity) const {
    assert(!values.empty() && arity >= 1);
    if (arity == 1) {
      SmallVector<Value> acc;
      for (auto &cur : values)
        accumulate(loc, rewriter, combineOp, acc, cur);
      return acc;
    }
    while (values.size() > 1) {
      SmallVector<SmallVector<Value>> next;
      for (size_t i = 0; i < values.size(); i += arity) {
        size_t remaining = values.size() - i;
        size_t groupSize = std::min(static_cast<size_t>(arity), remaining);
        if (groupSize == 1) {
          next.push_back(std::move(values[i]));
        } else {
          SmallVector<Value> acc = std::move(values[i]);
          for (size_t j = 1; j < groupSize; ++j)
            accumulate(loc, rewriter, combineOp, acc, values[i + j]);
          next.push_back(std::move(acc));
        }
      }
      values = std::move(next);
    }
    return values.front();
  }
  void accumulate(Location loc, ConversionPatternRewriter &rewriter,
                  Region &combineOp, SmallVector<Value> &acc, ValueRange cur,
                  Value pred = {}) const {
    auto results = applyCombineOp(loc, rewriter, combineOp, acc, cur, pred);
    if (acc.size() < results.size()) {
      acc.resize(results.size());
    }
    for (unsigned i = 0; i < acc.size(); ++i) {
      acc[i] = results[i];
    }
  }

  SmallVector<unsigned> getRegGroupKey(ArrayRef<unsigned> offset, unsigned axis,
                                       unsigned groupSpan) const {
    SmallVector<unsigned> key(offset.begin(), offset.end());
    unsigned axisOffset = key[axis];
    key[axis] = (axisOffset / groupSpan) * groupSpan;
    return key;
  }

  SmallVector<Value>
  reduceValueSequence(Location loc, triton::ReduceOp op,
                      SmallVector<SmallVector<Value>> values,
                      ConversionPatternRewriter &rewriter) const {
    if (values.empty())
      return {};

    if (isInnerTree(op)) {
      while (values.size() > 1) {
        SmallVector<SmallVector<Value>> next;
        for (unsigned i = 0; i + 1 < values.size(); i += 2) {
          SmallVector<Value> merged = values[i];
          accumulate(loc, rewriter, op.getCombineOp(), merged, values[i + 1]);
          next.push_back(std::move(merged));
        }
        if (values.size() % 2 == 1)
          next.push_back(std::move(values.back()));
        values = std::move(next);
      }
      return std::move(values[0]);
    }

    SmallVector<Value> acc;
    for (auto &cur : values)
      accumulate(loc, rewriter, op.getCombineOp(), acc, cur);
    return acc;
  }

  bool matchesResultOffset(ArrayRef<unsigned> key,
                           ArrayRef<unsigned> resultOffs, unsigned axis) const {
    if (key.size() != resultOffs.size() + 1)
      return false;
    for (unsigned dim = 0; dim < resultOffs.size(); ++dim) {
      unsigned keyDim = dim < axis ? dim : dim + 1;
      if (key[keyDim] != resultOffs[dim])
        return false;
    }
    return true;
  }

  SmallVector<SmallVector<Value>>
  unpackInputs(Location loc, triton::ReduceOp op, OpAdaptor adaptor,
               ConversionPatternRewriter &rewriter) const {
    auto types = op.getInputTypes();
    auto operands = adaptor.getOperands();
    unsigned srcElems = getTotalElemsPerThread(types[0]);
    SmallVector<SmallVector<Value>> srcValues(srcElems);
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto values = unpackTensorElements(loc, operands[i], rewriter, types[i]);

      assert(values.size() == srcValues.size());
      for (unsigned j = 0; j < srcValues.size(); ++j) {
        srcValues[j].push_back(values[j]);
      }
    }
    return srcValues;
  }

  SmallVector<SmallVector<Value>>
  unpackInputsByOperand(Location loc, triton::ReduceOp op, OpAdaptor adaptor,
                        ConversionPatternRewriter &rewriter) const {
    auto operands = adaptor.getOperands();
    SmallVector<SmallVector<Value>> srcValues;
    srcValues.reserve(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      srcValues.push_back(unpackTensorElements(loc, operands[i], rewriter,
                                               op.getInputTypes()[i]));
    }
    return srcValues;
  }

  void sync(ConversionPatternRewriter &rewriter, Location loc, bool crossCTA,
            Operation *sourceOp) const {
    if (crossCTA) {
      targetInfo.clusterBarrier(loc, rewriter, sourceOp);
    } else {
      targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);
    }
  }

  void sync(ConversionPatternRewriter &rewriter, Location loc,
            triton::ReduceOp) const {
    targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);
  }

  SmallVector<Value> transferSwizzlingLocalMemImpl(
      Location loc, ConversionPatternRewriter &rewriter,
      const LinearLayout &srcLayout, const LinearLayout &dstLayout,
      ArrayRef<Value> inVals, Type llvmElemTy, Value smemBase,
      Operation *sourceOp) const {
    auto *ctx = rewriter.getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    if (isa<LLVM::LLVMPointerType>(llvmElemTy)) {
      auto llvmElemTyPtr = i64_ty;
      auto newInVals = llvm::to_vector(llvm::map_range(inVals, [&](Value v) {
        return b.ptrtoint(llvmElemTyPtr, v).getResult();
      }));
      auto outVals = transferSwizzlingLocalMemImpl(
          loc, rewriter, srcLayout, dstLayout, newInVals, llvmElemTyPtr,
          smemBase, sourceOp);
      for (auto &v : outVals)
        v = b.inttoptr(llvmElemTy, v);
      return outVals;
    }

    if (llvmElemTy.getIntOrFloatBitWidth() < 8) {
      auto i8ElemTy = i8_ty;
      auto newInVals = llvm::to_vector(llvm::map_range(
          inVals, [&](Value v) { return b.zext(i8ElemTy, v).getResult(); }));
      auto outVals = transferSwizzlingLocalMemImpl(
          loc, rewriter, srcLayout, dstLayout, newInVals, i8ElemTy, smemBase,
          sourceOp);
      for (auto &v : outVals)
        v = b.trunc(llvmElemTy, v);
      return outVals;
    }

    auto removeBroadcastSrc = actionRemoveBroadcastedRegs(srcLayout);
    if (!removeBroadcastSrc.isIdentity()) {
      auto prmtSrc = removeBroadcastSrc.apply(srcLayout);
      auto newInVals = removeBroadcastSrc.apply(inVals);
      return transferSwizzlingLocalMemImpl(loc, rewriter, prmtSrc, dstLayout,
                                           newInVals, llvmElemTy, smemBase,
                                           sourceOp);
    }

    auto removeBroadcastDst = actionRemoveBroadcastedRegs(dstLayout);
    if (!removeBroadcastDst.isIdentity()) {
      auto prmtDst = removeBroadcastDst.apply(dstLayout);
      auto outVals =
          transferSwizzlingLocalMemImpl(loc, rewriter, srcLayout, prmtDst,
                                        inVals, llvmElemTy, smemBase, sourceOp);
      return broadcastAs(outVals, dstLayout);
    }

    auto bitwidth = llvmElemTy.getIntOrFloatBitWidth();
    auto smem =
        triton::gpu::optimalSwizzlingLdSt(srcLayout, dstLayout, bitwidth);

    auto kReg = str_attr("register");
    auto kWarp = str_attr("warp");
    auto kBlock = str_attr("block");
    auto kReps = str_attr("reps");
    auto nReps = smem.getInDimSize(kReps);
    auto reps = LinearLayout::identity1D(nReps, kReg, kReps);

    auto totalStoreCvt = srcLayout.invertAndCompose(smem);
    auto totalLoadCvt = dstLayout.invertAndCompose(smem);

    auto permStore =
        regPermForDivide(totalStoreCvt, reps, /*left=*/false).value();
    totalStoreCvt = permStore.apply(totalStoreCvt);
    auto permutedInVals = permStore.apply(inVals);
    auto permLoad =
        regPermForDivide(totalLoadCvt, reps, /*left=*/false).value();
    totalLoadCvt = permLoad.apply(totalLoadCvt);

    auto storeCvt = *divideRight(totalStoreCvt, reps);
    auto loadCvt = *divideRight(totalLoadCvt, reps);
    auto kOffset = str_attr("offset");
    auto nBlock = storeCvt.getInDimSize(kBlock);
    storeCvt = storeCvt.reshapeOuts(
        {{kOffset, storeCvt.getTotalOutDimSize() / nBlock}, {kBlock, nBlock}});
    loadCvt = loadCvt.reshapeOuts(
        {{kOffset, loadCvt.getTotalOutDimSize() / nBlock}, {kBlock, nBlock}});

    auto tileSize = storeCvt.getInDimSize(kReg);

    assert(permutedInVals.size() == tileSize * nReps);
    SmallVector<Value> outVals;
    auto affineOffset = b.i32_val(0);
    auto maskSpanAffineOffset = 0;

    bool isWarpSync = mlir::isCvtDimSync(srcLayout, dstLayout, kWarp);
    bool isBlockSync = mlir::isCvtDimSync(srcLayout, dstLayout, kBlock);
    auto emitBarrier = [&]() {
      if (isWarpSync) {
        targetInfo.warpSync(loc, rewriter);
      } else if (isBlockSync) {
        targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);
      } else {
        targetInfo.clusterBarrier(loc, rewriter, sourceOp);
      }
    };

    for (int i = 0; i < nReps; ++i) {
      if (i > 0)
        emitBarrier();
      auto tileInVals =
          ArrayRef<Value>(permutedInVals).slice(i * tileSize, tileSize);
      lowerLdStShared(loc, ctx, storeCvt, tileInVals, llvmElemTy, smemBase,
                      /*paddingShifts=*/{}, affineOffset, maskSpanAffineOffset,
                      /*affineBlockOffset=*/Value(),
                      /*maskSpanAffineBlock=*/0, rewriter, targetInfo);
      emitBarrier();
      auto tileOutVals = lowerLdStShared(
          loc, ctx, loadCvt, {}, llvmElemTy, smemBase, /*paddingShifts=*/{},
          affineOffset, maskSpanAffineOffset, /*affineBlockOffset=*/Value(),
          /*maskSpanAffineBlock=*/0, rewriter, targetInfo);
      llvm::append_range(outVals, tileOutVals);
    }

    outVals = permLoad.inverse().apply(outVals);
    return outVals;
  }

  SmallVector<int64_t> getSmemBaseOffsets(triton::ReduceOp op,
                                          const LinearLayout &srcLayout,
                                          const LinearLayout &dstLayout) const {
    std::vector<unsigned> indices(op.getNumOperands());
    std::iota(indices.begin(), indices.end(), 0);
    llvm::stable_sort(indices, [&](unsigned lhs, unsigned rhs) {
      return getBitwidth(op.getInputTypes()[lhs]) >
             getBitwidth(op.getInputTypes()[rhs]);
    });

    SmallVector<int64_t> offsets(op.getNumOperands());
    int64_t offset = 0;
    for (unsigned idx : indices) {
      offsets[idx] = offset;
      auto inputTy = op.getInputTypes()[idx];
      auto bytes = getNumScratchElemsSwizzledCvt(srcLayout, dstLayout,
                                                 getBitwidth(inputTy)) *
                   (getBitwidth(inputTy) / 8);
      offset += bytes;
    }
    return offsets;
  }

  SmallVector<SmallVector<Value>>
  convertLayoutValues(Location loc, ConversionPatternRewriter &rewriter,
                      triton::ReduceOp op, const LinearLayout &srcLayout,
                      const LinearLayout &dstLayout,
                      const SmallVector<SmallVector<Value>> &inVals) const {
    SmallVector<SmallVector<Value>> outVals(op.getNumOperands());
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto base =
        LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op.getOperation());
    auto baseOffsets = getSmemBaseOffsets(op, srcLayout, dstLayout);

    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto inputTy = cast<RankedTensorType>(op.getInputTypes()[i]);
      auto llvmElemTy =
          getTypeConverter()->convertType(inputTy.getElementType());
      auto smemBase =
          b.gep(base.getType(), i8_ty, base, b.i32_val(baseOffsets[i]));
      outVals[i] =
          transferSwizzlingLocalMemImpl(loc, rewriter, srcLayout, dstLayout,
                                        inVals[i], llvmElemTy, smemBase, op);
    }
    return outVals;
  }

  void packVectorized(SmallVector<SmallVector<Value>> &accs,
                      ConversionPatternRewriter &rewriter) const {
    auto loc = accs.front().front().getLoc();
    for (auto &acc : accs) {
      SmallVector<Value> packedAcc;
      for (unsigned reg = 0; reg < acc.size(); reg += 2) {
        auto vector = packLLVector(loc, {acc[reg], acc[reg + 1]}, rewriter);
        packedAcc.emplace_back(std::move(vector));
      }
      acc = std::move(packedAcc);
    }
  }

  using InThreadVectorizeOpKind = ReduceOpHelper::InThreadVectorizeOpKind;

  template <typename Op>
  static Value createBinaryOp(OpBuilder &builder, Location loc, Value lhs,
                              Value rhs) {
    return Op::create(builder, loc, lhs.getType(), lhs, rhs);
  }

  Value createInThreadVectorizedCombineOp(OpBuilder &builder, Location loc,
                                          InThreadVectorizeOpKind kind,
                                          Value lhs, Value rhs) const {
    using CreateOpFn = Value (*)(OpBuilder &, Location, Value, Value);
    static const DenseMap<InThreadVectorizeOpKind, CreateOpFn> builders = {
        {InThreadVectorizeOpKind::AddF, createBinaryOp<LLVM::FAddOp>},
        {InThreadVectorizeOpKind::MulF, createBinaryOp<LLVM::FMulOp>},
        {InThreadVectorizeOpKind::MinNumF, createBinaryOp<LLVM::MinNumOp>},
        {InThreadVectorizeOpKind::MaxNumF, createBinaryOp<LLVM::MaxNumOp>},
        {InThreadVectorizeOpKind::MinimumF, createBinaryOp<LLVM::MinimumOp>},
        {InThreadVectorizeOpKind::MaximumF, createBinaryOp<LLVM::MaximumOp>},
        {InThreadVectorizeOpKind::AddI, createBinaryOp<LLVM::AddOp>},
        {InThreadVectorizeOpKind::MulI, createBinaryOp<LLVM::MulOp>},
        {InThreadVectorizeOpKind::MinSI, createBinaryOp<LLVM::SMinOp>},
        {InThreadVectorizeOpKind::MaxSI, createBinaryOp<LLVM::SMaxOp>},
        {InThreadVectorizeOpKind::MinUI, createBinaryOp<LLVM::UMinOp>},
        {InThreadVectorizeOpKind::MaxUI, createBinaryOp<LLVM::UMaxOp>},
    };
    auto createOp = builders.lookup(kind);
    if (!createOp)
      llvm::report_fatal_error("Unsupported in-thread vectorize op kind");
    return createOp(builder, loc, lhs, rhs);
  }

  std::unique_ptr<Region>
  createVectorCombineRegion(triton::ReduceOp op,
                            bool supportBitwidth32Elementwise) const {
    auto kind = ReduceOpHelper(op).getInThreadVectorizeOpKind(
        targetInfo.supportBitwidth16Elementwise(),
        supportBitwidth32Elementwise);
    if (kind == InThreadVectorizeOpKind::None)
      return nullptr;

    auto loc = op.getLoc();
    auto vecTy = vec_ty(op.getInputTypes().front().getElementType(), 2);
    auto storage = std::make_unique<Region>();
    auto *block = new Block();
    storage->push_back(block);
    Value lhs = block->addArgument(vecTy, loc);
    Value rhs = block->addArgument(vecTy, loc);

    OpBuilder builder(op.getContext());
    builder.setInsertionPointToStart(block);
    Value result =
        createInThreadVectorizedCombineOp(builder, loc, kind, lhs, rhs);
    triton::ReduceReturnOp::create(builder, loc, ValueRange{result});
    return storage;
  }

  void unpackVectorized(Location loc, SmallVector<SmallVector<Value>> &accs,
                        ConversionPatternRewriter &rewriter,
                        Region *reduction) const {
    for (auto &acc : accs) {
      SmallVector<Value> unpacked;
      for (Value val : acc) {
        auto elems = unpackLLVector(loc, val, rewriter);
        assert(elems.size() == 2 && "expected a 2-lane packed vector");
        if (reduction) {
          SmallVector<Value> cur = {elems[0]};
          accumulate(loc, rewriter, *reduction, cur, {elems[1]});
          unpacked.emplace_back(cur[0]);
        } else {
          unpacked.emplace_back(elems[0]);
          unpacked.emplace_back(elems[1]);
        }
      }
      acc = std::move(unpacked);
    }
  }

  // Reduce along the op axis for elements that are in the same thread. The
  // accumulated value is stored in accs.
  void reduceWithinThreads(
      ReduceOpHelper &helper, SmallVector<SmallVector<Value>> &srcValues,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    RankedTensorType operandType = op.getInputTypes()[0];
    SmallVector<SmallVector<unsigned>> offsets =
        emitOffsetForLayout(helper.getSrcLayout(), operandType);

    llvm::MapVector<ArrayRef<unsigned>, int> uniqueOffsets;
    for (int i = 0; i < offsets.size(); ++i) {
      uniqueOffsets.insert({offsets[i], i});
    }

    auto srcIndices = emitIndices(op.getLoc(), rewriter, targetInfo,
                                  helper.getSrcLayout(), operandType, true);
    unsigned axis = op.getAxis();
    unsigned contigPerThread = helper.getContigPerThreadOnReductionAxis();

    SmallVector<int> iterOrder;
    for (const auto &[_, i] : uniqueOffsets)
      iterOrder.push_back(i);

    std::map<SmallVector<unsigned>, SmallVector<int>> regGroups;
    for (int idx : iterOrder) {
      regGroups[getRegGroupKey(offsets[idx], axis, contigPerThread)].push_back(
          idx);
    }

    if (isInnerTree(op)) {
      for (auto &[key, group] : regGroups) {
        llvm::sort(group, [&](int lhs, int rhs) {
          return offsets[lhs][axis] < offsets[rhs][axis];
        });

        SmallVector<SmallVector<Value>> groupValues;
        groupValues.reserve(group.size());
        for (int idx : group)
          groupValues.push_back(srcValues[idx]);

        accs[key] = reduceValueSequence(op.getLoc(), op, std::move(groupValues),
                                        rewriter);
        indices[key] = srcIndices[group.front()];
      }
      return;
    }

    auto reduceGroup = [&](SmallVector<int> &group) {
      llvm::sort(group, [&](int lhs, int rhs) {
        return offsets[lhs][axis] < offsets[rhs][axis];
      });

      SmallVector<SmallVector<Value>> groupValues;
      groupValues.reserve(group.size());
      for (int idx : group)
        groupValues.push_back(srcValues[idx]);

      // Packing pairs neighbours, so an odd group stays scalar.
      std::unique_ptr<Region> vectorCombineRegion;
      if (enableTreeReduction && groupValues.size() % 2 == 0)
        vectorCombineRegion = createVectorCombineRegion(
            op, targetInfo.supportBitwidth32Elementwise());
      if (!vectorCombineRegion)
        return reduceValueSequence(op.getLoc(), op, std::move(groupValues),
                                   rewriter);

      unsigned numOperands = op.getNumOperands();
      SmallVector<SmallVector<Value>> packedByOperand(numOperands);
      for (auto &values : groupValues) {
        for (unsigned opIdx = 0; opIdx < numOperands; ++opIdx)
          packedByOperand[opIdx].push_back(values[opIdx]);
      }
      packVectorized(packedByOperand, rewriter);

      SmallVector<SmallVector<Value>> packedValues;
      for (unsigned i = 0; i < packedByOperand.front().size(); ++i) {
        SmallVector<Value> values;
        for (unsigned opIdx = 0; opIdx < numOperands; ++opIdx)
          values.push_back(packedByOperand[opIdx][i]);
        packedValues.push_back(std::move(values));
      }

      Operation &combinerOp = vectorCombineRegion->front().front();
      unsigned arity = targetInfo.getReductionTreeArity(&combinerOp);
      auto reduced = treeReduce(op.getLoc(), rewriter, *vectorCombineRegion,
                                std::move(packedValues), arity);

      SmallVector<SmallVector<Value>> reducedByOperand(numOperands);
      for (unsigned opIdx = 0; opIdx < numOperands; ++opIdx)
        reducedByOperand[opIdx].push_back(reduced[opIdx]);
      unpackVectorized(op.getLoc(), reducedByOperand, rewriter,
                       &op.getCombineOp());

      SmallVector<Value> result;
      for (unsigned opIdx = 0; opIdx < numOperands; ++opIdx)
        result.push_back(reducedByOperand[opIdx][0]);
      return result;
    };

    // Unordered reductions may combine all register groups that contribute to
    // the same output element.  Keeping the groups separate forces each
    // vectorized group to be reduced to a scalar before the partial results
    // are combined, which introduces one horizontal vector reduction per
    // group.  Merge them first so vector packing stays live across the whole
    // in-thread reduction and is unpacked only once.
    std::map<SmallVector<unsigned>, SmallVector<int>> mergedRegGroups;
    for (auto &[groupKey, group] : regGroups) {
      auto key = groupKey;
      key[axis] = 0;
      llvm::append_range(mergedRegGroups[key], group);
    }
    for (auto &[key, group] : mergedRegGroups) {
      accs[key] = reduceGroup(group);
      indices[key] = srcIndices[group.front()];
    }
  }

  std::pair<LinearLayout, SmallVector<SmallVector<Value>>>
  reduceWithinThreads(triton::ReduceOp op, LinearLayout layout,
                      SmallVector<SmallVector<Value>> accs,
                      ConversionPatternRewriter &rewriter) const {
    auto *ctx = op.getContext();
    auto loc = op.getLoc();
    unsigned axis = op.getAxis();
    auto kReg = str_attr("register");
    auto linearAttr = triton::gpu::LinearEncodingAttr::get(ctx, layout);
    auto basesPerDim = linearAttr.basesPerDim(kReg, /*skipBroadcast=*/true);
    unsigned axisPack = basesPerDim[axis];
    if (axisPack == 1) {
      return {std::move(layout), std::move(accs)};
    }

    ReduceOpHelper helper(op);
    // Packing pairs registers 2k and 2k+1, so digit 0 must have radix 2.
    // Create the vectorized region if needed.
    std::unique_ptr<Region> vectorCombineRegion;
    if (enableTreeReduction && layout.getInputRadix(kReg, 0) == 2)
      vectorCombineRegion = createVectorCombineRegion(
          op, targetInfo.supportBitwidth32Elementwise());
    bool vectorize = vectorCombineRegion != nullptr;

    // Bring the registers that move the axis to the front.
    auto perm = ReduceOpHelper::moveAxisBasesToFront(layout, axis, vectorize);
    if (!perm.isIdentity()) {
      layout = perm.apply(layout);
      for (auto &vals : accs)
        vals = perm.apply(vals);
    }

    // Pack the inputs into vector values.
    if (vectorize)
      packVectorized(accs, rewriter);

    // If we pack along the reduction axis, we need to process half the
    // registers.
    const auto &regBases = layout.getBases().lookup(kReg);
    bool packAlongAxis = vectorize && regBases.front()[axis] != 0;
    if (packAlongAxis)
      axisPack /= 2;

    Region &combineRegion =
        vectorCombineRegion ? *vectorCombineRegion : op.getCombineOp();

    Operation *combinerOp = vectorCombineRegion
                                ? &vectorCombineRegion->front().front()
                                : op.getSingleCombiner();
    unsigned arity =
        !enableTreeReduction
            ? 1
            : (combinerOp ? targetInfo.getReductionTreeArity(combinerOp) : 2);
    // Chunk only long scalar fadd folds: several register-contiguous spans can
    // otherwise form a high-pressure dependency chain. With one or two spans,
    // there is no repeated cross-span fold to break. Keep other combiners flat
    // so target combines such as AMD's ternary max remain visible. Inner-tree
    // reductions are handled separately above.
    unsigned linearChunkSize = helper.getContigPerThreadOnReductionAxis();
    bool chunkLinearFAdd =
        arity == 1 && isa_and_nonnull<arith::AddFOp>(op.getSingleCombiner()) &&
        llvm::divideCeil(axisPack, linearChunkSize) > 2;

    // Perform the in-thread reduction.
    unsigned numOperands = accs.size();
    SmallVector<SmallVector<Value>> reduced(numOperands);
    unsigned regs = accs.front().size();
    for (unsigned regBase = 0; regBase < regs; regBase += axisPack) {
      SmallVector<SmallVector<Value>> vals;
      for (unsigned i = 0; i < axisPack; ++i) {
        SmallVector<Value> cur(numOperands);
        for (unsigned opIdx = 0; opIdx < numOperands; ++opIdx)
          cur[opIdx] = accs[opIdx][regBase + i];
        vals.push_back(std::move(cur));
      }
      SmallVector<Value> acc;
      if (chunkLinearFAdd) {
        auto numChunks =
            llvm::divideCeil(vals.size(), static_cast<size_t>(linearChunkSize));
        for (size_t chunkIdx : llvm::seq(numChunks)) {
          size_t begin = chunkIdx * linearChunkSize;
          size_t end = std::min(begin + linearChunkSize, vals.size());
          SmallVector<SmallVector<Value>> chunk(
              std::make_move_iterator(vals.begin() + begin),
              std::make_move_iterator(vals.begin() + end));
          auto partial =
              treeReduce(loc, rewriter, combineRegion, std::move(chunk), 1);
          accumulate(loc, rewriter, combineRegion, acc, partial);
        }
      } else {
        acc = treeReduce(loc, rewriter, combineRegion, std::move(vals), arity);
      }
      for (unsigned opIdx = 0; opIdx < numOperands; ++opIdx)
        reduced[opIdx].push_back(acc[opIdx]);
    }
    accs = std::move(reduced);

    // Unpack the vector values into the accumulator values.
    // Reduce one last time via the scalar combine op if we packed along the
    // axis.
    if (vectorize) {
      Region *reduceAfterUnpacking =
          packAlongAxis ? &op.getCombineOp() : nullptr;
      unpackVectorized(loc, accs, rewriter, reduceAfterUnpacking);
    }

    // Update the layout, killing the axis bases along registers.
    layout = ReduceOpHelper::zeroBasesAlongDimAndReorder(layout, axis, kReg);
    layout = layout.removeZeroBasesAlongDim(kReg);
    return {std::move(layout), std::move(accs)};
  }

  // Reduce lane bases that move the reduction axis. The mask identifies the
  // lane-id bits that distinguish values belonging to the same reduction.
  std::pair<LinearLayout, SmallVector<SmallVector<Value>>>
  reduceWithinWarps(triton::ReduceOp op, LinearLayout layout,
                    SmallVector<SmallVector<Value>> accs,
                    ConversionPatternRewriter &rewriter) const {
    auto *ctx = op.getContext();
    auto kLane = str_attr("lane");
    const auto &laneBases = layout.getBases().lookup(kLane);
    unsigned reduceLaneIdMask = 0;
    unsigned broadcastLaneIdMask = 0;
    for (unsigned bit = 0; bit < laneBases.size(); ++bit) {
      if (laneBases[bit][op.getAxis()] != 0) {
        reduceLaneIdMask |= 1u << bit;
      } else if (llvm::all_of(laneBases[bit],
                              [](int32_t x) { return x == 0; })) {
        broadcastLaneIdMask |= 1u << bit;
      }
    }
    if (reduceLaneIdMask == 0)
      return {std::move(layout), std::move(accs)};

    warpReduce(op, reduceLaneIdMask, broadcastLaneIdMask, accs, rewriter);

    layout = ReduceOpHelper::zeroBasesAlongDimAndReorder(layout, op.getAxis(),
                                                         kLane);
    return {std::move(layout), std::move(accs)};
  }

  void warpReduce(triton::ReduceOp op, unsigned reduceLaneIdMask,
                  unsigned broadcastLaneIdMask,
                  SmallVector<SmallVector<Value>> &accs,
                  ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto vectorCombineRegion =
        createVectorCombineRegion(op, /*supportBitwidth32Elementwise=*/false);
    unsigned regs = accs.front().size();
    for (unsigned reg = 0; reg < regs; ++reg) {
      SmallVector<Value> acc(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        acc[i] = accs[i][reg];
      }
      // The target interface speaks (numLanes, interleave); map the contiguous
      // lane-ID run back. Non-contiguous masks use shuffles.
      unsigned firstBit = llvm::countr_zero(reduceLaneIdMask);
      unsigned numBits = llvm::popcount(reduceLaneIdMask);
      bool contiguous = reduceLaneIdMask != 0 &&
                        reduceLaneIdMask == (((1u << numBits) - 1) << firstBit);
      bool targetReduced =
          contiguous &&
          targetInfo.warpReduce(rewriter, loc, acc, op, 1u << numBits,
                                1u << firstBit, broadcastLaneIdMask);
      if (!targetReduced) {
        // Shuffle pairs of independent outputs in one 32-bit register.
        if (vectorCombineRegion && reg + 1 < regs) {
          for (unsigned i = 0; i < op.getNumOperands(); ++i)
            acc[i] = packLLVector(loc, {acc[i], accs[i][reg + 1]}, rewriter);
          shuffleAndCombine(op, reduceLaneIdMask, acc, *vectorCombineRegion,
                            rewriter, broadcastLaneIdMask);
          for (unsigned i = 0; i < op.getNumOperands(); ++i) {
            auto values = unpackLLVector(loc, acc[i], rewriter);
            accs[i][reg] = values[0];
            accs[i][reg + 1] = values[1];
          }
          ++reg;
          continue;
        }
        shuffleAndCombine(op, reduceLaneIdMask, acc, op.getCombineOp(),
                          rewriter, broadcastLaneIdMask);
      }
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        accs[i][reg] = acc[i];
      }
    }
  }

  void shuffleAndCombine(
      triton::ReduceOp op, unsigned reduceLaneIdMask, SmallVector<Value> &acc,
      Region &combineRegion, ConversionPatternRewriter &rewriter,
      std::optional<unsigned> broadcastMask = std::nullopt) const {
    // No reduction to do
    if (reduceLaneIdMask == 0)
      return;
    auto moduleOp = op->getParentOfType<ModuleOp>();
    unsigned warpSize =
        triton::gpu::TritonGPUDialect::getThreadsPerWarp(moduleOp);
    assert(reduceLaneIdMask < warpSize &&
           "expected reduce lane ID mask to be strictly less than warp size");

    unsigned firstBit = llvm::countr_zero(reduceLaneIdMask);
    unsigned numBits = llvm::popcount(reduceLaneIdMask);
    unsigned contiguousMask = ((1u << numBits) - 1) << firstBit;

    // Keep target-specific optimized reductions for the common contiguous
    // case. Non-contiguous lane distributions require one XOR shuffle per
    // participating lane-id bit. Packed vector combines bypass this path:
    // the scalar combiner cannot consume packed values.
    if (reduceLaneIdMask == contiguousMask &&
        &combineRegion == &op.getCombineOp()) {
      warpReduce(rewriter, op.getLoc(), acc, op, 1u << numBits, 1u << firstBit,
                 /*pred=*/Value(), broadcastMask);
      return;
    }

    // Not that it matters a lot, but a more reasonable iteration order would be
    // from bit 0 to bit llvm::Log2_32(warpSize) - 1. Changing this breaks a ton
    // of bitwise comparisons so we stick with the legacy inverse order
    // INNER_TREE counts up instead, matching warpReduce.
    unsigned numLaneBits = llvm::Log2_32(warpSize);
    for (unsigned step = 0; step < numLaneBits; ++step) {
      unsigned bit = isInnerTree(op) ? step : numLaneBits - 1 - step;
      unsigned mask = 1u << bit;
      if ((reduceLaneIdMask & mask) == 0)
        continue;
      SmallVector<Value> shfl(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto b = TritonLLVMOpBuilder(op.getLoc(), rewriter);
        Value value = acc[i];
        if (auto ty = dyn_cast<VectorType>(value.getType())) {
          assert(ty.getNumElements() * ty.getElementTypeBitWidth() == 32);
          value = b.bitcast(value, i32_ty);
        }
        shfl[i] = targetInfo.shuffleXor(rewriter, op.getLoc(), value, mask);
        shfl[i] = b.bitcast(shfl[i], acc[i].getType());
      }
      accumulate(op.getLoc(), rewriter, combineRegion, acc, shfl);
    }
    if (!op.isCommutative()) {
      // The lane with all reduction bits clear combines each subtree in the
      // same order. Broadcast its result instead of ordering both operands at
      // every step of the tree.
      auto b = TritonLLVMOpBuilder(op.getLoc(), rewriter);
      Value leader = b.and_(getLaneId(rewriter, op.getLoc()),
                            b.i32_val(~reduceLaneIdMask));
      for (Value &value : acc)
        value = targetInfo.shuffleIdx(rewriter, op.getLoc(), value, leader);
    }
  }

  // Apply warp reduction across the given number of contiguous lanes using op
  // region and the accumulator values as source.
  void warpReduce(ConversionPatternRewriter &rewriter, Location loc,
                  SmallVector<Value> &acc, triton::ReduceOp op,
                  unsigned numLaneToReduce, unsigned interleave,
                  Value pred = {},
                  std::optional<unsigned> broadcastMask = std::nullopt) const {
    auto success = targetInfo.warpReduce(
        rewriter, loc, acc, op, numLaneToReduce, interleave, broadcastMask);
    if (success)
      return;

    if (isInnerTree(op)) {
      // INNER_TREE: count-up shuffle order (1, 2, 4, ...) to build the
      // reduction tree from adjacent lanes first. This ensures bitwise-
      // identical results regardless of num_warps, because the tree
      // structure is determined by lane proximity, not by the total
      // number of active lanes.
      for (unsigned N = 1; N <= numLaneToReduce / 2; N <<= 1) {
        SmallVector<Value> shfl(acc.size());
        for (unsigned i = 0; i < acc.size(); ++i) {
          shfl[i] =
              targetInfo.shuffleXor(rewriter, loc, acc[i], N * interleave);
        }
        accumulate(op.getLoc(), rewriter, op.getCombineOp(), acc, shfl, pred);
      }
    } else {
      for (unsigned N = numLaneToReduce / 2; N > 0; N >>= 1) {
        SmallVector<Value> shfl(acc.size());
        for (unsigned i = 0; i < acc.size(); ++i) {
          shfl[i] =
              targetInfo.shuffleXor(rewriter, loc, acc[i], N * interleave);
        }
        accumulate(op.getLoc(), rewriter, op.getCombineOp(), acc, shfl, pred);
      }
    }
    if (!op.isCommutative() && !pred) {
      // Mirror the leader broadcast in shuffleAndCombine (#12045): lanes
      // that the result layout treats as redundant must agree. The
      // (numLanes, interleave) pair denotes a contiguous lane-ID run; map
      // it back to mask form. Predicated reductions keep their own values.
      auto moduleOp = op->getParentOfType<ModuleOp>();
      unsigned warpSize =
          triton::gpu::TritonGPUDialect::getThreadsPerWarp(moduleOp);
      unsigned fullMask = warpSize - 1;
      unsigned reduceLaneIdMask;
      if (numLaneToReduce == warpSize) {
        reduceLaneIdMask = fullMask;
      } else if (numLaneToReduce != 0 && llvm::isPowerOf2_32(numLaneToReduce) &&
                 interleave != 0 && llvm::isPowerOf2_32(interleave)) {
        unsigned numBits = llvm::Log2_32(numLaneToReduce);
        unsigned firstBit = llvm::Log2_32(interleave);
        if (firstBit + numBits > llvm::Log2_32(warpSize))
          return;
        reduceLaneIdMask = ((1u << numBits) - 1) << firstBit;
      } else {
        return;
      }
      auto b = TritonLLVMOpBuilder(loc, rewriter);
      Value leader =
          b.and_(getLaneId(rewriter, loc), b.i32_val(~reduceLaneIdMask));
      for (Value &value : acc)
        value = targetInfo.shuffleIdx(rewriter, loc, value, leader);
    }
  }

  // The lane-id bits whose lane basis moves along the reduction axis.
  unsigned getReduceLaneIdMask(ReduceOpHelper &helper) const {
    triton::ReduceOp op = helper.getOperation();
    auto *ctx = op.getContext();
    LinearLayout layout = triton::gpu::toLinearLayout(helper.getSrcTy());
    const auto &laneBases = layout.getBases().lookup(str_attr("lane"));
    unsigned mask = 0;
    for (unsigned bit = 0; bit < laneBases.size(); ++bit)
      if (laneBases[bit][op.getAxis()] != 0)
        mask |= 1u << bit;
    return mask;
  }

  // Reduce across threads within each warp.
  void
  reduceWithinWarps(ReduceOpHelper &helper,
                    std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
                    ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    // warpReduce shuffles a contiguous run of lane-id bits. Reduce a mask with
    // gaps (e.g. bits {0, 2}) one bit at a time instead.
    unsigned reduceLaneIdMask = getReduceLaneIdMask(helper);
    if (reduceLaneIdMask != 0 && !llvm::isShiftedMask_32(reduceLaneIdMask)) {
      for (auto &[key, acc] : accs)
        shuffleAndCombine(op, reduceLaneIdMask, acc, op.getCombineOp(),
                          rewriter, /*broadcastMask=*/0);
      return;
    }
    unsigned sizeIntraWarps = helper.getIntraWarpSizeWithUniqueData();
    unsigned threadOffsetOnReductionAxis =
        helper.getThreadOffsetOnReductionAxis();
    for (auto it : accs) {
      const SmallVector<unsigned> &key = it.first;
      SmallVector<Value> &acc = accs[key];
      warpReduce(rewriter, op.getLoc(), acc, op, sizeIntraWarps,
                 threadOffsetOnReductionAxis);
    }
  }

  // Reduce-scatter across the lanes of the reduction axis. The butterfly in
  // reduceWithinWarps computes every output in every lane: numOutputs *
  // log2(lanes) shuffles per thread. Here each of the first (highest) lane
  // bits instead keeps half of the outputs, selected by the lane's bit, and
  // sends the other half to the partner lane; the remaining lane bits then use
  // the butterfly on the outputs that are left, and `indices` is updated to
  // point at the outputs each lane owns. Two scatter steps already remove
  // about 70% of the shuffles for 128 outputs, while every further step adds
  // selects and live temporaries in register-bound epilogues (measured:
  // spills and slower kernels), so at most two steps are scattered. Each output
  // still combines (own, partner) over the lane bits in the butterfly's order,
  // so the values match it bitwise. Returns the axis lane bits whose lanes
  // still hold duplicate outputs, or nullopt when nothing was scattered.
  // TRITON_DISABLE_REDUCE_SCATTER=1 restores the butterfly.
  std::optional<unsigned> reduceScatterWithinWarps(
      ReduceOpHelper &helper,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    auto why = [&](const char *reason) -> std::optional<unsigned> {
      LDBG("reduce-scatter skipped: " << reason);
      return std::nullopt;
    };
    if (triton::tools::getBoolEnv("TRITON_DISABLE_REDUCE_SCATTER"))
      return std::nullopt;
    if (isInnerTree(op) || !op.isCommutative())
      return why("inner_tree or non-commutative");
    // Only where the warp reduction would otherwise be a shuffle butterfly:
    // NVIDIA lowers integer and (on sm100) float min/max warp reductions to
    // redux.sync, and AMD uses DPP, which groups the additions differently.
    Operation *combiner = op.getSingleCombiner();
    if (!targetInfo.isCuda() || !combiner ||
        !isa<arith::AddFOp, arith::MulFOp>(combiner))
      return why("not a CUDA float add/mul reduction");
    if (helper.getNumRegGroupsOnAxis() != 1)
      return why("several register groups on the axis");
    unsigned laneMask = getReduceLaneIdMask(helper);
    if (laneMask == 0 || !llvm::isShiftedMask_32(laneMask))
      return why("no / non-contiguous axis lane bits");
    unsigned numLanes = 1u << llvm::popcount(laneMask);
    unsigned firstBit = llvm::countr_zero(laneMask);
    if (helper.getIntraWarpSizeWithUniqueData() != numLanes ||
        helper.getThreadOffsetOnReductionAxis() != (1u << firstBit))
      return why("lane count/offset mismatch");
    unsigned axis = op.getAxis();

    // Plan. Number the outputs by their sorted (lexicographic) key. Step s
    // pairs output i with i | (1 << s), so the pairs of a step must differ by
    // one uniform offset off the axis. Scattering on the low index bits first
    // makes each surviving output reduce a contiguous run of inputs; emitted
    // depth-first below, the inputs are consumed in the order they were
    // produced and die right away. The lane bits are still combined in the
    // butterfly's order (highest first), which keeps the results bitwise
    // identical: scattering only changes which lane ends up holding an output.
    SmallVector<SmallVector<unsigned>> keys;
    for (const auto &kv : accs)
      keys.push_back(kv.first);
    constexpr unsigned kMaxScatterSteps = 2;
    unsigned numSteps = std::min(llvm::Log2_32(numLanes), kMaxScatterSteps);
    size_t outputsPerSlot = size_t{1} << numSteps;
    if (keys.size() < outputsPerSlot || !llvm::isPowerOf2_64(keys.size()))
      return why("outputs per thread not a power of two >= 2^steps");
    SmallVector<unsigned> masks;
    SmallVector<SmallVector<unsigned>> deltas;
    for (unsigned s = 0; s < numSteps; ++s) {
      size_t bit = size_t{1} << s;
      SmallVector<unsigned> delta(keys[0].size());
      for (unsigned d = 0; d < delta.size(); ++d) {
        if (keys[bit][d] < keys[0][d])
          return why("non-monotonic output keys");
        delta[d] = keys[bit][d] - keys[0][d];
      }
      if (delta[axis] != 0)
        return why("output pairs differ along the axis");
      for (size_t i = 0; i < keys.size(); ++i) {
        if (i & bit)
          continue;
        for (unsigned d = 0; d < delta.size(); ++d)
          if (keys[i][d] + delta[d] != keys[i | bit][d])
            return why("output pairs differ by a non-uniform offset");
      }
      masks.push_back((numLanes >> (s + 1)) << firstBit);
      deltas.push_back(std::move(delta));
    }

    LDBG("reduce-scatter: " << keys.size() << " outputs per thread over "
                            << numLanes << " lanes");
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value laneId = getLaneId(rewriter, loc);
    unsigned numOperands = op.getNumOperands();
    SmallVector<Value> bits;
    for (unsigned mask : masks)
      bits.push_back(b.icmp_ne(b.and_(laneId, b.i32_val(mask)), b.i32_val(0)));
    std::function<SmallVector<Value>(int, size_t)> emit = [&](int s,
                                                              size_t lo) {
      if (s < 0)
        return accs[keys[lo]];
      SmallVector<Value> aLo = emit(s - 1, lo);
      SmallVector<Value> aHi = emit(s - 1, lo | (size_t{1} << s));
      SmallVector<Value> keep(numOperands), recv(numOperands);
      for (unsigned o = 0; o < numOperands; ++o) {
        // A lane with the step's bit set keeps the upper output.
        Value send = b.select(bits[s], aLo[o], aHi[o]);
        keep[o] = b.select(bits[s], aHi[o], aLo[o]);
        recv[o] = targetInfo.shuffleXor(rewriter, loc, send, masks[s]);
      }
      accumulate(loc, rewriter, op.getCombineOp(), keep, recv);
      return keep;
    };
    std::map<SmallVector<unsigned>, SmallVector<Value>> outAccs, outIdx;
    for (size_t i = 0; i < keys.size(); i += outputsPerSlot) {
      const auto &k = keys[i];
      outAccs[k] = emit(static_cast<int>(numSteps) - 1, i);
      SmallVector<Value> idx = indices[k];
      for (unsigned s = 0; s < numSteps; ++s)
        for (unsigned d = 0; d < idx.size(); ++d)
          if (deltas[s][d] != 0)
            idx[d] = b.add(idx[d], b.select(bits[s], b.i32_val(deltas[s][d]),
                                            b.i32_val(0)));
      outIdx[k] = std::move(idx);
    }
    accs = std::move(outAccs);
    indices = std::move(outIdx);
    // The remaining (lower) axis lane bits: butterfly, as reduceWithinWarps
    // would, over the outputs each lane kept.
    unsigned scatteredMask = 0;
    for (unsigned mask : masks)
      scatteredMask |= mask;
    unsigned restMask = laneMask & ~scatteredMask;
    if (restMask)
      for (auto &[key, acc] : accs)
        shuffleAndCombine(op, restMask, acc, op.getCombineOp(), rewriter,
                          /*broadcastMask=*/0);
    return restMask;
  }

  // Pack the accumulator values and replace the reduce op with the result.
  void packResults(ReduceOpHelper &helper,
                   std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
                   ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    unsigned axis = op.getAxis();
    SmallVector<Value> results(op.getNumOperands());
    if (auto firstResultTy =
            dyn_cast<RankedTensorType>(op.getResult()[0].getType())) {
      auto resultLayout = cast<SliceEncodingAttr>(firstResultTy.getEncoding());
      unsigned resultElems = getTotalElemsPerThread(firstResultTy);
      SmallVector<SmallVector<unsigned>> resultOffsets =
          emitOffsetForLayout(resultLayout, firstResultTy);
      SmallVector<SmallVector<Value>> resultVals(
          op.getNumOperands(), SmallVector<Value>(resultElems));

      for (unsigned j = 0; j < resultElems; ++j) {
        SmallVector<SmallVector<Value>> groupVals;
        for (const auto &[key, vals] : accs) {
          if (matchesResultOffset(key, resultOffsets[j], axis))
            groupVals.push_back(vals);
        }
        SmallVector<Value> reduced =
            reduceValueSequence(loc, op, std::move(groupVals), rewriter);
        for (unsigned i = 0; i < op.getNumOperands(); ++i)
          resultVals[i][j] = reduced[i];
      }

      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto resultTy = cast<RankedTensorType>(op.getResult()[i].getType());
        results[i] = packTensorElements(loc, getTypeConverter(), resultVals[i],
                                        rewriter, resultTy);
      }
    } else {
      SmallVector<SmallVector<Value>> groupVals;
      groupVals.reserve(accs.size());
      for (const auto &[_, vals] : accs)
        groupVals.push_back(vals);
      SmallVector<Value> reduced =
          reduceValueSequence(loc, op, std::move(groupVals), rewriter);
      for (unsigned i = 0; i < op.getNumOperands(); ++i)
        results[i] = reduced[i];
    }
    rewriter.replaceOp(op, results);
  }

  void storeWarpReduceToSharedMemory(
      ReduceOpHelper &helper,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &accs,
      std::map<SmallVector<unsigned>, SmallVector<Value>> &indices,
      SmallVector<Value> &smemBases, ConversionPatternRewriter &rewriter,
      std::optional<unsigned> dupLaneMask = std::nullopt) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcLayout =
        mlir::cast<DistributedEncodingTrait>(helper.getSrcLayout());
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    unsigned axis = op.getAxis();
    auto smemShape = helper.getScratchRepShape();

    // Lezcano: We should move all the shared memory logic to use LLs natively
    auto srcShape = helper.getSrcShape();
    auto kLane = rewriter.getStringAttr("lane");
    auto [multiDimLaneId, isRepresentativeLane] =
        delinearize(rewriter, loc, srcLayout, srcShape, kLane, laneId);
    auto kWarp = rewriter.getStringAttr("warp");
    auto [multiDimWarpId, isRepresentativeWarp] =
        delinearize(rewriter, loc, srcLayout, srcShape, kWarp, warpId);

    // Every lane whose reduction-axis lane-id bits are zero holds the reduced
    // value. Test those bits directly, since they need not be contiguous.
    // After a reduce-scatter only the unscattered axis bits hold duplicates
    // (indices already point at each lane's own outputs).
    unsigned zeroMask = dupLaneMask.value_or(getReduceLaneIdMask(helper));
    Value write = b.and_(isRepresentativeLane, isRepresentativeWarp);
    if (zeroMask)
      write = b.and_(
          write, b.icmp_eq(b.and_(laneId, b.i32_val(zeroMask)), b.i32_val(0)));

    Value warpIdAxis = multiDimWarpId[axis];

    unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
    unsigned numRegGroups = helper.getNumRegGroupsOnAxis();
    auto smemOrder = helper.getOrderWithAxisAtBeginning();

    std::map<unsigned, unsigned> axisOffsetToGroupIdx;
    if (numRegGroups > 1) {
      SmallVector<unsigned> axisOffsets;
      axisOffsets.reserve(accs.size());
      for (const auto &[key, _] : accs)
        axisOffsets.push_back(key[axis]);
      llvm::sort(axisOffsets);

      for (unsigned axisVal : axisOffsets) {
        if (axisOffsetToGroupIdx.find(axisVal) == axisOffsetToGroupIdx.end())
          axisOffsetToGroupIdx[axisVal] = axisOffsetToGroupIdx.size();
      }
      assert(axisOffsetToGroupIdx.size() == numRegGroups &&
             "unexpected number of register groups");
    }

    for (auto it : accs) {
      const SmallVector<unsigned> &key = it.first;
      SmallVector<Value> &acc = it.second;

      SmallVector<Value> writeIdx = indices[key];
      if (numRegGroups > 1) {
        unsigned regGroupIdx = axisOffsetToGroupIdx[key[axis]];
        Value groupOffset =
            b.add(b.i32_val(regGroupIdx * sizeInterWarps), warpIdAxis);
        writeIdx[axis] = groupOffset;
      } else {
        writeIdx[axis] = warpIdAxis;
      }
      Value writeOffset =
          linearize(rewriter, loc, writeIdx, smemShape, smemOrder);
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value writePtr =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], writeOffset);
        targetInfo.storeShared(rewriter, loc, writePtr, acc[i], write);
      }
    }
  }

  // Load the reduction of each warp and accumulate them to a final value and
  // store back to shared memory.
  void accumulatePartialReductions(ReduceOpHelper &helper,
                                   SmallVector<Value> &smemBases,
                                   ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    auto smemShape = helper.getScratchRepShape();
    unsigned elems = product<unsigned>(smemShape);
    unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto mod = op->getParentOfType<ModuleOp>();
    int numLanes = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
    int numWarps = triton::gpu::lookupNumWarps(op);
    int numThreads = numLanes * numWarps;

    Value threadId = getThreadId(rewriter, loc);
    Value warpSize = b.i32_val(numLanes);
    Value laneId = b.urem(threadId, warpSize);
    Value zero = b.i32_val(0);

    unsigned elemsPerThread = llvm::divideCeil(elems, numThreads);
    Value threadIsNeeded = b.icmp_slt(threadId, b.i32_val(elems));
    Value readOffset = threadId;
    for (unsigned round = 0; round < elemsPerThread; ++round) {
      // An NPOT scratch ends in a partial round.
      if (round > 0 && round == elemsPerThread - 1 && elems % numThreads)
        threadIsNeeded = b.icmp_slt(readOffset, b.i32_val(elems));
      SmallVector<Value> acc(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value readPtr =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], readOffset);
        acc[i] = targetInfo.loadShared(rewriter, loc, readPtr, elemTy,
                                       threadIsNeeded);
      }
      warpReduce(rewriter, loc, acc, op, sizeInterWarps, 1 /* interleave */,
                 threadIsNeeded);
      // only the first thread in each sizeInterWarps is writing
      Value writeOffset = readOffset;
      SmallVector<Value> writePtrs(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        writePtrs[i] =
            b.gep(smemBases[i].getType(), elemTy, smemBases[i], writeOffset);
      }

      Value laneIdModSizeInterWarps = b.urem(laneId, b.i32_val(sizeInterWarps));
      Value laneIdModSizeInterWarpsIsZero =
          b.icmp_eq(laneIdModSizeInterWarps, zero);
      Value pred = b.and_(threadIsNeeded, laneIdModSizeInterWarpsIsZero);

      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        targetInfo.storeShared(rewriter, loc, writePtrs[i], acc[i], pred);
      }

      if (round != elemsPerThread - 1) {
        readOffset = b.add(readOffset, b.i32_val(numThreads));
      }
    }
  }

  SmallVector<Value> loadAndReduceRegGroups(
      Location loc, triton::ReduceOp op, ArrayRef<Value> smemBases,
      SmallVector<Value> readIdx, ArrayRef<unsigned> smemShape,
      ArrayRef<unsigned> smemOrder, unsigned axis, unsigned numRegGroups,
      unsigned sizeInterWarps, ConversionPatternRewriter &rewriter) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    SmallVector<SmallVector<Value>> groupVals;
    groupVals.reserve(numRegGroups);
    for (unsigned g = 0; g < numRegGroups; ++g) {
      SmallVector<Value> vals;
      vals.reserve(op.getNumOperands());
      SmallVector<Value> groupReadIdx = readIdx;
      groupReadIdx[axis] = b.i32_val(g * sizeInterWarps);
      Value offset =
          linearize(rewriter, loc, groupReadIdx, smemShape, smemOrder);
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value ptr = b.gep(smemBases[i].getType(), elemTy, smemBases[i], offset);
        vals.push_back(b.load(elemTy, ptr));
      }
      groupVals.push_back(std::move(vals));
    }
    return reduceValueSequence(loc, op, std::move(groupVals), rewriter);
  }

  SmallVector<Value>
  loadAndReduceScalarRegGroups(Location loc, triton::ReduceOp op,
                               ArrayRef<Value> smemBases, unsigned numRegGroups,
                               unsigned sizeInterWarps,
                               ConversionPatternRewriter &rewriter) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    SmallVector<SmallVector<Value>> groupVals;
    groupVals.reserve(numRegGroups);
    for (unsigned g = 0; g < numRegGroups; ++g) {
      SmallVector<Value> vals;
      vals.reserve(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        auto elemTy = getElementType(op, i);
        Value ptr = b.gep(smemBases[i].getType(), elemTy, smemBases[i],
                          b.i32_val(g * sizeInterWarps));
        vals.push_back(b.load(elemTy, ptr));
      }
      groupVals.push_back(std::move(vals));
    }
    return reduceValueSequence(loc, op, std::move(groupVals), rewriter);
  }

  // Load the final reduction from shared memory and replace the reduce result
  // with it.
  void loadReductionAndPackResult(ReduceOpHelper &helper,
                                  SmallVector<unsigned> smemShape,
                                  SmallVector<Value> &smemBases,
                                  ConversionPatternRewriter &rewriter) const {
    triton::ReduceOp op = helper.getOperation();
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto axis = op.getAxis();
    auto smemOrder = helper.getOrderWithAxisAtBeginning();

    unsigned numRegGroups = helper.getNumRegGroupsOnAxis();
    unsigned sizeInterWarps = helper.getInterWarpSizeWithUniqueData();

    SmallVector<Value> results(op.getNumOperands());
    if (numRegGroups > 1) {
      if (auto firstResultTy =
              dyn_cast<RankedTensorType>(op.getResult()[0].getType())) {
        auto resultLayout =
            cast<SliceEncodingAttr>(firstResultTy.getEncoding());
        unsigned resultElems = getTotalElemsPerThread(firstResultTy);
        auto resultIndices = emitIndices(loc, rewriter, targetInfo,
                                         resultLayout, firstResultTy, true);
        auto resultShape = firstResultTy.getShape();
        assert(resultIndices.size() == resultElems);

        SmallVector<SmallVector<Value>> resultVals(
            op.getNumOperands(), SmallVector<Value>(resultElems));
        for (size_t j = 0; j < resultElems; ++j) {
          SmallVector<Value> readIdx = resultIndices[j];
          readIdx.insert(readIdx.begin() + axis, b.i32_val(0));
          for (size_t resultIdx = 0, resultDim = resultShape.size();
               resultIdx < resultDim; ++resultIdx) {
            auto smemIdx = resultIdx < axis ? resultIdx : resultIdx + 1;
            if (resultShape[resultIdx] > smemShape[smemIdx]) {
              readIdx[smemIdx] =
                  b.urem(readIdx[smemIdx], b.i32_val(smemShape[smemIdx]));
            }
          }

          SmallVector<Value> vals = loadAndReduceRegGroups(
              loc, op, smemBases, readIdx, smemShape, smemOrder, axis,
              numRegGroups, sizeInterWarps, rewriter);
          for (unsigned i = 0; i < op.getNumOperands(); ++i)
            resultVals[i][j] = vals[i];
        }

        for (unsigned i = 0; i < op.getNumOperands(); ++i) {
          auto resultTy = cast<RankedTensorType>(op.getResult()[i].getType());
          results[i] = packTensorElements(loc, getTypeConverter(),
                                          resultVals[i], rewriter, resultTy);
        }
      } else {
        SmallVector<Value> vals = loadAndReduceScalarRegGroups(
            loc, op, smemBases, numRegGroups, sizeInterWarps, rewriter);
        for (unsigned i = 0; i < op.getNumOperands(); ++i)
          results[i] = vals[i];
      }
      rewriter.replaceOp(op, results);
      return;
    }

    // If the only user of the (single) result is a convert_layout to another
    // distributed layout, read the final values from the reduction scratch
    // straight in that layout and replace the convert: this skips loading
    // every output into every thread (slice layout) and the convert's own
    // shared-memory round trip. TRITON_DISABLE_REDUCE_SCATTER=1 turns this
    // off too.
    bool foldCvt = !triton::tools::getBoolEnv("TRITON_DISABLE_REDUCE_SCATTER");
    if (foldCvt && op.getNumOperands() == 1 && op.getResult()[0].hasOneUse()) {
      auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(
          *op.getResult()[0].getUsers().begin());
      auto resultTy = dyn_cast<RankedTensorType>(op.getResult()[0].getType());
      auto cvtTy = cvt ? dyn_cast<RankedTensorType>(cvt.getType()) : nullptr;
      // The scratch holds only this CTA's outputs, so the convert must not
      // move data between CTAs.
      if (cvt && resultTy && cvtTy &&
          isa<DistributedEncodingTrait>(cvtTy.getEncoding()) &&
          cvtTy.getShape() == resultTy.getShape() &&
          mlir::isCvtDimSync(resultTy, cvtTy,
                             rewriter.getStringAttr("block"))) {
        auto elemTy = getElementType(op, 0);
        auto cvtIndices = emitIndices(loc, rewriter, targetInfo,
                                      cvtTy.getEncoding(), cvtTy, true);
        auto resultShape = resultTy.getShape();
        SmallVector<Value> vals(cvtIndices.size());
        for (size_t j = 0; j < cvtIndices.size(); ++j) {
          SmallVector<Value> readIdx = cvtIndices[j];
          readIdx.insert(readIdx.begin() + op.getAxis(), b.i32_val(0));
          for (size_t r = 0; r < resultShape.size(); ++r) {
            auto smemIdx = r < op.getAxis() ? r : r + 1;
            if (resultShape[r] > smemShape[smemIdx])
              readIdx[smemIdx] =
                  b.urem(readIdx[smemIdx], b.i32_val(smemShape[smemIdx]));
          }
          Value readOffset =
              linearize(rewriter, loc, readIdx, smemShape, smemOrder);
          Value readPtr =
              b.gep(smemBases[0].getType(), elemTy, smemBases[0], readOffset);
          vals[j] = b.load(elemTy, readPtr);
        }
        Value packed =
            packTensorElements(loc, getTypeConverter(), vals, rewriter, cvtTy);
        rewriter.replaceOp(cvt, packed);
        Value dead = LLVM::UndefOp::create(
            rewriter, loc, getTypeConverter()->convertType(resultTy));
        rewriter.replaceOp(op, dead);
        return;
      }
    }
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto elemTy = getElementType(op, i);
      if (auto resultTy =
              dyn_cast<RankedTensorType>(op.getResult()[i].getType())) {
        auto resultLayout = cast<SliceEncodingAttr>(resultTy.getEncoding());
        unsigned resultElems = getTotalElemsPerThread(resultTy);
        auto resultIndices = emitIndices(loc, rewriter, targetInfo,
                                         resultLayout, resultTy, true);
        auto resultShape = resultTy.getShape();
        assert(resultIndices.size() == resultElems);

        SmallVector<Value> resultVals(resultElems);
        for (size_t j = 0; j < resultElems; ++j) {
          SmallVector<Value> readIdx = resultIndices[j];
          readIdx.insert(readIdx.begin() + op.getAxis(), b.i32_val(0));
          for (size_t resultIdx = 0, resultDim = resultShape.size();
               resultIdx < resultDim; ++resultIdx) {
            auto smemIdx = resultIdx < op.getAxis() ? resultIdx : resultIdx + 1;
            if (resultShape[resultIdx] > smemShape[smemIdx]) {
              readIdx[smemIdx] =
                  b.urem(readIdx[smemIdx], b.i32_val(smemShape[smemIdx]));
            }
          }

          Value readOffset =
              linearize(rewriter, loc, readIdx, smemShape, smemOrder);
          Value readPtr =
              b.gep(smemBases[i].getType(), elemTy, smemBases[i], readOffset);
          resultVals[j] = b.load(elemTy, readPtr);
        }

        results[i] = packTensorElements(loc, getTypeConverter(), resultVals,
                                        rewriter, resultTy);
      } else {
        // 0d-tensor -> scalar
        results[i] = b.load(elemTy, smemBases[i]);
      }
    }
    rewriter.replaceOp(op, results);
  }
};
} // namespace

void mlir::triton::populateReduceOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfoBase &targetInfo, PatternBenefit benefit) {
  populateReduceOpToLLVMPatternsWithOptions(typeConverter, patterns, targetInfo,
                                            benefit, true);
}

void mlir::triton::populateReduceOpToLLVMPatternsWithOptions(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfoBase &targetInfo, PatternBenefit benefit,
    bool enableTreeReduction) {
  patterns.add<ReduceOpConversion>(typeConverter, targetInfo, benefit,
                                   enableTreeReduction);
}
