#include "PatternTritonGPUOpToLLVM.h"

#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"
#include "Utility.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Fp4ToFpOpToLLVMBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

// Unpack in PTX so ptxas can use conversion byte selectors. NVVM's byte
// extraction adds separate permutes.
static constexpr const char *FP4ToBf16NativePtx =
    "{\n"
    ".reg .b8 b<4>;\n"
    "mov.b32 {b0, b1, b2, b3}, $4;\n"
    "cvt.rn.bf16x2.e2m1x2 $0, b0;\n"
    "cvt.rn.bf16x2.e2m1x2 $1, b1;\n"
    "cvt.rn.bf16x2.e2m1x2 $2, b2;\n"
    "cvt.rn.bf16x2.e2m1x2 $3, b3;\n"
    "}";

// Convert 8 fp4 elements packed into a 32-bit value into 8 bf16 (or f16)
// elements packed into 4 32-bit values with integer bit tricks.
static std::array<Value, 4> upcastFp4BitTricks(Location loc,
                                               RewriterBase &rewriter,
                                               Value packed, bool toFp16) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto prmt = [&](Value lo, Value hi, Value sel) {
    return LLVM::NVIDIA::permute(loc, rewriter, lo, hi, sel);
  };
  auto c = [&](uint32_t v) { return b.i32_val(static_cast<int32_t>(v)); };
  Value sign = b.and_(packed, c(0x88888888));
  Value mag = b.and_(packed, c(0x77777777));
  if (toFp16) {
    Value magHi = b.lshr(mag, c(16));
    Value signLo = b.lshr(sign, c(3));
    Value signHi = b.lshr(signLo, c(16));
    Value lo = b.or_(prmt(c(0x3C383000), c(0x4C484440), mag),
                     prmt(c(0x00008000), c(0), signLo));
    Value hi = b.or_(prmt(c(0x3C383000), c(0x4C484440), magHi),
                     prmt(c(0x00008000), c(0), signHi));
    std::array<Value, 4> results;
    Value bytes[2] = {lo, hi};
    for (int i = 0; i < 4; ++i) {
      Value half =
          b.trunc(i16_ty, i % 2 ? b.lshr(bytes[i / 2], c(16)) : bytes[i / 2]);
      Value f16x2 = NVVM::ConvertF8x2ToF16x2Op::create(
          rewriter, loc, vec_ty(f16_ty, 2), b.bitcast(half, vec_ty(i8_ty, 2)),
          Float8E4M3FNType::get(rewriter.getContext()), /*relu=*/false);
      results[i] = b.bitcast(f16x2, i32_ty);
    }
    return results;
  }
  Value signLo = b.lshr(sign, c(3));
  Value signHi = b.lshr(sign, c(19));
  Value magHi = b.lshr(mag, c(16));
  Value expLo = prmt(c(0xC0800000), c(0xC0804000), mag);
  Value expHi = prmt(c(0xC0800000), c(0xC0804000), magHi);
  Value lo = b.or_(prmt(c(0x3F3F3F00), c(0x40404040), mag),
                   prmt(c(0x00008000), c(0), signLo));
  Value hi = b.or_(prmt(c(0x3F3F3F00), c(0x40404040), magHi),
                   prmt(c(0x00008000), c(0), signHi));
  return {prmt(expLo, lo, c(20800)), prmt(expLo, lo, c(29538)),
          prmt(expHi, hi, c(20800)), prmt(expHi, hi, c(29538))};
}

static Value createInlineAsmUpcast(Location loc, RewriterBase &rewriter,
                                   const std::string &ptx, Type retType,
                                   Value packedVec) {
  PTXBuilder builder;
  SmallVector<PTXBuilder::Operand *> operands;
  for (int i = 0; i < 4; i++) {
    operands.push_back(builder.newOperand("=r"));
  }
  operands.push_back(builder.newOperand(packedVec, "r"));
  auto &ptxOp = *builder.create(ptx);
  ptxOp(operands, /*onlyAttachMLIRArgs=*/true);
  Value result = builder.launch(rewriter, loc, retType, false);
  return result;
}

namespace {
class Fp4ToFpOpPattern : public Fp4ToFpOpConversionBase {
public:
  Fp4ToFpOpPattern(LLVMTypeConverter &typeConverter,
                   const NVIDIA::TargetInfo &targetInfo, PatternBenefit benefit)
      : Fp4ToFpOpConversionBase(typeConverter, benefit),
        targetInfo(targetInfo) {}

protected:
  std::array<Value, 8> upcastPackedFp4(Fp4ToFpOp op,
                                       ConversionPatternRewriter &rewriter,
                                       Value packedVec,
                                       Type elemType) const override {
    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    bool toFp16 = elemType == f16_ty;
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    std::array<Value, 8> results;
    if (toFp16 && targetInfo.getComputeCapability() >= 100 &&
        targetInfo.getPtxVersion() >= 86) {
      Value bytes = b.bitcast(packedVec, vec_ty(i8_ty, 4));
      for (int i = 0; i < 4; ++i) {
        Value byte = b.extract_element(bytes, b.i32_val(i));
        Value elements = NVVM::ConvertF4x2ToF16x2Op::create(
            rewriter, loc, vec_ty(f16_ty, 2), byte, Float4E2M1FNType::get(ctx),
            false);
        results[2 * i] = b.extract_element(elements, b.i32_val(0));
        results[2 * i + 1] = b.extract_element(elements, b.i32_val(1));
      }
      return results;
    }
    std::array<Value, 4> words;
    if (!toFp16 && targetInfo.getComputeCapability() >= 100 &&
        targetInfo.getPtxVersion() >= 92) {
      SmallVector<Type> rets(4, i32_ty);
      Value ret = createInlineAsmUpcast(loc, rewriter, FP4ToBf16NativePtx,
                                        struct_ty(rets), packedVec);
      for (int i = 0; i < 4; i++)
        words[i] = b.extract_val(ret, i);
    } else {
      words = upcastFp4BitTricks(loc, rewriter, b.bitcast(packedVec, i32_ty),
                                 toFp16);
    }
    for (int i = 0; i < 4; i++) {
      Value elements = b.bitcast(words[i], vec_ty(elemType, 2));
      results[2 * i] = b.extract_element(elements, b.i32_val(0));
      results[2 * i + 1] = b.extract_element(elements, b.i32_val(1));
    }
    return results;
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
};
} // anonymous namespace

void mlir::triton::NVIDIA::populateFp4ToFpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfo &targetInfo, PatternBenefit benefit) {
  patterns.add<Fp4ToFpOpPattern>(typeConverter, targetInfo, benefit);
}
