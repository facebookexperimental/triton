#include <algorithm>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/PatternMatch.h"
// Utility.h has global using-directives.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wheader-hygiene"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#pragma clang diagnostic pop
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/StrUtil.h"
#include "unittest/Tools/MixedRadixLayouts.h"
#include "unittest/Util/ScopedAllowNpot.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Signals.h"

template <typename T> static std::string stringifyLLVMType(const T &t) {
  std::string str;
  llvm::raw_string_ostream ros(str);
  ros << t;
  return str;
}

namespace mlir {
// gtest printer for mlir::Attribute.  This must live in namespace mlir in order
// for it to be found via ADL.
static void PrintTo(const Attribute &attr, std::ostream *os) {
  *os << stringifyLLVMType(attr);
}
} // namespace mlir

namespace mlir::triton::gpu {
namespace {

std::vector<DistributedEncodingTrait>
createDistributedEncodings(MLIRContext &ctx) {
  // Assorted distributed encodings to run tests on
  // Define a tensor shape
  auto rank = 2;
  SmallVector<SmallVector<unsigned>> orders = {{0, 1}, {1, 0}};
  SmallVector<triton::gpu::CGAEncodingAttr> cgaLayouts = {
      triton::gpu::CGAEncodingAttr::get1CTALayout(&ctx, rank),
      triton::gpu::CGAEncodingAttr::fromSplitParams(&ctx, {4, 2}, {2, 2},
                                                    {1, 0}),
  };
  std::vector<DistributedEncodingTrait> distributedEncodings;

  // Create blocked and slice(blocked) encodings
  {
    SmallVector<unsigned> sizePerThread = {4, 4};
    SmallVector<unsigned> threadsPerWarp = {4, 8};
    SmallVector<unsigned> warpsPerCTA = {2, 2};

    for (auto cgaLayout : cgaLayouts) {
      for (const auto &order : orders) {
        auto blockedEncoding = triton::gpu::BlockedEncodingAttr::get(
            &ctx, sizePerThread, threadsPerWarp, warpsPerCTA, order, cgaLayout);
        distributedEncodings.push_back(blockedEncoding);
        distributedEncodings.push_back(
            triton::gpu::SliceEncodingAttr::get(&ctx, 0, blockedEncoding));
      }
    }
  }

  // Create an MMAv2 and DotOperandEncodingAttr (MMAv3 doesn't support linear
  // layouts yet)
  {
    for (auto versionMajor : {2, 3}) {
      unsigned versionMinor = 0;
      auto kWidth = 2;
      SmallVector<unsigned> warpsPerCTA{4, 2};
      auto instrShape = versionMajor == 2 ? SmallVector<unsigned>{16, 8}
                                          : SmallVector<unsigned>{16, 32, 16};
      auto mma = triton::gpu::NvidiaMmaEncodingAttr::get(
          &ctx, versionMajor, versionMinor, warpsPerCTA, cgaLayouts[0],
          instrShape);
      distributedEncodings.push_back(mma);
      // Create an opIdx=0 and opIdx=1 encoding
      for (unsigned opIdx = 0; opIdx < 2; ++opIdx) {
        if (opIdx == 1 && versionMajor == 3) {
          // MMAv3 doesn't support register operand on the rhs
          continue;
        }
        distributedEncodings.push_back(
            triton::gpu::DotOperandEncodingAttr::get(&ctx, opIdx, mma, kWidth));
      }
    }
  }
  return distributedEncodings;
}

std::string strReplace(std::string s, const std::string &from,
                       const std::string &to) {
  size_t start_pos = 0;
  while ((start_pos = s.find(from, start_pos)) != std::string::npos) {
    s.replace(start_pos, from.length(), to);
    start_pos += to.length();
  }
  return s;
}

// We use some abbreviations when spelling out MLIR types.
std::string expandTyStr(std::string s) {
  s = strReplace(s, "T<", "tensor<");
  s = strReplace(s, "#B", "#ttg.blocked");
  s = strReplace(s, "spt", "sizePerThread");
  s = strReplace(s, "tpw", "threadsPerWarp");
  s = strReplace(s, "wpc", "warpsPerCTA");
  s = strReplace(s, "ord", "order");
  return s;
}

class InferLayoutTest : public ::testing::Test {
public:
  InferLayoutTest()
      : inferLayout(
            ctx.getOrLoadDialect<TritonGPUDialect>()
                ->getRegisteredInterface<DialectInferLayoutInterface>()) {}

protected:
  static MLIRContext ctx;

  DialectInferLayoutInterface *inferLayout;
};

/*static*/ MLIRContext InferLayoutTest::ctx;

void testReshape(RankedTensorType srcTy, RankedTensorType dstTy,
                 DialectInferLayoutInterface *inferLayout,
                 bool longErrors = true) {

  MLIRContext *ctx = srcTy.getContext();

  // Capture any errors from calling inferReshapeNoOpReorderEncoding, so we can
  // print them if we expected the reshape to succeed but it failed.
  std::vector<std::string> diags;
  Attribute inferredEnc;
  LogicalResult result = success();
  {
    ScopedDiagnosticHandler scopedHandler(
        ctx, [&](Diagnostic &diag) { diags.push_back("  - " + diag.str()); });
    result = inferLayout->inferReshapeOpEncoding(
        srcTy.getShape(), srcTy.getEncoding(), dstTy.getShape(), inferredEnc,
        UnknownLoc::get(ctx));
  }

  // We expect the reshape to succeed as long as the inputs have the same
  // number of elements
  EXPECT_TRUE(succeeded(result))
      << "Expected reshape to succeed, but it didn't!  Error(s):\n"
      << join(diags, "\n");

  if (auto expectedEnc = dstTy.getEncoding()) {
    EXPECT_EQ(inferredEnc, expectedEnc);
  }

  // We know that infer(srcShape, srcEnc, dstShape) => dstEnc.  Check that it
  // works the other way around too: infer(dstShape, dstEnc, srcShape) =>
  // srcEnc.  (This is an invariant of the inference function.)
  // Even more, we check that the inferred encoding is structurally the same as
  // the src encoding, showing that the inference is consistent.
  {
    std::vector<std::string> diags;
    ScopedDiagnosticHandler scopedHandler(
        ctx, [&](Diagnostic &diag) { diags.push_back("  - " + diag.str()); });
    Attribute inferredSrcEnc;
    auto result = inferLayout->inferReshapeOpEncoding(
        dstTy.getShape(), inferredEnc, srcTy.getShape(), inferredSrcEnc,
        UnknownLoc::get(ctx));
    EXPECT_TRUE(succeeded(result))
        << "Inverse encoding inference (" << triton::join(dstTy.getShape(), "x")
        << " " << stringifyLLVMType(inferredEnc) << " -> "
        << triton::join(srcTy.getShape(), "x") << "failed:\n"
        << join(diags, "\n");
    auto srcLinear = toLinearLayout(srcTy);
    auto inferredSrcLinear = toLinearLayout(srcTy.getShape(), inferredSrcEnc);
    EXPECT_EQ(inferredSrcLinear, srcLinear)
        << "Inverse encoding inference (" << triton::join(dstTy.getShape(), "x")
        << " " << stringifyLLVMType(inferredEnc) << " -> "
        << triton::join(srcTy.getShape(), "x")
        << " gave the wrong result.  Expected " << srcLinear.toString()
        << " but "
        << "got " << inferredSrcLinear.toString() << ".\n";
  }

  // The functional characterisation of resize is that, if we have a srcLayout
  // and a dstLayout, then the flattened layouts are views of the same data
  // when considered as C-contiguous.
  auto makeFlattenedCContig = [](ArrayRef<int64_t> shape, Attribute layout) {
    auto ctx = layout.getContext();
    auto linear = toLinearLayout(shape, layout);
    auto dims = standardOutDimNames(ctx, shape.size());
    std::reverse(dims.begin(), dims.end());
    return linear.transposeOuts(dims).reshapeOuts(
        {{dims.back(), linear.getTotalOutDimSize()}});
  };
  EXPECT_EQ(makeFlattenedCContig(srcTy.getShape(), srcTy.getEncoding()),
            makeFlattenedCContig(dstTy.getShape(), inferredEnc));
}

class InferReshapeOpEncodingTest
    : public InferLayoutTest,
      public ::testing::WithParamInterface<
          std::tuple<std::string /*srcTy*/, std::string /*dstTy*/>> {};

TEST_P(InferReshapeOpEncodingTest, DoIt) {
  std::string srcTyStr = expandTyStr(std::get<0>(GetParam()));
  std::string dstTyStr = expandTyStr(std::get<1>(GetParam()));

  auto src = mlir::parseType(srcTyStr, &ctx);
  if (!src)
    FAIL() << "Could not parse source type: " << srcTyStr;

  auto dst = mlir::parseType(dstTyStr, &ctx);
  if (!dst)
    FAIL() << "Could not parse destination type: " << dstTyStr;

  testReshape(cast<RankedTensorType>(src), cast<RankedTensorType>(dst),
              inferLayout, /*longErrors=*/true);
}

// A testcase of {a, b, c} means:
//  - if `c` is false, check that a reshape from shape+encoding `a` to shape `b`
//    is deemed impossible.
//  - else if `c` is true:
//    - check that a reshape from shape+encoding `a` to shape `b` yields an
//      encoding that makes the reshape a nop, and
//    - if b has an encoding, check that the inferred encoding matches b's.
INSTANTIATE_TEST_SUITE_P(
    Reshapes, InferReshapeOpEncodingTest,
    ::testing::ValuesIn(std::vector<std::tuple<std::string /*srcTy*/,
                                               std::string /*dstTy*/>>({
        // Use raw strings in here so clang-format doesn't try to wrap them.
        {R"(T<128x64xf32, #B<{spt=[1,1], tpw=[1,32], wpc=[1,1], ord=[1,0]}>>)",
         R"(T<8192xf32,   #B<{spt=[1],   tpw=[32],   wpc=[1],   ord=[0]}>>)"},

        {R"(T<128xf32,  #B<{spt=[4],   tpw=[32],   wpc=[1],   ord=[0]}>>)",
         R"(T<32x4xf32, #B<{spt=[1,4], tpw=[32,1], wpc=[1,1], ord=[1,0]}>>)"},

        {R"(T<128xf32,  #B<{spt=[4],   tpw=[32],   wpc=[1],   ord=[0]}>>)",
         R"(T<16x8xf32, #B<{spt=[1,4], tpw=[16,2], wpc=[1,1], ord=[1,0]}>>)"},

        {R"(T<32x32xf32, #B<{spt=[2,2], tpw=[32,1], wpc=[1,1], ord=[1,0]}>>)",
         "T<1024xf32>"},

        {R"(T<32x4xf32,     #B<{spt=[1,4],     tpw=[32,1],     wpc=[1,1],     ord=[1,0]}>>)",
         R"(T<2x16x2x2xf32, #B<{spt=[1,1,2,2], tpw=[2,16,1,1], wpc=[1,1,1,1], ord=[3,2,1,0]}>>)"},

        {R"(T<4x32xf32,     #B<{spt=[4,1],     tpw=[1,32],     wpc=[1,1],     ord=[0,1]}>>)",
         R"(T<2x2x2x16xf32, #B<{spt=[2,2,1,1], tpw=[1,1,2,16], wpc=[1,1,1,1], ord=[1,0,3,2]}>>)"},

        {R"(T<32x32xf32,     #B<{spt=[4,4],     tpw=[4,8],     wpc=[1,1],     ord=[1,0]}>>)",
         R"(T<2x16x2x16xf32, #B<{spt=[1,4,1,4], tpw=[1,4,2,4], wpc=[1,1,1,1], ord=[3,2,1,0]}>>)"},

        {R"(T<32x32xf32,     #B<{spt=[4,4],     tpw=[4,8],     wpc=[1,1],     ord=[1,0]}>>)",
         R"(T<16x2x16x2xf32, #B<{spt=[2,2,2,2], tpw=[4,1,8,1], wpc=[1,1,1,1], ord=[3,2,1,0]}>>)"},

        {R"(T<32x32xf32, #B<{spt=[4,4], tpw=[4,8], wpc=[1,1], ord=[0,1]}>>)",
         R"(T<16x2x16x2xf32>)"},

        // nop reshape, but the block size is 2x larger than the tensor.
        {R"(T<4x2x2x4xf32, #B<{spt=[2,1,1,2], tpw=[2,1,1,2], wpc=[2,2,1,1], ord=[0,3,1,2]}>>)",
         R"(T<4x2x2x4xf32, #B<{spt=[2,1,1,2], tpw=[2,1,1,2], wpc=[2,2,1,1], ord=[0,3,1,2]}>>)"},

        {R"(T<2x4x2x4xf32, #B<{spt=[1,2,2,1], tpw=[1,2,1,2], wpc=[1,2,2,1], ord=[2,1,0,3]}>>)",
         R"(T<4x2x2x4xf32>)"},

        {R"(T<1x2x2x4xf32, #B<{spt=[1,32,4,4], tpw=[4,4,16,16], wpc=[8,8,8,1], ord=[0,1,2,3]}>>)",
         R"(T<2x2x4x1xf32>)"},

        {R"(T<2x2x2x2xf32, #B<{spt=[2,2,2,2], tpw=[1,1,1,1], wpc=[1,1,1,1], ord=[1,0,3,2]}>>)",
         R"(T<4x4xf32>)"},

        {R"(T<16x8xf32, #B<{spt=[1,2], tpw=[2,4], wpc=[2,1], ord=[1,0]}>>)",
         R"(T<128xf32>)"},

        {R"(T<16x1x8xf32, #B<{spt=[8,1,1], tpw=[2,1,1], wpc=[1,1,8], ord=[2,1,0]}>>)",
         R"(T<128x1xf32>)"},

        {R"(T<16x1x8xf32, #B<{spt=[1,1,8], tpw=[2,1,1], wpc=[8,1,1], ord=[2,1,0]}>>)",
         R"(T<128x1xf32>)"},

        {R"(T<32x32xf32, #B<{spt=[1,2], tpw=[1,8], wpc=[1,1], ord=[1,0]}>>)",
         R"(T<1024xf32>)"},

        {R"(T<4x4xf32, #B<{spt=[1,1], tpw=[2,4], wpc=[2,1], ord=[0,1]}>>)",
         R"(T<16xf32>)"},

        {R"(T<32xf32,   #B<{spt=[2],   tpw=[32],   wpc=[2],   ord=[0]}>>)",
         R"(T<16x2xf32, #B<{spt=[1,2], tpw=[32,1], wpc=[2,1], ord=[1,0]}>>)"},

        {R"(T<2x1x2xf32, #B<{spt=[2,1,1], tpw=[2,1,2], wpc=[4,1,8], ord=[2,1,0]}>>)",
         R"(T<2x2xf32, #ttg.slice<{dim = 1, parent = #B<{spt=[2,1,1], tpw=[2,1,2], wpc=[4,1,8], ord=[2,1,0]}>}>>)"},

        {R"(T<2xi32, #B<{spt=[1], tpw=[32], wpc=[4], ord=[0], CGALayout=[[1],[0]]}>>)",
         "T<2x1xi32>"},
    })));

class Fp4ToFpOpTest : public ::testing::Test {
public:
  Fp4ToFpOpTest() { ctx.getOrLoadDialect<TritonGPUDialect>(); }

protected:
  MLIRContext ctx;
};

TEST_F(Fp4ToFpOpTest, Fp4ToFpOpLayoutPropagation) {
  SmallVector<SmallVector<int64_t>> shapes = {{64, 128}, {256, 1024}};
  auto distributedEncodings = createDistributedEncodings(ctx);
  auto *inferLayout =
      ctx.getOrLoadDialect<TritonGPUDialect>()
          ->getRegisteredInterface<DialectInferLayoutInterface>();

  for (auto enc : distributedEncodings) {
    for (auto shape : shapes) {
      if (auto sliceEncoding = dyn_cast<triton::gpu::SliceEncodingAttr>(enc)) {
        shape.erase(shape.begin() + sliceEncoding.getDim());
      }
      auto rank = shape.size();
      auto axis = rank - 1;
      // Test that we can do a round trip from src to dst encoding and back.
      Attribute dstEnc;
      LogicalResult result = inferLayout->inferFp4ToFpOpEncoding(
          shape, axis, enc, dstEnc, /*fwdInference=*/true, std::nullopt);
      EXPECT_TRUE(succeeded(result));
      Attribute newSrcEnc;
      auto newShape = shape;
      newShape[axis] *= 2;
      result = inferLayout->inferFp4ToFpOpEncoding(
          newShape, axis, dstEnc, newSrcEnc, /*fwdInference=*/false,
          std::nullopt);
      EXPECT_TRUE(succeeded(result));
      // Structural equality.
      EXPECT_EQ(toLinearLayout(shape, newSrcEnc), toLinearLayout(shape, enc));
      // We'll have equality iff dstEnc is a legacy encoding.
      if (!isa<LinearEncodingAttr>(dstEnc)) {
        EXPECT_EQ(newSrcEnc, enc);
      }
    }
  }
}

class ShapePerCTATest : public ::testing::Test {
public:
  ShapePerCTATest() { ctx.getOrLoadDialect<TritonGPUDialect>(); }

protected:
  MLIRContext ctx;
};

TEST_F(ShapePerCTATest, ShapePerCTA) {
  // Equal length
  SmallVector<unsigned> CTASplitNum = {2, 4};
  SmallVector<int64_t> shape = {64, 128};
  auto shapePerCTA = getShapePerCTA(CTASplitNum, shape);
  auto expectedShapePerCTA = SmallVector<int64_t>{32, 32};
  EXPECT_EQ(shapePerCTA.size(), shape.size());
  EXPECT_EQ(shapePerCTA, expectedShapePerCTA);

  // rank(shape) < rank(CTASplitNum)
  CTASplitNum = {2, 4, 8};
  shapePerCTA = getShapePerCTA(CTASplitNum, shape);
  expectedShapePerCTA = SmallVector<int64_t>{16, 16};
  EXPECT_EQ(shapePerCTA.size(), shape.size());
  EXPECT_EQ(shapePerCTA, expectedShapePerCTA);

  // rank(shape) > rank(CTASplitNum)
  CTASplitNum = {2};
  shapePerCTA = getShapePerCTA(CTASplitNum, shape);
  expectedShapePerCTA = SmallVector<int64_t>{64, 64};
  EXPECT_EQ(shapePerCTA.size(), shape.size());
  EXPECT_EQ(shapePerCTA, expectedShapePerCTA);
}

TEST_F(ShapePerCTATest, CTASplitNumUsesTensorShape) {
  auto cga = CGAEncodingAttr::fromSplitParams(&ctx, {2, 1}, {2, 1}, {0, 1});
  auto blocked =
      BlockedEncodingAttr::get(&ctx, {1, 1}, {4, 8}, {1, 4}, {1, 0}, cga);
  auto linear = toLinearEncoding(blocked, {4, 16});
  for (auto encoding : SmallVector<Attribute>{blocked, linear}) {
    EXPECT_EQ(getCTASplitNum(encoding, {1, 16}), (SmallVector<unsigned>{1, 1}));
    EXPECT_EQ(getCTASplitNum(encoding, {4, 16}), (SmallVector<unsigned>{2, 1}));
  }
  EXPECT_EQ(getCTASplitNum(linear, {2, 16}), (SmallVector<unsigned>{1, 1}));
  EXPECT_EQ(getShapePerCTA(linear, {2, 16}), (SmallVector<int64_t>{1, 16}));
  auto nvmma = NVMMASharedEncodingAttr::get(&ctx, 128, false, 32, false, cga);
  EXPECT_EQ(getShapePerCTA(nvmma, {1, 32}), (SmallVector<int64_t>{1, 32}));
}

class JoinOpTest : public ::testing::Test {
public:
  JoinOpTest() { ctx.getOrLoadDialect<TritonGPUDialect>(); }

protected:
  MLIRContext ctx;
};

TEST_F(JoinOpTest, JoinOpLayoutPropagation) {
  SmallVector<SmallVector<int64_t>> shapes = {{64, 128}, {256, 1024}};
  auto distributedEncodings = createDistributedEncodings(ctx);
  auto *inferLayout =
      ctx.getOrLoadDialect<TritonGPUDialect>()
          ->getRegisteredInterface<DialectInferLayoutInterface>();

  for (auto enc : distributedEncodings) {
    for (auto shape : shapes) {
      if (auto sliceEncoding = dyn_cast<triton::gpu::SliceEncodingAttr>(enc)) {
        shape.erase(shape.begin() + sliceEncoding.getDim());
      }
      auto rank = shape.size();
      // Join only supports Linear or Blocked
      auto linear = LinearEncodingAttr::get(&ctx, toLinearLayout(shape, enc));
      // Test that we can do a round trip from src to dst encoding and back.
      Attribute dstEnc;
      LogicalResult result = inferLayout->inferDefaultJoinOpEncoding(
          linear, dstEnc, shape, std::nullopt);
      EXPECT_TRUE(succeeded(result));
      Attribute newSrcEnc;
      auto newShape = shape;
      newShape.push_back(2);
      result = inferLayout->inferSplitOpEncoding(dstEnc, newSrcEnc, newShape,
                                                 std::nullopt);
      EXPECT_TRUE(succeeded(result));
      // Structural equality.
      EXPECT_EQ(toLinearLayout(shape, newSrcEnc), toLinearLayout(shape, enc));
      // We'll have equality iff dstEnc is a legacy encoding.
      if (!isa<LinearEncodingAttr>(dstEnc)) {
        EXPECT_EQ(newSrcEnc, enc);
      }

      // We test against this decomposition:
      // newShape = shape
      // newShape[axis] *= 2
      // rank = len(shape)
      // transShape = list(range(rank))
      // transShape.insert(axis + 1, rank)
      // join(enc, enc).trans(transShape).reshape(newShape)
      auto axis = rank - 1;
      auto transPerm = llvm::to_vector(llvm::seq<int32_t>(0, rank));
      transPerm.insert(transPerm.begin() + axis + 1, rank);
      Attribute joinedEnc;
      result = inferLayout->inferDefaultJoinOpEncoding(enc, joinedEnc, shape,
                                                       std::nullopt);
      auto joinShape = shape;
      joinShape.push_back(2);
      assert(succeeded(result));
      Attribute transEnc;
      result = inferLayout->inferTransOpEncoding(
          joinedEnc, joinShape, transPerm, transEnc, /*loc=*/{});
      assert(succeeded(result));
      SmallVector<int64_t> transShape;
      for (auto i : transPerm) {
        transShape.push_back(joinShape[i]);
      }
      Attribute reshapedEnc;
      result = inferLayout->inferReshapeOpEncoding(
          transShape, transEnc, newShape, reshapedEnc, std::nullopt);
      assert(succeeded(result));
      // The layouts should be structurally the same
      // but reshapeEnc will likely be a LinearEncodingAttr
      EXPECT_EQ(toLinearLayout(newShape, reshapedEnc),
                toLinearLayout(newShape, dstEnc));
    }
  }
}

class LinearEncodingTest : public ::testing::Test {
public:
  LinearEncodingTest() { ctx.getOrLoadDialect<TritonGPUDialect>(); }

protected:
  MLIRContext ctx;
};

TEST_F(LinearEncodingTest, MaybeLinearToCGAEncodingAttr) {
  auto s = [&](StringRef name) { return StringAttr::get(&ctx, name); };
  auto dim0 = s("dim0"), dim1 = s("dim1");
  LinearLayout cga({{s("block"), {{1, 0}, {0, 1}}}}, {dim0, dim1});
  LinearLayout cta({{s("offset"), {{1, 0}, {2, 0}, {1, 1}, {0, 2}}}},
                   {dim0, dim1});
  auto result = maybeLinearToCGAEncodingAttr(cta * cga);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->getLinearLayout(), cga);
}

TEST_F(LinearEncodingTest, MaybeLinearToCGAEncodingAttrRejectsInvalidFactors) {
  auto s = [&](StringRef name) { return StringAttr::get(&ctx, name); };
  // A block bit lies below a register bit, so no CTA * CGA factorization
  // exists.
  LinearLayout interleaved({{s("register"), {{1}, {4}}}, {s("block"), {{2}}}},
                           {s("dim0")});
  EXPECT_TRUE(failed(maybeLinearToCGAEncodingAttr(interleaved)));

  // A block basis overlaps the intra-CTA bits, so division fails.
  LinearLayout overlapping({{s("offset"), {{1}}}, {s("block"), {{3}}}},
                           {s("dim0")});
  EXPECT_TRUE(failed(maybeLinearToCGAEncodingAttr(overlapping)));

  // Division succeeds, but the quotient is not a valid CGA encoding.
  LinearLayout swizzled({{s("offset"), {{1}}}, {s("block"), {{6}, {4}}}},
                        {s("dim0")});
  EXPECT_TRUE(failed(maybeLinearToCGAEncodingAttr(swizzled)));
}

TEST_F(LinearEncodingTest, MaybeLinearToCGAEncodingAttrPreservesBroadcastBits) {
  auto s = [&](StringRef name) { return StringAttr::get(&ctx, name); };
  LinearLayout layout(
      {{s("register"), {{1}, {2}, {4}}}, {s("block"), {{0}, {8}, {0}, {16}}}},
      {s("dim0")});
  auto result = maybeLinearToCGAEncodingAttr(layout);
  ASSERT_TRUE(succeeded(result));
  LinearLayout expected({{s("block"), {{0}, {1}, {0}, {2}}}}, {s("dim0")});
  EXPECT_EQ(result->getLinearLayout(), expected);
}

TEST_F(LinearEncodingTest, DistributedEncodingToLinearEncoding) {
  // Define a tensor shape
  auto rank = 2;
  SmallVector<SmallVector<int64_t>> shapes = {{64, 128}, {256, 1024}};
  std::vector<DistributedEncodingTrait> distributedEncodings =
      createDistributedEncodings(ctx);

  auto n = distributedEncodings.size();
  for (auto i = 0; i < n; ++i) {
    if (auto blocked = dyn_cast<triton::gpu::BlockedEncodingAttr>(
            distributedEncodings[i])) {
      for (unsigned opIdx = 0; opIdx < 2; ++opIdx) {
        distributedEncodings.push_back(
            triton::gpu::DotOperandEncodingAttr::get(&ctx, opIdx, blocked, 0));
      }
    }
  }

  auto is_dot_op_with_block_parent = [](Attribute layout) {
    auto dot_layout = dyn_cast<triton::gpu::DotOperandEncodingAttr>(layout);
    return dot_layout &&
           isa<triton::gpu::BlockedEncodingAttr>(dot_layout.getParent());
  };

  for (const auto &distributedEncoding : distributedEncodings) {
    for (auto shape : shapes) {
      if (auto sliceEncoding =
              dyn_cast<triton::gpu::SliceEncodingAttr>(distributedEncoding)) {
        shape.erase(shape.begin() + sliceEncoding.getDim());
      }

      // Create LinearEncodingAttr from the LinearLayout
      auto linearLayout = distributedEncoding.toLinearLayout(shape);
      auto linearEncoding =
          triton::gpu::LinearEncodingAttr::get(&ctx, linearLayout);

      // Test that the canonical form of the LinearLayout is indeed canonical
      // by expanding it to the original shape
      auto expandedLL = linearEncoding.toLinearLayout(shape);
      ASSERT_EQ(linearLayout, expandedLL);

      // Test that methods of DistributedEncoding return the same values
      ASSERT_EQ(distributedEncoding.getTotalElemsPerThread(shape),
                linearEncoding.getTotalElemsPerThread(shape));
      ASSERT_EQ(distributedEncoding.getElemsPerThread(shape),
                linearEncoding.getElemsPerThread(shape));
      if (!is_dot_op_with_block_parent(distributedEncoding)) {
        ASSERT_EQ(distributedEncoding.getRepOrder(),
                  linearEncoding.getRepOrder());
      }

      // block level
      // SliceEncoding is not well-defined for CGAs
      if (!isa<triton::gpu::SliceEncodingAttr>(distributedEncoding)) {
        auto baseEncoding = cast<LayoutEncodingTrait>(distributedEncoding);
        auto baseCGALayout = baseEncoding.getCGALayout();
        auto linearCGALayout = linearEncoding.getCGALayout();
        ASSERT_EQ(baseCGALayout.getCTASplitNum(),
                  linearCGALayout.getCTASplitNum());
        ASSERT_EQ(baseCGALayout.getCTAsPerCGA(),
                  linearCGALayout.getCTAsPerCGA());
        // If we are not using CGAs, the order is meaningless
        auto useCGA =
            baseCGALayout.getCTAsPerCGA() != SmallVector<unsigned>(rank, 1);
        if (useCGA && !is_dot_op_with_block_parent(distributedEncoding)) {
          ASSERT_EQ(baseCGALayout.getCTAOrder(), linearCGALayout.getCTAOrder());
        }
      }
    }
  }
}

// Evaluates the integer ops applyLinearLayout emits; block argument i is
// args[i].
static uint32_t evalLowered(Value v, ArrayRef<uint32_t> args) {
  if (auto arg = dyn_cast<BlockArgument>(v))
    return args[arg.getArgNumber()];
  Operation *op = v.getDefiningOp();
  if (auto constant = dyn_cast<LLVM::ConstantOp>(op))
    return cast<IntegerAttr>(constant.getValue()).getInt();
  if (auto select = dyn_cast<LLVM::SelectOp>(op))
    return evalLowered(select.getCondition(), args)
               ? evalLowered(select.getTrueValue(), args)
               : evalLowered(select.getFalseValue(), args);
  uint32_t x = evalLowered(op->getOperand(0), args);
  uint32_t y = evalLowered(op->getOperand(1), args);
  return llvm::TypeSwitch<Operation *, uint32_t>(op)
      .Case([&](LLVM::ICmpOp cmp) {
        EXPECT_EQ(cmp.getPredicate(), LLVM::ICmpPredicate::eq);
        return uint32_t(x == y);
      })
      .Case([&](LLVM::AndOp) { return x & y; })
      .Case([&](LLVM::OrOp) { return x | y; })
      .Case([&](LLVM::XOrOp) { return x ^ y; })
      .Case([&](LLVM::ShlOp) { return x << y; })
      .Case([&](LLVM::LShrOp) { return x >> y; })
      .Case([&](LLVM::UDivOp) { return x / y; })
      .Case([&](LLVM::URemOp) { return x % y; })
      .Case([&](LLVM::AddOp) { return x + y; })
      .Case([&](LLVM::MulOp) { return x * y; })
      .Default([&](Operation *) {
        ADD_FAILURE() << "unexpected " << op->getName().getStringRef().str();
        return 0u;
      });
}

// The lowered apply() matches the host apply() on every input. In the
// mixed-radix layout dim0 = 12 and the radix-3 digit adds 2 to the odd part, so
// the sum wraps; the radix-2 control takes the shift-concatenated path.
TEST_F(LinearEncodingTest, LoweredApplyMatchesHostOnMixedRadix) {
  ctx.getOrLoadDialect<LLVM::LLVMDialect>();
  auto s = [&](StringRef name) { return StringAttr::get(&ctx, name); };
  auto reg = s("register"), lane = s("lane");
  LinearLayout::BasesT bases;
  bases[reg] = {{0, 0}, {1, 0}};
  bases[lane] = {{2, 0}, {0, 1}};
  LinearLayout::RadicesT radices;
  radices[reg] = {3, 2};
  radices[lane] = {2, 2};
  SmallVector<std::pair<StringAttr, int32_t>> outDims = {{s("dim0"), 4},
                                                         {s("dim1"), 2}};
  LinearLayout mixed(bases, radices, outDims, /*requireSurjective=*/true);
  LinearLayout radix2(bases, outDims, /*requireSurjective=*/true);
  bases[reg][0] = {8, 0};
  outDims[0].second = 12;
  LinearLayout mixedRadix(bases, radices, outDims, /*requireSurjective=*/true);
  Location loc = UnknownLoc::get(&ctx);
  Type i32 = IntegerType::get(&ctx, 32);
  for (const LinearLayout &layout : {mixed, mixedRadix, radix2}) {
    OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
    IRRewriter rewriter(&ctx);
    rewriter.setInsertionPointToStart(module->getBody());
    auto fn = LLVM::LLVMFuncOp::create(
        rewriter, loc, "apply", LLVM::LLVMFunctionType::get(i32, {i32, i32}));
    Block *entry = fn.addEntryBlock(rewriter);
    rewriter.setInsertionPointToStart(entry);
    auto lowered = applyLinearLayout(
        loc, rewriter, layout,
        {{reg, entry->getArgument(0)}, {lane, entry->getArgument(1)}});
    for (uint32_t r = 0; r < layout.getInDimSize(reg); ++r) {
      for (uint32_t l = 0; l < 4; ++l) {
        auto expected = layout.apply({{reg, r}, {lane, l}});
        for (auto [got, want] : llvm::zip_equal(lowered, expected))
          EXPECT_EQ(evalLowered(got.second, {r, l}), want.second)
              << "register " << r << " lane " << l << layout;
      }
    }
  }
}

// The padding table P(off) = off + 4 * (off / 64) is affine in its digits,
// so it lowers to one mul per table digit next to the binary digits' selects.
TEST_F(LinearEncodingTest, LoweredApplyAddsAffineTable) {
  ctx.getOrLoadDialect<LLVM::LLVMDialect>();
  auto off = StringAttr::get(&ctx, "offset");
  LinearLayout::BasesT bases;
  LinearLayout::RadicesT radices;
  llvm::MapVector<StringAttr, SmallVector<std::pair<StringAttr, int32_t>>>
      digits;
  llvm::MapVector<StringAttr, std::vector<int32_t>> offsets;
  for (int32_t i = 0; i < 13; ++i) {
    bases[off].push_back({i < 6 ? 1 << i : 0});
    radices[off].push_back(2);
    if (i >= 6)
      digits[off].push_back({off, i});
  }
  for (int32_t hi = 0; hi < 128; ++hi)
    offsets[off].push_back(68 * hi);
  LinearLayout padded(bases, radices, {{off, 8704}}, digits, offsets,
                      /*requireSurjective=*/false);
  Location loc = UnknownLoc::get(&ctx);
  Type i32 = IntegerType::get(&ctx, 32);
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  IRRewriter rewriter(&ctx);
  rewriter.setInsertionPointToStart(module->getBody());
  auto fn = LLVM::LLVMFuncOp::create(rewriter, loc, "apply",
                                     LLVM::LLVMFunctionType::get(i32, {i32}));
  Block *entry = fn.addEntryBlock(rewriter);
  rewriter.setInsertionPointToStart(entry);
  auto lowered =
      applyLinearLayout(loc, rewriter, padded, {{off, entry->getArgument(0)}});
  for (uint32_t x = 0; x < 8192; ++x)
    EXPECT_EQ(evalLowered(lowered[0].second, {x}), x + 4 * (x / 64));
  int32_t selects = 0, muls = 0;
  fn.walk([&](Operation *op) {
    selects += isa<LLVM::SelectOp>(op);
    muls += isa<LLVM::MulOp>(op);
  });
  EXPECT_EQ(selects, 6);
  EXPECT_EQ(muls, 7);
}

// Register counts multiply digit radices, and a run ends at the odd digit.
TEST_F(LinearEncodingTest, MixedRadixCountsUseRadices) {
  auto s = [&](StringRef name) { return StringAttr::get(&ctx, name); };
  LinearLayout::BasesT bases;
  bases[s("register")] = {{1, 0}, {2, 0}};
  bases[s("lane")] = {{0, 1}, {0, 2}, {0, 4}, {0, 8}, {0, 16}};
  bases[s("warp")] = {{0, 32}};
  bases[s("block")] = {};
  LinearLayout::RadicesT radices;
  radices[s("register")] = {2, 3};
  radices[s("lane")] = {2, 2, 2, 2, 2};
  radices[s("warp")] = {2};
  radices[s("block")] = {};
  LinearLayout layout(bases, radices, {{s("dim0"), 6}, {s("dim1"), 64}},
                      /*requireSurjective=*/true);
  auto linear = LinearEncodingAttr::get(&ctx, layout);
  EXPECT_EQ(linear.getContigPerThread(), SmallVector<unsigned>({2, 1}));
  // The interface getSizePerThread() asserts in getCGALayout on a mixed-radix
  // layout.
  EXPECT_EQ(LinearEncodingTrait::getSizePerThread(layout, {1, 1}),
            SmallVector<unsigned>({6, 1}));
  auto pow2 = LinearLayout::identity1D(4, s("register"), s("dim0")) *
              LinearLayout::identity1D(32, s("lane"), s("dim1")) *
              LinearLayout::identity1D(2, s("warp"), s("dim0"));
  EXPECT_EQ(LinearEncodingTrait::getSizePerThread(pow2, {1, 1}),
            SmallVector<unsigned>({4, 1}));
}

// A 3x32 -> 96 reshape keeps every register only as the regrouped source.
TEST_F(LinearEncodingTest, NpotReshapeKeepsRegisters) {
  auto S = [&](StringRef name) { return StringAttr::get(&ctx, name); };
  auto withWarpBlock = [&](LinearLayout ll) {
    return ll * LinearLayout::identity1D(1, S("warp"), S("dim0")) *
           LinearLayout::identity1D(1, S("block"), S("dim0"));
  };
  auto linear = [&](LinearLayout ll) {
    return LinearEncodingAttr::get(&ctx, withWarpBlock(std::move(ll)));
  };
  auto flatLayout = [&](std::vector<std::vector<int32_t>> regBases,
                        std::vector<int32_t> regRadices,
                        std::vector<std::vector<int32_t>> laneBases) {
    int32_t size = 32;
    for (int32_t radix : regRadices)
      size *= radix;
    LinearLayout::BasesT bases;
    bases[S("register")] = std::move(regBases);
    bases[S("lane")] = std::move(laneBases);
    LinearLayout::RadicesT radices;
    radices[S("register")] = std::move(regRadices);
    radices[S("lane")] = {2, 2, 2, 2, 2};
    return linear(LinearLayout(std::move(bases), std::move(radices),
                               {{S("dim0"), size}},
                               /*requireSurjective=*/true));
  };
  auto *inferLayout =
      ctx.getOrLoadDialect<TritonGPUDialect>()
          ->getRegisteredInterface<DialectInferLayoutInterface>();
  Attribute src = linear(exactIdentity1D(3, S("register"), S("dim0")) *
                         LinearLayout::identity1D(32, S("lane"), S("dim1")));
  Attribute inferred;
  ASSERT_TRUE(succeeded(inferLayout->inferReshapeOpEncoding(
      {3, 32}, src, {96}, inferred, std::nullopt)));
  Attribute flat = flatLayout({{32}}, {3}, {{1}, {2}, {4}, {8}, {16}});
  EXPECT_EQ(inferred, flat);
  EXPECT_FALSE(isExpensiveView({3, 32}, src, {96}, flat));
  // Same counts and masks, lanes swapped: cheap for pow2, not for NPOT.
  Attribute swapped = flatLayout({{32}}, {3}, {{2}, {1}, {4}, {8}, {16}});
  EXPECT_TRUE(isExpensiveView({3, 32}, src, {96}, swapped));
  Attribute pow2 =
      linear(LinearLayout::identity1D(4, S("register"), S("dim0")) *
             LinearLayout::identity1D(32, S("lane"), S("dim1")));
  EXPECT_FALSE(isExpensiveView(
      {4, 32}, pow2, {128},
      flatLayout({{32}, {64}}, {2, 2}, {{2}, {1}, {4}, {8}, {16}})));
  // A regroup wins over a given result; 3x32 -> 32x3 has none, so a given
  // result is kept and inference without one fails.
  Attribute given = swapped;
  ASSERT_TRUE(succeeded(inferLayout->inferReshapeOpEncoding(
      {3, 32}, src, {96}, given, std::nullopt)));
  EXPECT_EQ(given, flat);
  LinearLayout::BasesT bases;
  bases[S("register")] = {{0, 1}};
  bases[S("lane")] = {{1, 0}, {2, 0}, {4, 0}, {8, 0}, {16, 0}};
  LinearLayout::RadicesT radices;
  radices[S("register")] = {3};
  radices[S("lane")] = {2, 2, 2, 2, 2};
  Attribute moved = linear(LinearLayout(std::move(bases), std::move(radices),
                                        {{S("dim0"), 32}, {S("dim1"), 3}},
                                        /*requireSurjective=*/true));
  given = moved;
  ASSERT_TRUE(succeeded(inferLayout->inferReshapeOpEncoding(
      {3, 32}, src, {32, 3}, given, std::nullopt)));
  EXPECT_EQ(given, moved);
  std::string error;
  ScopedDiagnosticHandler handler(
      &ctx, [&](Diagnostic &diag) { error = diag.str(); });
  Attribute none;
  EXPECT_TRUE(failed(inferLayout->inferReshapeOpEncoding(
      {3, 32}, src, {32, 3}, none, UnknownLoc::get(&ctx))));
  EXPECT_EQ(error, "inferring a result layout for an NPOT reshape that "
                   "moves elements between threads is not yet supported");
}

// Each NPOT dim, in dim order, adds one odd register digit to the blocked
// default of the power-of-two parts.
TEST_F(LinearEncodingTest, MixedRadixEncoding) {
  auto S = [&](StringRef name) { return StringAttr::get(&ctx, name); };
  ScopedAllowNpot npot;
  auto mixedRadix = getMixedRadixEncoding(&ctx, {3, 96}, /*numWarps=*/4,
                                          /*threadsPerWarp=*/32, /*numCTAs=*/1);
  ASSERT_TRUE(succeeded(mixedRadix));
  LinearLayout::BasesT bases;
  bases[S("register")] = {{1, 0}, {0, 32}};
  bases[S("lane")] = {{0, 1}, {0, 2}, {0, 4}, {0, 8}, {0, 16}};
  bases[S("warp")] = {{0, 0}, {0, 0}};
  bases[S("block")] = {};
  LinearLayout::RadicesT radices;
  radices[S("register")] = {3, 3};
  radices[S("lane")] = {2, 2, 2, 2, 2};
  radices[S("warp")] = {2, 2};
  radices[S("block")] = {};
  EXPECT_EQ(mixedRadix->getLinearLayout(),
            LinearLayout(bases, radices, {{S("dim0"), 3}, {S("dim1"), 96}},
                         /*requireSurjective=*/false));
  // Control: a power-of-two shape keeps the blocked default.
  EXPECT_TRUE(failed(getMixedRadixEncoding(&ctx, {4, 32}, 4, 32, 1)));
  // The verifier rejects a mixed-radix layout across CTAs.
  EXPECT_TRUE(failed(getMixedRadixEncoding(&ctx, {3, 96}, 4, 32, 2)));
  ScopedAllowNpot unset(nullptr);
  EXPECT_TRUE(failed(getMixedRadixEncoding(&ctx, {3, 96}, 4, 32, 1)));
}

// The pad pass compares the widest vector first: `request` is the padded
// side's f32 vector, kept only if the mixed-radix layout needs no more
// registers. On a tie it compares the total in-dim size (registers x lanes x
// warps) of both sides.
TEST_F(LinearEncodingTest, MixedRadixTotalInDimSize) {
  ScopedAllowNpot npot;
  struct Case {
    SmallVector<int64_t> shape;
    int numWarps;
    unsigned request, vector;
    int32_t exact, padded;
  };
  for (const Case &c :
       {Case{{384}, 1, 4, 4, 384, 512}, Case{{96}, 1, 4, 1, 96, 128}}) {
    auto pow2 = llvm::map_to_vector(c.shape, [](int64_t size) {
      return static_cast<int64_t>(llvm::PowerOf2Ceil(size));
    });
    unsigned vector =
        getMixedRadixVector(&ctx, c.shape, c.request, {}, c.numWarps, 32);
    EXPECT_EQ(vector, c.vector);
    auto mixedRadix =
        getMixedRadixEncoding(&ctx, c.shape, c.numWarps, 32, 1, vector);
    ASSERT_TRUE(succeeded(mixedRadix));
    EXPECT_EQ(mixedRadix->getLinearLayout().getTotalInDimSize(), c.exact);
    EXPECT_EQ(getDefaultBlockedEncoding(&ctx, pow2, c.numWarps, 32, 1)
                  .toLinearLayout(pow2)
                  .getTotalInDimSize(),
              c.padded);
  }
}
} // namespace
} // namespace mlir::triton::gpu

int main(int argc, char *argv[]) {
  llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
