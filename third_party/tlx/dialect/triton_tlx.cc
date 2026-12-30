#include "IR/Dialect.h"
#include "Transforms/Passes.h"
#include "amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "ir.h" // TritonOpBuilder
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Pass/PassManager.h"
#include "nvidia/include/Dialect/NVGPU/IR/Dialect.h"
#include "passes.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "tlx/dialect/include/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "triton/Tools/PluginUtils.h"
#include "llvm/Support/Casting.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace py = nanobind;

using namespace mlir;
namespace tt = triton;
namespace ttg = triton::gpu;
namespace ttng = triton::nvidia_gpu;
namespace tlx = triton::tlx;
namespace amdgpu = triton::amdgpu;
namespace ttag = triton::amdgpu;

static tlx::RequireLayoutOp
createPinnedRegisterLayoutBoundary(TritonOpBuilder &builder, Value src,
                                   Attribute encoding) {
  auto srcType = cast<RankedTensorType>(src.getType());
  Attribute physicalEncoding = tlx::getEffectiveEncoding(encoding);
  auto pinnedType = srcType.cloneWithEncoding(
      tlx::wrapNoVerifyLayout(tlx::wrapUserLayout(physicalEncoding)));
  return builder.create<tlx::RequireLayoutOp>(pinnedType, src);
}

// Producers that already have a concrete register encoding can materialize the
// durable TTG boundary immediately. Verification stays deferred through helper
// inlining until the TLX placeholder resolver removes the layout wrapper.
static ttg::RequireLayoutOp
createPinnedProducerLayoutBoundary(TritonOpBuilder &builder, Value src,
                                   Attribute encoding) {
  auto srcType = cast<RankedTensorType>(src.getType());
  auto pinnedType = srcType.cloneWithEncoding(
      tlx::wrapNoVerifyLayout(tlx::getEffectiveEncoding(encoding)));
  return builder.create<ttg::RequireLayoutOp>(pinnedType, src);
}

// Element type of a CLC (Cluster Launch Control) response buffer. A CLC
// response is a 16-byte opaque hardware object, so each stage is stored as one
// `ui128`. Single source of truth: both `create_alloc_clc_responses` and the
// `get_clc_response_element_ty` binding used by `tlx.clc_response_type.to_ir()`
// go through here so the allocation and the frontend type can never diverge.
static mlir::Type getCLCResponseElementType(mlir::OpBuilder &builder) {
  return builder.getIntegerType(128, /*signed=*/false);
}

// Construct a CGAEncodingAttr from legacy (CTAsPerCGA, CTASplitNum, CTAOrder)
// params. The single-CTA case must go through get1CTALayout: feeding all-1
// params to CGAEncodingAttr::fromSplitParams builds a layout whose out-dims
// don't survive transposeOuts, tripping a fatal LinearLayout assert.
static ttg::CGAEncodingAttr makeCGALayout(mlir::MLIRContext *ctx,
                                          llvm::ArrayRef<unsigned> CTAsPerCGA,
                                          llvm::ArrayRef<unsigned> CTASplitNum,
                                          llvm::ArrayRef<unsigned> CTAOrder) {
  unsigned rank = CTAsPerCGA.size();
  bool isSingleCTA =
      llvm::all_of(CTAsPerCGA, [](unsigned c) { return c == 1; });
  if (isSingleCTA)
    return ttg::CGAEncodingAttr::get1CTALayout(ctx, rank);
  return ttg::CGAEncodingAttr::fromSplitParams(ctx, CTAsPerCGA, CTASplitNum,
                                               CTAOrder);
}

// Construct a CGA layout from Gluon's explicit block bases.  AMD MFMA layouts
// carry this linear component even for a single CTA; dropping it silently
// changes the ownership contract when a caller supplies a multi-CTA layout.
static ttg::CGAEncodingAttr
makeCGALayoutFromBases(mlir::MLIRContext *ctx,
                       const std::vector<std::vector<int32_t>> &cgaBases,
                       unsigned rank) {
  if (cgaBases.empty())
    return ttg::CGAEncodingAttr::get1CTALayout(ctx, rank);
  for (const auto &basis : cgaBases)
    if (basis.size() != rank)
      throw std::runtime_error(
          "make_amd_mfma_encoding_attr: cga layout basis rank mismatch");
  auto kBlock = mlir::StringAttr::get(ctx, "block");
  tt::LinearLayout::BasesT bases;
  bases[kBlock] = cgaBases;
  auto outDims = tt::standardOutDimNames(ctx, rank);
  return ttg::CGAEncodingAttr::get(ctx,
                                   tt::LinearLayout(std::move(bases), outDims));
}

// Memdesc view ops must infer their result from the concrete shared layout,
// not from a TLX wrapper carrying the user pin. Bridge the source to that
// concrete encoding while retaining the pin on the allocation itself.
static Value materializeConcreteMemDesc(TritonOpBuilder &builder, Value value) {
  auto type = cast<ttg::MemDescType>(value.getType());
  Attribute encoding = type.getEncoding();
  Attribute concrete = tlx::getEffectiveEncoding(encoding);
  if (concrete == encoding)
    return value;

  auto concreteType = ttg::MemDescType::get(
      type.getShape(), type.getElementType(), concrete, type.getMemorySpace(),
      type.getMutableMemory(), type.getAllocShape());
  return builder.create<tlx::RequireLayoutOp>(concreteType, value);
}

void init_triton_tlx_ir(py::module_ &m) {
  // Borrow the registered builder type; a static binding would retain
  // ir.builder past interpreter shutdown (see test_bindings).
  auto builder_cls =
      py::borrow<py::class_<TritonOpBuilder>>(py::type<TritonOpBuilder>());
  builder_cls
      .def(
          "create_memdesc_subview",
          [](TritonOpBuilder &self, Value localAlloc,
             Value bufferIdx) -> mlir::Value {
            auto localAllocType = cast<ttg::MemDescType>(localAlloc.getType());
            auto localAllocShape = localAllocType.getShape();
            Type memDescType;
            if (localAllocShape.size() == 1) {
              memDescType = ttg::MemDescType::get(
                  {1}, localAllocType.getElementType(),
                  localAllocType.getEncoding(), localAllocType.getMemorySpace(),
                  /*mutableMemory=*/localAllocType.getMutableMemory());
            } else {
              memDescType = ttg::MemDescType::get(
                  localAllocShape.drop_front(), localAllocType.getElementType(),
                  localAllocType.getEncoding(), localAllocType.getMemorySpace(),
                  /*mutableMemory=*/localAllocType.getMutableMemory());
            }
            return self.create<ttg::MemDescIndexOp>(memDescType, localAlloc,
                                                    bufferIdx);
          })
      .def("create_memdesc_subslice",
           [](TritonOpBuilder &self, Value localAlloc,
              std::vector<int32_t> offsets,
              std::vector<int64_t> newShape) -> mlir::Value {
             localAlloc = materializeConcreteMemDesc(self, localAlloc);
             auto localAllocType = cast<ttg::MemDescType>(localAlloc.getType());
             auto localAllocShape = localAllocType.getShape();
             assert(localAllocShape.size() == offsets.size() &&
                    "shape mismatch");
             assert(localAllocShape.size() == newShape.size() &&
                    "shape mismatch");
             Type memDescType;
             memDescType = ttg::MemDescType::get(
                 newShape, localAllocType.getElementType(),
                 localAllocType.getEncoding(), localAllocType.getMemorySpace(),
                 /*mutableMemory=*/localAllocType.getMutableMemory(),
                 localAllocShape);

             return self.create<ttg::MemDescSubsliceOp>(memDescType, localAlloc,
                                                        offsets);
           })
      .def("create_memdesc_dynamic_subslice",
           [](TritonOpBuilder &self, Value localAlloc,
              std::vector<Value> offsets,
              std::vector<int64_t> newShape) -> mlir::Value {
             auto localAllocType = cast<ttg::MemDescType>(localAlloc.getType());
             auto localAllocShape = localAllocType.getShape();
             if (localAllocShape.size() != offsets.size() ||
                 localAllocShape.size() != newShape.size())
               throw std::runtime_error(
                   "dynamic subslice offsets and shape must match source rank");
             auto memDescType = ttg::MemDescType::get(
                 newShape, localAllocType.getElementType(),
                 localAllocType.getEncoding(), localAllocType.getMemorySpace(),
                 /*mutableMemory=*/localAllocType.getMutableMemory(),
                 localAllocType.getAllocShape());
             return self.create<ttg::MemDescDynamicSubsliceOp>(
                 memDescType, localAlloc, offsets);
           })
      .def("create_amd_extract_slice",
           [](TritonOpBuilder &self, Value source, std::vector<int64_t> shape,
              std::vector<int64_t> offsets) -> Value {
             auto sourceType = cast<RankedTensorType>(source.getType());
             if (shape.size() != static_cast<size_t>(sourceType.getRank()) ||
                 offsets.size() != static_cast<size_t>(sourceType.getRank()))
               throw std::runtime_error(
                   "amd_extract_slice: shape and offsets must match source "
                   "rank");
             auto resultType = RankedTensorType::get(
                 shape, sourceType.getElementType(), sourceType.getEncoding());
             auto offsetsAttr = self.getBuilder().getDenseI64ArrayAttr(offsets);
             return self.create<amdgpu::ExtractSliceOp>(resultType, source,
                                                        offsetsAttr);
           })
      .def("create_amd_concat",
           [](TritonOpBuilder &self, std::vector<Value> sources,
              std::vector<int64_t> shape) -> Value {
             if (sources.empty())
               throw std::runtime_error(
                   "amd_concat: at least one source is required");
             auto sourceType =
                 cast<RankedTensorType>(sources.front().getType());
             if (shape.size() != static_cast<size_t>(sourceType.getRank()))
               throw std::runtime_error(
                   "amd_concat: result shape must match source rank");
             auto resultType = RankedTensorType::get(
                 shape, sourceType.getElementType(), sourceType.getEncoding());
             return self.create<amdgpu::ConcatOp>(resultType, sources);
           })
      .def("create_amd_rematerialized_range",
           [](TritonOpBuilder &self, int32_t start, int32_t end,
              int32_t identity, Value placement) -> Value {
             auto resultType =
                 RankedTensorType::get({static_cast<int64_t>(end) - start},
                                       self.getBuilder().getI32Type());
             auto startAttr = self.getBuilder().getI32IntegerAttr(start);
             auto endAttr = self.getBuilder().getI32IntegerAttr(end);
             auto identityAttr = self.getBuilder().getI32IntegerAttr(identity);
             return self.create<amdgpu::RematerializedRangeOp>(
                 resultType, placement, startAttr, endAttr, identityAttr);
           })
      .def("create_amd_register_resident",
           [](TritonOpBuilder &self, Value input,
              const std::string &registerClass,
              int32_t registersPerGroup) -> Value {
             auto registerClassAttr =
                 self.getBuilder().getStringAttr(registerClass);
             auto registersPerGroupAttr =
                 self.getBuilder().getI32IntegerAttr(registersPerGroup);
             return self.create<amdgpu::RegisterResidentOp>(
                 input.getType(), input, registerClassAttr,
                 registersPerGroupAttr);
           })
      .def("create_amd_register_class_anchor",
           [](TritonOpBuilder &self, Value input,
              const std::string &registerClass) -> Value {
             auto registerClassAttr =
                 self.getBuilder().getStringAttr(registerClass);
             return self.create<amdgpu::RegisterClassAnchorOp>(
                 input.getType(), input, registerClassAttr);
           })
      .def("create_amd_mfma_commit",
           [](TritonOpBuilder &self,
              std::vector<Value> inputs) -> std::vector<Value> {
             auto op = self.create<amdgpu::MfmaCommitOp>(inputs);
             return {op.getOutputs().begin(), op.getOutputs().end()};
           })
      .def("create_amd_scheduled_mfma",
           [](TritonOpBuilder &self, Value a, Value b, Value acc,
              const std::string &residentOperand,
              const std::string &accumulatorRole,
              const std::string &accumulatorRegisterClass,
              bool initialize) -> Value {
             auto residentOperandAttr =
                 self.getBuilder().getStringAttr(residentOperand);
             auto accumulatorRoleAttr =
                 self.getBuilder().getStringAttr(accumulatorRole);
             auto accumulatorRegisterClassAttr =
                 self.getBuilder().getStringAttr(accumulatorRegisterClass);
             auto initializeAttr = self.getBuilder().getBoolAttr(initialize);
             return self.create<amdgpu::ScheduledMfmaOp>(
                 acc.getType(), a, b, acc, residentOperandAttr,
                 accumulatorRoleAttr, accumulatorRegisterClassAttr,
                 initializeAttr);
           })
      .def(
          "create_amd_scheduled_mfma_scaled",
          [](TritonOpBuilder &self, Value a, Value b, Value acc, Value aScale,
             Value bScale, const std::string &aFormat,
             const std::string &bFormat, const std::string &residentOperand,
             const std::string &accumulatorRole,
             const std::string &accumulatorRegisterClass, bool initialize,
             int64_t aScaleSelector, int64_t bScaleSelector) -> Value {
            auto aFormatAttr = self.getBuilder().getStringAttr(aFormat);
            auto bFormatAttr = self.getBuilder().getStringAttr(bFormat);
            auto residentOperandAttr =
                self.getBuilder().getStringAttr(residentOperand);
            auto accumulatorRoleAttr =
                self.getBuilder().getStringAttr(accumulatorRole);
            auto accumulatorRegisterClassAttr =
                self.getBuilder().getStringAttr(accumulatorRegisterClass);
            auto initializeAttr = self.getBuilder().getBoolAttr(initialize);
            auto selectorAttr = [&](int64_t selector) -> IntegerAttr {
              return selector < 0
                         ? IntegerAttr()
                         : self.getBuilder().getI32IntegerAttr(selector);
            };
            auto op = self.create<amdgpu::ScheduledMfmaScaledOp>(
                acc.getType(), a, b, acc, aScale, bScale, aFormatAttr,
                bFormatAttr, residentOperandAttr, accumulatorRoleAttr,
                accumulatorRegisterClassAttr, initializeAttr,
                selectorAttr(aScaleSelector), selectorAttr(bScaleSelector));
            // Persistent accumulator chains default to AGPRs even when the
            // caller leaves register placement on "auto".
            if (accumulatorRegisterClass != "auto" ||
                accumulatorRole == "persistent") {
              StringRef cdClass = accumulatorRegisterClass == "agpr" ||
                                          (accumulatorRegisterClass == "auto" &&
                                           accumulatorRole == "persistent")
                                      ? "a"
                                      : "v";
              op->setAttr("amdg.cd_regclass",
                          self.getBuilder().getStringAttr(cdClass));
            }
            return op.getResult();
          },
          py::arg("a"), py::arg("b"), py::arg("acc"), py::arg("a_scale"),
          py::arg("b_scale"), py::arg("a_format"), py::arg("b_format"),
          py::arg("resident_operand"), py::arg("accumulator_role"),
          py::arg("accumulator_register_class"), py::arg("initialize"),
          py::arg("a_scale_selector") = -1, py::arg("b_scale_selector") = -1)
      .def(
          "create_require_layout",
          [](TritonOpBuilder &self, Value &v, Attribute &encoding, bool pin,
             bool lateAddressCompute) -> Value {
            Type newType;
            if (auto type = dyn_cast<ttg::MemDescType>(v.getType())) {
              // consider allocation type for subslice
              SmallVector<int64_t> allocShape(type.getAllocShape());
              if (isa<ttng::TensorMemoryScalesEncodingAttr>(encoding))
                allocShape.assign(type.getShape().begin(),
                                  type.getShape().end());
              newType = ttg::MemDescType::get(
                  type.getShape(), type.getElementType(), encoding,
                  type.getMemorySpace(), type.getMutableMemory(), allocShape);
              auto op = self.create<tlx::RequireLayoutOp>(newType, v);
              if (lateAddressCompute)
                op->setAttr("tlx.rematerialize_coordinates",
                            self.getBuilder().getUnitAttr());
              return op;
            } else if (auto type = dyn_cast<RankedTensorType>(v.getType())) {
              // A pin always becomes the same first-class SSA boundary. The
              // wrappers are temporary TLX inference metadata; the operation
              // itself survives as ttg.require_layout for repeated RLC.
              tlx::RequireLayoutOp op;
              if (pin) {
                op = createPinnedRegisterLayoutBoundary(self, v, encoding);
              } else {
                Attribute physicalEncoding =
                    tlx::getEffectiveEncoding(encoding);
                newType = RankedTensorType::get(
                    type.getShape(), type.getElementType(),
                    tlx::wrapNoVerifyLayout(physicalEncoding));
                op = self.create<tlx::RequireLayoutOp>(newType, v);
              }
              if (lateAddressCompute)
                op->setAttr("tlx.rematerialize_coordinates",
                            self.getBuilder().getUnitAttr());
              return op;
            } else {
              throw std::runtime_error("Unsupported type");
            }
          },
          py::arg("v"), py::arg("encoding"), py::arg("pin") = false,
          py::arg("late_address_compute") = false)
      .def("has_pinned_layout",
           [](TritonOpBuilder &, Value &v) -> bool {
             auto type = dyn_cast<RankedTensorType>(v.getType());
             return type && containsPinnedEncoding(type.getEncoding());
           })
      .def("has_explicit_layout",
           [](TritonOpBuilder &, Value &v) -> bool {
             // A user-selected TLX layout (tlx.require_layout, pinned or not,
             // and the explicit producers that materialize the same boundary)
             // carries the TLX-owned #tlx.no_verify_layout placeholder through
             // TTIR. Concrete TritonGPU encodings are not that selection.
             auto type = dyn_cast<RankedTensorType>(v.getType());
             return type && tlx::hasNoVerifyLayout(type.getEncoding());
           })
      .def(
          "create_splat_with_layout",
          [](TritonOpBuilder &self, std::vector<int64_t> shape,
             Type &elementType, Attribute &encoding, Value &scalar) -> Value {
            // Keep the producer verifier-deferred, then represent the explicit
            // user pin with the same SSA boundary used by every other source.
            Attribute physicalEncoding = tlx::getEffectiveEncoding(encoding);
            auto resultType = RankedTensorType::get(
                shape, elementType, tlx::wrapNoVerifyLayout(physicalEncoding));
            Value result = self.createOrFold<tt::SplatOp>(resultType, scalar);
            return createPinnedProducerLayoutBoundary(self, result,
                                                      physicalEncoding);
          },
          py::arg("shape"), py::arg("elementType"), py::arg("encoding"),
          py::arg("scalar"))
      .def(
          "create_packed_arith",
          [](TritonOpBuilder &self, Type resultElementType,
             const std::string &operation, std::vector<Value> operands,
             std::optional<Value> reference) -> Value {
            auto kind = ttng::symbolizePackedArithOpKind(operation);
            if (!kind)
              throw std::runtime_error("unknown packed arithmetic operation");
            if (operands.empty())
              throw std::runtime_error("packed arithmetic requires operands");

            RankedTensorType resultType;
            if (reference) {
              auto referenceType = cast<RankedTensorType>(reference->getType());
              resultType = RankedTensorType::get(referenceType.getShape(),
                                                 resultElementType,
                                                 referenceType.getEncoding());
            } else {
              auto operandType =
                  cast<RankedTensorType>(operands.front().getType());
              auto inferred = ttg::inferFp4ToFpResultType(
                  operandType, resultElementType, operandType.getRank() - 1,
                  self.getLastLoc());
              if (failed(inferred))
                throw std::runtime_error("cannot infer packed FP4 layout");
              resultType = *inferred;
            }
            return self.create<ttng::PackedArithOp>(resultType, *kind,
                                                    operands);
          },
          py::arg("resultElementType"), py::arg("operation"),
          py::arg("operands"), py::arg("reference").none())
      .def(
          "create_release_layout",
          [](TritonOpBuilder &self, Value &v, bool relaxed) -> Value {
            if (auto type = dyn_cast<RankedTensorType>(v.getType())) {
              auto newType =
                  RankedTensorType::get(type.getShape(), type.getElementType());
              return self.create<tlx::ReleaseLayoutOp>(newType, v, relaxed);
            } else {
              throw std::runtime_error(
                  "release_layout expects a ranked tensor");
            }
          },
          py::arg("v"), py::arg("relaxed") = false)
      .def("create_assert_same_layout",
           [](TritonOpBuilder &self, Value &lhs, Value &rhs) -> void {
             self.create<tlx::AssertSameLayoutOp>(lhs, rhs);
           })
      .def("create_assert_same_layout_expected",
           [](TritonOpBuilder &self, Value &src, Attribute expected) -> void {
             self.create<tlx::AssertSameLayoutExpectedOp>(src, expected);
           })
      .def("create_dump_layout",
           [](TritonOpBuilder &self, Value &v) -> void {
             self.create<tlx::DumpLayoutOp>(v);
           })
      .def(
          "create_local_load",
          [](TritonOpBuilder &self, Value subView,
             std::optional<Value> asyncToken,
             std::optional<Attribute> layoutEncoding, bool syncedViaAsyncWait,
             bool rematerializeCoordinates,
             std::optional<int32_t> rematerializeCoordinatesGroup)
              -> mlir::Value {
            auto subViewType = cast<ttg::MemDescType>(subView.getType());
            auto createLoad = [&](RankedTensorType resultType) {
              auto load = self.create<ttg::LocalLoadOp>(
                  resultType, subView, asyncToken.value_or(Value()));
              if (syncedViaAsyncWait)
                load->setAttr("ttg.amdg.syncedViaAsyncWait",
                              self.getBuilder().getBoolAttr(true));
              if (rematerializeCoordinates)
                load->setAttr("tlx.rematerialize_coordinates",
                              self.getBuilder().getUnitAttr());
              if (rematerializeCoordinatesGroup)
                load->setAttr("tlx.rematerialize_coordinates_group",
                              self.getBuilder().getI32IntegerAttr(
                                  *rematerializeCoordinatesGroup));
              return load;
            };

            if (!layoutEncoding.has_value()) {
              auto resultType = RankedTensorType::get(
                  subViewType.getShape(), subViewType.getElementType());
              return createLoad(resultType).getResult();
            }

            Attribute physicalEncoding =
                tlx::getEffectiveEncoding(layoutEncoding.value());
            auto rawType = RankedTensorType::get(
                subViewType.getShape(), subViewType.getElementType(),
                tlx::wrapNoVerifyLayout(physicalEncoding));
            auto load = createLoad(rawType);
            return createPinnedProducerLayoutBoundary(self, load.getResult(),
                                                      physicalEncoding);
          },
          py::arg("subView"), py::arg("asyncToken").none(),
          py::arg("layoutEncoding") = std::nullopt,
          py::arg("syncedViaAsyncWait") = false,
          py::arg("rematerializeCoordinates") = false,
          py::arg("rematerializeCoordinatesGroup") = std::nullopt)
      .def("create_local_store",
           [](TritonOpBuilder &self, Value &dst, Value &regValues) -> void {
             self.create<ttg::LocalStoreOp>(regValues, dst);
           })
      .def("create_local_gather",
           [](TritonOpBuilder &self, Value subView, Value indices,
              int32_t axis) -> Value {
             auto ctx = self.getContext();
             auto i32Ty = IntegerType::get(ctx, 32);
             auto axisAttr = IntegerAttr::get(i32Ty, axis);
             auto subViewType = cast<ttg::MemDescType>(subView.getType());
             auto indicesType = dyn_cast<RankedTensorType>(indices.getType());
             auto resultType = RankedTensorType::get(
                 indicesType.getShape(), subViewType.getElementType());
             return self.create<ttg::LocalGatherOp>(resultType, subView,
                                                    indices, axisAttr);
           })
      .def("create_local_scatter",
           [](TritonOpBuilder &self, Value subView, Value values, Value indices,
              int32_t axis) {
             auto ctx = self.getContext();
             auto i32Ty = IntegerType::get(ctx, 32);
             auto axisAttr = IntegerAttr::get(i32Ty, axis);
             self.create<ttg::LocalScatterOp>(subView, values, indices,
                                              axisAttr);
           })
      .def("create_tmem_copy",
           [](TritonOpBuilder &self, Value src, Value dst) {
             self.create<ttng::TMEMCopyOp>(src, dst, Value());
           })
      .def("create_tmem_shift",
           [](TritonOpBuilder &self, Value buffer) {
             self.create<ttng::TMEMShiftOp>(buffer);
           })
      .def("create_remote_store",
           [](TritonOpBuilder &self, Value &dst, Value &regValues,
              Value remoteCTARank) -> void {
             self.create<ttg::RemoteShmemStoreOp>(regValues, dst,
                                                  remoteCTARank);
           })
      .def(
          "create_async_remote_store",
          [](TritonOpBuilder &self, Value &dst, Value &regValues,
             Value remoteCTARank, Value barrier,
             tt::DescriptorReduceKind storeReduce,
             bool storeReduceSigned) -> void {
            self.create<ttg::AsyncRemoteShmemStoreOp>(
                regValues, dst, remoteCTARank, barrier, storeReduce,
                storeReduceSigned);
          },
          py::arg("dst"), py::arg("regValues"), py::arg("remoteCTARank"),
          py::arg("barrier"),
          py::arg("store_reduce") = tt::DescriptorReduceKind::NONE,
          py::arg("store_reduce_signed") = false)
      .def("create_async_remote_copy",
           [](TritonOpBuilder &self, Value &src, Value &dst,
              Value remoteCTARank, Value barrier) -> void {
             self.create<ttg::AsyncRemoteShmemCopyOp>(src, dst, remoteCTARank,
                                                      barrier);
           })
      .def("make_swizzled_shared_encoding_attr",
           [](TritonOpBuilder &self, unsigned vectorSize, unsigned perPhase,
              unsigned maxPhase, std::vector<unsigned> order,
              std::vector<unsigned> CTAsPerCGA,
              std::vector<unsigned> CTASplitNum,
              std::vector<unsigned> CTAOrder) {
             assert(order.size() == CTAsPerCGA.size() && "shape mismatch");
             assert(order.size() == CTASplitNum.size() && "shape mismatch");
             assert(order.size() == CTAOrder.size() && "shape mismatch");
             auto context = self.getBuilder().getContext();
             auto CTALayout =
                 makeCGALayout(context, CTAsPerCGA, CTASplitNum, CTAOrder);
             return mlir::cast<Attribute>(ttg::SwizzledSharedEncodingAttr::get(
                 context, vectorSize, perPhase, maxPhase, order, CTALayout));
           })
      .def("make_user_layout_attr",
           [](TritonOpBuilder &self, Attribute inner) -> Attribute {
             // Wrap a concrete shared-memory encoding so tlx-propagate-layout
             // treats it as a user-pinned (do-not-retag) buffer layout.
             return tlx::wrapUserLayout(inner);
           })
      .def("make_padded_shared_encoding_attr",
           [](TritonOpBuilder &self, std::vector<unsigned> intervals,
              std::vector<unsigned> paddings, std::vector<unsigned> order,
              std::vector<int64_t> shape, std::vector<unsigned> CTAsPerCGA,
              std::vector<unsigned> CTASplitNum,
              std::vector<unsigned> CTAOrder) {
             assert(intervals.size() == paddings.size() &&
                    "intervals/paddings size mismatch");
             assert(order.size() == shape.size() &&
                    "order/shape rank mismatch");
             auto context = self.getBuilder().getContext();
             llvm::SmallVector<std::pair<unsigned, unsigned>> intervalPads;
             intervalPads.reserve(intervals.size());
             for (auto [i, p] : llvm::zip(intervals, paddings))
               intervalPads.emplace_back(i, p);
             auto CTALayout =
                 makeCGALayout(context, CTAsPerCGA, CTASplitNum, CTAOrder);
             return mlir::cast<Attribute>(ttg::PaddedSharedEncodingAttr::get(
                 context, intervalPads, order, shape, CTALayout));
           })
      .def("make_padded_shared_encoding_attr_with_bases",
           [](TritonOpBuilder &self, std::vector<unsigned> intervals,
              std::vector<unsigned> paddings,
              std::vector<std::vector<int32_t>> offsetBases,
              std::vector<std::vector<int32_t>> blockBases, int rank) {
             // Build #ttg.padded_shared from explicit linear bases ({offset,
             // block}), so a caller can pin a swizzled layout, not just
             // identity.
             if (intervals.size() != paddings.size())
               throw std::runtime_error(
                   "make_padded_shared_encoding_attr_with_bases: intervals and "
                   "paddings must have the same length");
             auto context = self.getBuilder().getContext();
             llvm::SmallVector<std::pair<unsigned, unsigned>> intervalPads;
             intervalPads.reserve(intervals.size());
             for (auto [i, p] : llvm::zip(intervals, paddings))
               intervalPads.emplace_back(i, p);
             auto kOffset = mlir::StringAttr::get(context, "offset");
             auto kBlock = mlir::StringAttr::get(context, "block");
             tt::LinearLayout::BasesT bases;
             bases[kOffset] = offsetBases;
             bases[kBlock] = blockBases;
             llvm::SmallVector<mlir::StringAttr> outDimNames;
             for (int i = 0; i < rank; ++i)
               outDimNames.push_back(
                   mlir::StringAttr::get(context, "dim" + llvm::Twine(i)));
             tt::LinearLayout ll(std::move(bases), std::move(outDimNames));
             return mlir::cast<Attribute>(ttg::PaddedSharedEncodingAttr::get(
                 context, intervalPads, std::move(ll)));
           })
      .def("make_partitioned_shared_encoding_attr",
           [](TritonOpBuilder &self, unsigned numPartitions, unsigned numGroups,
              unsigned partitionDim, Attribute partitionLayout) -> Attribute {
             return ttg::PartitionedSharedEncodingAttr::get(
                 self.getContext(), numPartitions, numGroups, partitionDim,
                 cast<ttg::SharedEncodingTrait>(partitionLayout));
           })
      .def("make_shared_linear_encoding_attr",
           [](TritonOpBuilder &self,
              std::vector<std::vector<int32_t>> offsetBases,
              std::vector<std::vector<int32_t>> blockBases,
              unsigned alignment) {
             if (offsetBases.empty() || offsetBases.front().empty())
               throw std::runtime_error("make_shared_linear_encoding_attr: "
                                        "offset bases must be non-empty");
             const size_t rank = offsetBases.front().size();
             for (const auto &basis : offsetBases)
               if (basis.size() != rank)
                 throw std::runtime_error("make_shared_linear_encoding_attr: "
                                          "offset basis rank mismatch");
             for (const auto &basis : blockBases)
               if (basis.size() != rank)
                 throw std::runtime_error("make_shared_linear_encoding_attr: "
                                          "block basis rank mismatch");
             auto context = self.getBuilder().getContext();
             auto kOffset = mlir::StringAttr::get(context, "offset");
             auto kBlock = mlir::StringAttr::get(context, "block");
             llvm::SmallVector<mlir::StringAttr> outDimNames;
             for (size_t i = 0; i < rank; ++i)
               outDimNames.push_back(
                   mlir::StringAttr::get(context, "dim" + llvm::Twine(i)));
             tt::LinearLayout::BasesT bases;
             bases[kOffset] = std::move(offsetBases);
             bases[kBlock] = std::move(blockBases);
             tt::LinearLayout ll(std::move(bases), std::move(outDimNames));
             return mlir::cast<Attribute>(ttg::SharedLinearEncodingAttr::get(
                 context, std::move(ll), alignment));
           })
      .def("make_tensor_memory_encoding_attr",
           [](TritonOpBuilder &self, unsigned blockM, unsigned blockN,
              unsigned colStride, unsigned CTASplitM, unsigned CTASplitN,
              unsigned ctaMode) {
             auto context = self.getBuilder().getContext();
             llvm::SmallVector<unsigned, 2> splits = {CTASplitM, CTASplitN};
             llvm::SmallVector<unsigned, 2> order = {0, 1};
             auto cgaLayout = makeCGALayout(context, splits, splits, order);
             return mlir::cast<Attribute>(ttng::TensorMemoryEncodingAttr::get(
                 context, blockM, blockN, colStride, cgaLayout,
                 /*twoCTAs=*/false,
                 static_cast<ttng::TensorMemoryCTAMode>(ctaMode)));
           })
      .def("make_tensor_memory_scales_encoding_attr",
           [](TritonOpBuilder &self, unsigned CTASplitM, unsigned CTASplitN,
              unsigned ctaMode) {
             auto context = self.getBuilder().getContext();
             llvm::SmallVector<unsigned, 2> splits = {CTASplitM, CTASplitN};
             llvm::SmallVector<unsigned, 2> order = {0, 1};
             auto cgaLayout = makeCGALayout(context, splits, splits, order);
             return mlir::cast<Attribute>(
                 ttng::TensorMemoryScalesEncodingAttr::get(
                     context, cgaLayout,
                     ttng::TensorMemoryScalesBlockRepOrder::MN_THEN_K,
                     static_cast<ttng::TensorMemoryCTAMode>(ctaMode)));
           })
      .def(
          "make_nv_mma_shared_encoding_attr",
          [](TritonOpBuilder &self, std::vector<int64_t> shape,
             std::vector<unsigned> order, Type &elemType,
             std::vector<unsigned> CTAsPerCGA,
             std::vector<unsigned> CTASplitNum, std::vector<unsigned> CTAOrder,
             bool fp4Padded, bool swizzled, bool fp6Padded) {
            /* Validation logic for user defined layout encoding begin */
            assert(shape.size() == order.size());
            assert(order.size() == CTAsPerCGA.size());
            assert(CTAsPerCGA.size() == CTASplitNum.size());
            assert(CTASplitNum.size() == CTAOrder.size());
            /* Validation logic for user defined layout encoding end */

            auto context = self.getBuilder().getContext();
            auto CTALayout =
                makeCGALayout(context, CTAsPerCGA, CTASplitNum, CTAOrder);
            if (swizzled) {
              return mlir::cast<Attribute>(ttg::NVMMASharedEncodingAttr::get(
                  context, shape, order, CTALayout, elemType, fp4Padded,
                  fp6Padded));
            } else {
              // For 1D tensors, transposed is meaningless — set to false so
              // that isTMACompatibleEncoding accepts the encoding.
              bool transposed = order.size() > 1 ? (order[0] == 0) : false;
              return mlir::cast<Attribute>(ttg::NVMMASharedEncodingAttr::get(
                  context, /*swizzlingByteWidth=*/0, transposed,
                  elemType.getIntOrFloatBitWidth(), fp4Padded, CTALayout,
                  fp6Padded));
            }
          },
          py::arg("shape"), py::arg("order"), py::arg("elemType"),
          py::arg("CTAsPerCGA"), py::arg("CTASplitNum"), py::arg("CTAOrder"),
          py::arg("fp4Padded"), py::arg("swizzled"),
          py::arg("fp6Padded") = false)
      .def("make_nv_mma_tiled_shared_linear_encoding_attr",
           [](TritonOpBuilder &self, std::vector<int64_t> atomShape,
              std::vector<unsigned> order, Type &elemType,
              std::vector<unsigned> CTAsPerCGA,
              std::vector<unsigned> CTASplitNum, std::vector<unsigned> CTAOrder,
              bool fp4Padded, bool swizzled, std::vector<int64_t> tileShape,
              unsigned alignment) {
             assert(atomShape.size() == order.size());
             assert(order.size() == CTAsPerCGA.size());
             assert(CTAsPerCGA.size() == CTASplitNum.size());
             assert(CTASplitNum.size() == CTAOrder.size());
             assert(tileShape.size() == atomShape.size());

             auto context = self.getBuilder().getContext();
             auto CTALayout =
                 makeCGALayout(context, CTAsPerCGA, CTASplitNum, CTAOrder);
             ttg::NVMMASharedEncodingAttr atomLayout;
             // swizzlingByteWidth is not passed through: for the swizzled
             // path the (shape, order) builder overload derives it
             // (0/32/64/128) from the contiguous dim size in bytes, so it is
             // implied by atomShape; the explicit-width overload is only needed
             // for the unswizzled path where width is definitionally 0.
             if (swizzled) {
               atomLayout = ttg::NVMMASharedEncodingAttr::get(
                   context, atomShape, order, CTALayout, elemType, fp4Padded);
             } else {
               bool transposed = order.size() > 1 ? (order[0] == 0) : false;
               atomLayout = ttg::NVMMASharedEncodingAttr::get(
                   context, /*swizzlingByteWidth=*/0, transposed,
                   elemType.getIntOrFloatBitWidth(), fp4Padded, CTALayout);
             }
             auto linearLayout = ttg::nvmmaSharedToLinearLayout(
                 tileShape, atomLayout, ttg::TMAMode::Tiled);
             return mlir::cast<Attribute>(ttg::SharedLinearEncodingAttr::get(
                 context, std::move(linearLayout), alignment));
           })
      .def(
          "make_nv_mma_layout_attr",
          [](TritonOpBuilder &self, std::vector<unsigned> version,
             std::vector<unsigned> warpsPerCTA,
             std::vector<unsigned> instrShape,
             std::vector<std::vector<int32_t>> cgaBases) {
            if (version.size() != 2 || version[0] != 3)
              throw std::invalid_argument(
                  "nv_mma_layout currently supports version (3, 0) only");
            if (warpsPerCTA.size() != 2 ||
                llvm::any_of(warpsPerCTA,
                             [](unsigned warps) { return warps == 0; }))
              throw std::invalid_argument(
                  "warps_per_cta must contain two positive entries");
            if (instrShape.size() != 3 ||
                llvm::any_of(instrShape, [](unsigned dim) { return dim == 0; }))
              throw std::invalid_argument(
                  "instr_shape must contain three positive entries");
            auto context = self.getBuilder().getContext();
            auto cgaLayout =
                makeCGALayoutFromBases(context, cgaBases, /*rank=*/2);
            return mlir::cast<Attribute>(ttg::NvidiaMmaEncodingAttr::get(
                context, version[0], version[1], warpsPerCTA, cgaLayout,
                instrShape));
          })
      .def("make_nv_mma_encoding_attr",
           [](TritonOpBuilder &self, Value opndA, Value opndAcc,
              unsigned versionMajor, unsigned versionMinor,
              unsigned moduleNumWarps) {
             auto context = self.getBuilder().getContext();
             auto dtypeA =
                 cast<ttg::TensorOrMemDesc>(opndA.getType()).getElementType();
             auto retType = cast<RankedTensorType>(opndAcc.getType());
             auto retShapePerCTA = retType.getShape();
             Block *parentBlock = self.getBuilder().getInsertionBlock();
             unsigned numWarps =
                 ttg::maybeLookupNumWarps(parentBlock).value_or(moduleNumWarps);
             if (auto mmaLayout = dyn_cast_or_null<ttg::NvidiaMmaEncodingAttr>(
                     tlx::getEffectiveEncoding(retType.getEncoding()))) {
               auto warpsPerCTA = mmaLayout.getWarpsPerCTA();
               if (!mmaLayout.isHopper() ||
                   mmaLayout.getVersionMajor() != versionMajor ||
                   mmaLayout.getVersionMinor() != versionMinor)
                 throw std::invalid_argument(
                     "accumulator has an incompatible NVIDIA MMA layout");
               if (warpsPerCTA.size() != 2 ||
                   warpsPerCTA[0] * warpsPerCTA[1] != numWarps)
                 throw std::invalid_argument(
                     "accumulator warps_per_cta must have two entries whose "
                     "product equals the number of executing warps");
               return mlir::cast<Attribute>(mmaLayout);
             }
             auto instrShape = mmaVersionToInstrShape(
                 versionMajor, retShapePerCTA, dtypeA, numWarps);
             // Default to row partitioning for now. Should be smarter.
             SmallVector<unsigned, 2> warpsPerCTA = {numWarps, 1};
             SmallVector<unsigned, 2> CTAsPerCGA = {1, 1};
             SmallVector<unsigned, 2> CTASplitNum = {1, 1};
             SmallVector<unsigned, 2> CTAOrder = {1, 0};
             auto CTALayout =
                 makeCGALayout(context, CTAsPerCGA, CTASplitNum, CTAOrder);
             return tlx::wrapNoVerifyLayout(mlir::cast<Attribute>(
                 ttg::NvidiaMmaEncodingAttr::get(context, versionMajor,
                                                 versionMinor, warpsPerCTA,
                                                 CTALayout, instrShape)));
           })
      .def("make_amd_wmma_encoding_attr",
           [](TritonOpBuilder &self, unsigned version, bool transposed,
              std::vector<std::vector<int32_t>> &warpBases,
              std::vector<std::vector<int32_t>> &regBases,
              std::vector<unsigned> &instrShape, unsigned rank) -> Attribute {
             auto ctx = self.getBuilder().getContext();
             auto kReg = mlir::StringAttr::get(ctx, "register");
             auto kWarp = mlir::StringAttr::get(ctx, "warp");
             auto ctaLayout =
                 tt::LinearLayout({{kReg, regBases}, {kWarp, warpBases}},
                                  tt::standardOutDimNames(ctx, rank));
             auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(ctx, rank);
             return mlir::cast<Attribute>(ttg::AMDWmmaEncodingAttr::get(
                 ctx, version, ctaLayout, transposed, cgaLayout, instrShape));
           })
      .def(
          "make_i32_array_attr",
          [](TritonOpBuilder &self, std::vector<int32_t> &values) -> Attribute {
            return self.getBuilder().getDenseI32ArrayAttr(values);
          })
      .def("make_dot_operand_encoding_attr",
           [](TritonOpBuilder &self, Value opnd, unsigned opIdx,
              Attribute parentEnc) -> Attribute {
             auto context = self.getBuilder().getContext();
             auto eltType =
                 cast<RankedTensorType>(opnd.getType()).getElementType();
             auto parent = tlx::unwrapNoVerifyLayout(parentEnc);
             assert(isa<ttg::DistributedEncodingTrait>(parent) &&
                    "dot operand parent must be a distributed layout");
             return tlx::wrapNoVerifyLayout(ttg::DotOperandEncodingAttr::get(
                 context, opIdx, parent, eltType));
           })
      .def("make_dot_operand_encoding_attr_with_type",
           [](TritonOpBuilder &self, unsigned opIdx, Attribute parentEnc,
              unsigned kWidth) -> Attribute {
             auto context = self.getBuilder().getContext();
             auto parent = tlx::unwrapNoVerifyLayout(parentEnc);
             assert(isa<ttg::DistributedEncodingTrait>(parent) &&
                    "dot operand parent must be a distributed layout");
             return mlir::cast<Attribute>(ttg::DotOperandEncodingAttr::get(
                 context, opIdx, parent, kWidth));
           })
      .def("make_amd_mfma_encoding_attr",
           [](TritonOpBuilder &self, unsigned version,
              std::vector<unsigned> warpsPerCta,
              std::vector<unsigned> instrShape, bool transposed,
              std::vector<std::vector<int32_t>> cgaBases,
              std::vector<unsigned> tilesPerWarp,
              unsigned elementBitWidth) -> Attribute {
             if (warpsPerCta.empty() || instrShape.size() != 3)
               throw std::runtime_error("make_amd_mfma_encoding_attr: invalid "
                                        "rank or instruction shape");
             auto context = self.getBuilder().getContext();
             auto cgaLayout =
                 makeCGALayoutFromBases(context, cgaBases, warpsPerCta.size());
             return mlir::cast<Attribute>(ttg::AMDMfmaEncodingAttr::get(
                 context, version, warpsPerCta, instrShape, transposed,
                 cgaLayout, tilesPerWarp, elementBitWidth));
           })
      .def(
          "make_slice_encoding_attr",
          [](TritonOpBuilder &self, unsigned dim,
             Attribute parentEnc) -> Attribute {
            auto context = self.getBuilder().getContext();
            auto parent = dyn_cast<ttg::DistributedEncodingTrait>(parentEnc);
            auto parentLayout = dyn_cast<ttg::LayoutEncodingTrait>(parentEnc);
            if (!parent || !parentLayout)
              throw std::runtime_error(
                  "make_slice_encoding_attr: parent must be a ranked "
                  "distributed layout");
            unsigned rank = parentLayout.getRank();
            if (rank <= 1)
              throw std::runtime_error(
                  "make_slice_encoding_attr: parent layout must have at "
                  "least rank >= 2");
            if (dim >= rank)
              throw std::runtime_error(
                  "make_slice_encoding_attr: slice dim=" + std::to_string(dim) +
                  " must be less than the parent rank=" + std::to_string(rank));
            return mlir::cast<Attribute>(
                ttg::SliceEncodingAttr::get(context, dim, parent));
          })
      .def("make_linear_encoding_attr",
           [](TritonOpBuilder &self, std::vector<std::vector<int>> regBases,
              std::vector<std::vector<int>> laneBases,
              std::vector<std::vector<int>> warpBases,
              std::vector<int64_t> shape) -> Attribute {
             auto context = self.getBuilder().getContext();
             auto kReg = mlir::StringAttr::get(context, "register");
             auto kLane = mlir::StringAttr::get(context, "lane");
             auto kWarp = mlir::StringAttr::get(context, "warp");
             auto kBlock = mlir::StringAttr::get(context, "block");
             auto outDims = tt::standardOutDimPairs(context, shape);
             auto ll =
                 tt::LinearLayout({{kReg, regBases},
                                   {kLane, laneBases},
                                   {kWarp, warpBases},
                                   {kBlock, std::vector<std::vector<int>>{}}},
                                  outDims,
                                  /*requiresSurjective=*/true);
             Attribute encoding =
                 ttg::isPermutationMatrixLayout(ll)
                     ? mlir::cast<Attribute>(
                           ttg::LinearEncodingAttr::get(context, std::move(ll)))
                     : mlir::cast<Attribute>(
                           ttg::GenericLinearEncodingAttr::get(context,
                                                               std::move(ll)));
             return tlx::wrapNoVerifyLayout(encoding);
           })
      .def("make_dummy_register_layout_attr",
           [](TritonOpBuilder &self, std::vector<int64_t> shape,
              Type elementType, bool tmemCompatible) -> Attribute {
             return tlx::DummyRegisterLayoutAttr::get(
                 self.getContext(), shape, elementType, tmemCompatible);
           })
      .def("make_dummy_tmem_layout_attr",
           [](TritonOpBuilder &self) -> Attribute {
             return tlx::DummyTMEMLayoutAttr::get(self.getContext());
           })
      .def("create_fence_async_shared",
           [](TritonOpBuilder &self) -> void {
             self.create<ttng::FenceAsyncSharedOp>(false);
           })
      .def("create_warp_group_dot",
           [](TritonOpBuilder &self, mlir::Value &a, mlir::Value &b,
              mlir::Value &c, InputPrecision inputPrecision,
              int maxNumImpreciseAcc, bool isAsync) -> mlir::Value {
             return self.create<ttng::WarpGroupDotOp>(
                 c.getType(), a, b, c, nullptr, inputPrecision,
                 maxNumImpreciseAcc, isAsync);
           })
      .def("create_warp_group_dot_wait",
           [](TritonOpBuilder &self, std::vector<Value> inputs,
              unsigned pendings) -> std::vector<Value> {
             // Extract original sources for inputs wrapped in ReleaseLayoutOp.
             // These are the true operands to WarpGroupDotWaitOp.
             std::vector<Value> realInputs;
             realInputs.reserve(inputs.size());
             for (Value input : inputs) {
               if (auto releaseOp = dyn_cast_if_present<tlx::ReleaseLayoutOp>(
                       input.getDefiningOp()))
                 realInputs.push_back(releaseOp.getSrc());
               else
                 realInputs.push_back(input);
             }

             // Create the warp group wait op using the unwrapped input values.
             auto waitOp =
                 self.create<ttng::WarpGroupDotWaitOp>(realInputs, pendings);
             assert(waitOp.getNumResults() == inputs.size() &&
                    "Result count mismatch with inputs");

             // For each original input:
             // - If it was a ReleaseLayoutOp, move it after the wait op and
             // rewire it.
             // - Otherwise, return the raw wait result.
             std::vector<Value> outputs;
             outputs.reserve(inputs.size());
             for (unsigned i = 0; i < inputs.size(); ++i) {
               if (auto release = dyn_cast_if_present<tlx::ReleaseLayoutOp>(
                       inputs[i].getDefiningOp())) {
                 release->moveAfter(waitOp.getOperation());
                 release.getOperation()->setOperand(0, waitOp.getResult(i));
                 outputs.push_back(release.getResult());
               } else {
                 outputs.push_back(waitOp.getResult(i));
               }
             }
             return outputs;
           })
      // Barrier Ops
      .def(
          "create_alloc_barriers",
          [](TritonOpBuilder &self, int numBarriers, int arriveCount,
             Attribute barrierEncoding, int numCTAs,
             bool bCluster) -> mlir::Value {
            auto context = self.getBuilder().getContext();
            auto module = self.getBuilder()
                              .getInsertionBlock()
                              ->getParentOp()
                              ->getParentOfType<ModuleOp>();
            module->setAttr(ttg::AttrNumCTAsName,
                            self.getBuilder().getI32IntegerAttr(numCTAs));
            auto memorySpace = ttg::SharedMemorySpaceAttr::get(context);
            SmallVector<int64_t> barriersShape = {numBarriers};
            SmallVector<int64_t> singleBarrierShape = {1};
            if (numCTAs > 1) {
              barriersShape.push_back(numCTAs);
              singleBarrierShape = {numCTAs};
            }
            auto barriersMemDescType = ttg::MemDescType::get(
                barriersShape, self.getBuilder().getI64Type(), barrierEncoding,
                memorySpace, /*mutableMemory=*/true);

            auto singleBarrierMemDescType = ttg::MemDescType::get(
                singleBarrierShape, self.getBuilder().getI64Type(),
                barrierEncoding, barriersMemDescType.getMemorySpace(),
                /*mutableMemory=*/true);

            // Allocate buffer in shared memory
            mlir::Value bufferViews =
                self.create<ttg::LocalAllocOp>(barriersMemDescType);

            //  Init barrier in each slot
            for (auto i = 0; i < numBarriers; i++) {
              // Obtain the single buffer view
              Value idx = arith::ConstantIntOp::create(
                  self.getBuilder(), bufferViews.getLoc(), i, 32);
              mlir::Value buf = self.create<ttg::MemDescIndexOp>(
                  singleBarrierMemDescType, bufferViews, idx);

              // Initialize mbarrier at buf view
              self.create<ttng::InitBarrierOp>(buf,
                                               /*number of arrives*/
                                               arriveCount, bCluster);
            }

            // Return mlir::Value
            return bufferViews;
          },
          py::arg("num_barriers"), py::arg("arrive_count"),
          py::arg("barrier_encoding"), py::arg("num_ctas"),
          py::arg("bCluster") = false)
      .def("create_barrier_wait",
           [](TritonOpBuilder &self, Value mbarrerLoc, Value phase,
              Value pred) -> void {
             self.create<ttng::WaitBarrierOp>(mbarrerLoc, phase, pred);
           })
      .def(
          "create_barrier_arrive",
          [](TritonOpBuilder &self, Value mbarrierLoc, int arriveCount,
             std::optional<Value> pred, std::optional<uint32_t> ctaMask,
             std::vector<int32_t> clusterDims) -> void {
            if (ctaMask.has_value()) {
              assert(clusterDims.size() == 3 &&
                     "expected three cluster dimensions");
              auto module = self.getBuilder()
                                .getInsertionBlock()
                                ->getParentOp()
                                ->getParentOfType<ModuleOp>();
              module->setAttr(
                  ttg::AttrClusterDimX,
                  self.getBuilder().getI32IntegerAttr(clusterDims[0]));
              module->setAttr(
                  ttg::AttrClusterDimY,
                  self.getBuilder().getI32IntegerAttr(clusterDims[1]));
              module->setAttr(
                  ttg::AttrClusterDimZ,
                  self.getBuilder().getI32IntegerAttr(clusterDims[2]));
              self.create<ttng::ArriveBarrierOp>(
                  mbarrierLoc, arriveCount, ctaMask.value(),
                  pred.has_value() ? pred.value() : Value());
            } else if (pred.has_value()) {
              self.create<ttng::ArriveBarrierOp>(mbarrierLoc, arriveCount,
                                                 pred.value());
            } else {
              self.create<ttng::ArriveBarrierOp>(mbarrierLoc, arriveCount);
            }
          },
          py::arg("mbarrierLoc"), py::arg("arriveCount"),
          py::arg("pred").none(), py::arg("ctaMask").none(),
          py::arg("clusterDims"))
      .def(
          "create_warp_barrier_arrive",
          [](TritonOpBuilder &self, Value mbarrierLoc, int arriveCount,
             std::optional<Value> pred, bool perWarp) -> void {
            // Every thread arrives, or with perWarp one lane of each warp
            // after syncing its warp; then the count is the total of the task
            // and lowering splits it across the warps.
            auto arrive = self.create<ttng::ArriveBarrierOp>(
                mbarrierLoc, arriveCount, pred.value_or(Value()),
                /*perThread=*/!perWarp);
            arrive.setPerWarp(perWarp);
          },
          py::arg("mbarrierLoc"), py::arg("arriveCount"),
          py::arg("pred").none(), py::arg("perWarp") = false)
      .def("create_named_barrier_wait",
           [](TritonOpBuilder &self, Value barrier, Value numThreads) -> void {
             Value barrierId = self.create<ttng::UserNamedBarrierIdOp>(barrier);
             self.create<ttng::NamedBarrierWaitOp>(barrierId, numThreads);
           })
      .def("create_named_barrier_arrive",
           [](TritonOpBuilder &self, Value barrier, Value numThreads) -> void {
             Value barrierId = self.create<ttng::UserNamedBarrierIdOp>(barrier);
             self.create<ttng::NamedBarrierArriveOp>(barrierId, numThreads);
           })
      .def("create_amd_sched_barrier",
           [](TritonOpBuilder &self, int32_t mask) {
             self.create<ROCDL::SchedBarrier>(
                 static_cast<ROCDL::SchedGroupMask>(mask));
           })
      .def("create_amd_sched_group_barrier",
           [](TritonOpBuilder &self, int32_t mask, int32_t size,
              int32_t groupId) {
             self.create<ROCDL::SchedGroupBarrier>(
                 static_cast<ROCDL::SchedGroupMask>(mask), size, groupId);
           })
      .def("create_amd_iglp_opt",
           [](TritonOpBuilder &self, uint32_t variant) {
             self.create<ROCDL::IglpOpt>(variant);
           })
      .def("create_amd_packed_dot2",
           [](TritonOpBuilder &self, Value lhs, Value rhs, Value acc,
              Type inputType) -> Value {
             auto lhsType = cast<RankedTensorType>(lhs.getType());
             auto resultType = RankedTensorType::get(
                 lhsType.getShape(), self.getBuilder().getF32Type(),
                 lhsType.getEncoding());
             return self.create<amdgpu::PackedDot2Op>(resultType, lhs, rhs, acc,
                                                      TypeAttr::get(inputType));
           })
      .def("create_warp_vote",
           [](TritonOpBuilder &self, Value pred,
              const std::string &kind) -> mlir::Value {
             return self.create<ttg::WarpVoteOp>(
                 pred, self.getBuilder().getStringAttr(kind));
           })
      .def("create_barrier_expect",
           [](TritonOpBuilder &self, Value mbarrerLoc, int expectBytes,
              Value pred) -> void {
             self.create<ttng::BarrierExpectOp>(mbarrerLoc, expectBytes, pred);
           })
      .def("create_cluster_barrier",
           [](TritonOpBuilder &self) -> void {
             self.create<triton::nvidia_gpu::ClusterArriveOp>(false);
             self.create<triton::nvidia_gpu::ClusterWaitOp>();
           })
      .def("create_amd_cluster_barrier",
           [](TritonOpBuilder &self) -> void {
             self.create<amdgpu::ClusterBarrierArriveOp>();
             self.create<amdgpu::ClusterBarrierWaitOp>();
           })
      .def("create_amd_fence_async_shared",
           [](TritonOpBuilder &self) -> void {
             self.create<amdgpu::FenceAsyncSharedOp>();
           })
      .def("create_amd_workgroup_barrier_signal",
           [](TritonOpBuilder &self) -> void {
             self.create<amdgpu::WorkgroupBarrierSignalOp>();
           })
      .def("create_amd_workgroup_barrier_wait",
           [](TritonOpBuilder &self) -> void {
             self.create<amdgpu::WorkgroupBarrierWaitOp>();
           })
      .def("create_amd_cluster_arrive",
           [](TritonOpBuilder &self) -> void {
             self.create<amdgpu::ClusterBarrierArriveOp>();
           })
      .def("create_amd_cluster_wait",
           [](TritonOpBuilder &self) -> void {
             self.create<amdgpu::ClusterBarrierWaitOp>();
           })
      .def("create_amd_cluster_cta_rank",
           [](TritonOpBuilder &self) -> Value {
             return self.create<ROCDL::ClusterWorkgroupIdXOp>(
                 self.getBuilder().getI32Type());
           })
      .def("create_fence_mbarrier_init_cluster",
           [](TritonOpBuilder &self) -> void {
             self.create<ttng::FenceMBarrierInitReleaseClusterOp>();
           })
      .def(
          "create_tmem_alloc",
          [](TritonOpBuilder &self, std::vector<int64_t> shape,
             Type &elementType, Attribute &encoding, std::optional<Value> alias,
             std::optional<Value> storageAlias) -> mlir::Value {
            auto context = self.getBuilder().getContext();
            auto memorySpace = ttng::TensorMemorySpaceAttr::get(context);
            auto memDesc =
                ttg::MemDescType::get(shape, elementType, encoding, memorySpace,
                                      /*mutableMemory=*/true);
            if (alias)
              return self.create<tlx::LocalAliasOp>(memDesc, *alias);
            else if (storageAlias)
              return self.create<tlx::StorageAliasLocalAllocOp>(memDesc,
                                                                *storageAlias);
            else
              return self.create<ttng::TMEMAllocOp>(memDesc, nullptr);
          },
          py::arg("shape"), py::arg("elementType"), py::arg("encoding"),
          py::arg("alias").none(), py::arg("storageAlias").none())
      .def(
          "create_tmem_load",
          [](TritonOpBuilder &self, Value subView, Attribute &layoutEncoding,
             std::optional<Value> asyncToken, bool userLayout,
             bool noSink) -> mlir::Value {
            auto subViewType = cast<ttg::MemDescType>(subView.getType());

            Attribute physicalEncoding =
                tlx::getEffectiveEncoding(layoutEncoding);
            auto newType = RankedTensorType::get(
                subViewType.getShape(), subViewType.getElementType(),
                tlx::wrapNoVerifyLayout(physicalEncoding));
            ttng::TMEMLoadOp loadOp =
                asyncToken.has_value()
                    ? ttng::TMEMLoadOp::create(
                          self.getBuilder(), self.getLastLoc(), newType, Type(),
                          subView, asyncToken.value())
                    : ttng::TMEMLoadOp::create(self.getBuilder(),
                                               self.getLastLoc(), newType,
                                               subView);
            if (noSink)
              loadOp->setAttr(ttng::kTMemNoSinkAttrName,
                              UnitAttr::get(loadOp.getContext()));
            if (!userLayout)
              return loadOp;
            return createPinnedProducerLayoutBoundary(self, loadOp,
                                                      physicalEncoding);
          },
          py::arg("subView"), py::arg("layoutEncoding"),
          py::arg("asyncToken").none(), py::arg("userLayout") = false,
          py::arg("noSink") = false)
      .def("create_tmem_store",
           [](TritonOpBuilder &self, Value &dst, Value &src) -> void {
             Value pred = self.create<arith::ConstantIntOp>(1, 1);
             self.create<ttng::TMEMStoreOp>(dst, src, pred);
           })
      .def(
          "create_tmem_subslice",
          [](TritonOpBuilder &self, Value &src, int offset, int size,
             int dim) -> mlir::Value {
            // TMEMSubSliceOp::verify() already checks src/dst layouts. Keep
            // these lightweight frontend shape checks close to construction.
            auto srcTy = dyn_cast<triton::gpu::MemDescType>(src.getType());
            assert(srcTy != nullptr && "Expect MemDescType for src");
            auto shape = srcTy.getShape();
            assert(!shape.empty() && "Expect non-empty shape for src");
            int rank = shape.size();
            if (dim < 0)
              dim += rank;
            assert(dim >= 0 && dim < rank && "Invalid dim");
            auto extent = shape[dim];
            assert(offset >= 0 && offset < extent && "Invalid offset");
            assert(size > 0 && size <= extent - offset && "Invalid size");
            if (dim == rank - 1)
              return self.create<ttng::TMEMSubSliceOp>(src, offset, size);
            // Rows of a 2D descriptor (TMEM lanes).
            assert(rank == 2 && "Only 2D descriptors can be sliced by rows");
            return self.create<ttng::TMEMSubSliceOp>(src, offset, size, dim);
          },
          py::arg("src"), py::arg("offset"), py::arg("size"),
          py::arg("dim") = -1)
      .def(
          "create_tcgen5_dot",
          [](TritonOpBuilder &self, mlir::Value &a, mlir::Value &b,
             mlir::Value &d, std::optional<Value> useD,
             std::optional<Value> pred, bool twoCTAs,
             std::vector<Value> mBarriers, bool isAsync) -> void {
            Value predTrue = self.create<arith::ConstantIntOp>(1, 1);
            std::vector<Value> barrierPreds(mBarriers.size(), predTrue);
            auto tokType = self.getBuilder().getType<ttg::AsyncTokenType>();
            self.create<ttng::TCGen5MMAOp>(
                tokType, a, b, d, Value(),
                useD.has_value() ? useD.value() : predTrue /*useD*/,
                pred.has_value() ? pred.value() : predTrue /*pred*/, twoCTAs,
                /*multicast=*/false, ValueRange(mBarriers),
                ValueRange(barrierPreds), isAsync);
          },
          py::arg("a"), py::arg("b"), py::arg("d"), py::arg("useD").none(),
          py::arg("pred").none(), py::arg("twoCTAs"), py::arg("mBarriers"),
          py::arg("isAsync"))
      .def(
          "create_tcgen5_dot_scaled",
          [](TritonOpBuilder &self, Value a, Value b, Value d, Value aScale,
             Value bScale, tt::ScaleDotElemType aType,
             tt::ScaleDotElemType bType, std::optional<Value> useD,
             std::optional<Value> pred, bool twoCTAs,
             std::vector<Value> mBarriers, bool isAsync) -> void {
            Value predTrue = self.create<arith::ConstantIntOp>(1, 1);
            std::vector<Value> barrierPreds(mBarriers.size(), predTrue);
            auto tokType = self.getBuilder().getType<ttg::AsyncTokenType>();
            // assert aScale and bScale are in either smem or tmem
            assert(isa<ttg::MemDescType>(aScale.getType()) &&
                   "Expect MemDescType for aScale");
            assert(isa<ttg::MemDescType>(bScale.getType()) &&
                   "Expect MemDescType for bScale");
            self.create<ttng::TCGen5MMAScaledOp>(
                tokType, a, b, d, Value(), aScale, bScale, aType, bType,
                useD.has_value() ? useD.value() : predTrue /*useD*/,
                pred.has_value() ? pred.value() : predTrue /*pred*/, twoCTAs,
                ValueRange(mBarriers), ValueRange(barrierPreds), isAsync);
          },
          py::arg("a"), py::arg("b"), py::arg("d"), py::arg("aScale"),
          py::arg("bScale"), py::arg("aType"), py::arg("bType"),
          py::arg("useD").none(), py::arg("pred").none(), py::arg("twoCTAs"),
          py::arg("mBarriers"), py::arg("isAsync"))
      .def("create_tcgen05_commit",
           [](TritonOpBuilder &self, Value &barrier, Value &pred) -> void {
             self.create<ttng::TCGen5CommitOp>(barrier, pred,
                                               /*descs=*/ValueRange{});
           })
      .def("create_async_commit_group",
           [](TritonOpBuilder &self,
              std::vector<Value> asyncTokens) -> mlir::Value {
             return self.create<ttg::AsyncCommitGroupOp>(asyncTokens);
           })
      .def("create_async_wait",
           [](TritonOpBuilder &self, std::vector<Value> asyncTokens,
              unsigned pendings) -> mlir::Value {
             return self.create<ttg::AsyncWaitOp>(asyncTokens, pendings);
           })
      .def(
          "create_async_tdm_copy_global_to_local",
          [](TritonOpBuilder &self, Value desc, Value result,
             std::optional<Value> barrier) -> mlir::Value {
            // The op is now pure: tile offsets and predicate are applied to
            // the descriptor beforehand via create_update_tensor_descriptor.
            return self.create<amdgpu::AsyncTDMCopyGlobalToLocalOp>(
                desc, result, barrier.value_or(Value()));
          },
          py::arg("desc"), py::arg("result"), py::arg("barrier").none())
      .def(
          "create_async_tdm_fused_copy_global_to_local",
          [](TritonOpBuilder &self, std::vector<Value> descs,
             std::vector<Value> dests, std::vector<int32_t> warpUsedHints,
             tt::CacheModifier cacheModifier,
             std::vector<Value> multicastMasks) -> mlir::Value {
            auto tokenType = self.getBuilder().getType<ttg::AsyncTokenType>();
            auto hints = self.getBuilder().getDenseI32ArrayAttr(warpUsedHints);
            return self.create<amdgpu::AsyncTDMFusedCopyGlobalToLocalOp>(
                tokenType, descs, dests, multicastMasks, hints, cacheModifier,
                amdgpu::CachePolicyGfx12Attr(), tt::MemSyncScopeAttr());
          },
          py::arg("descs"), py::arg("dests"), py::arg("warpUsedHints"),
          py::arg("cacheModifier") = tt::CacheModifier::NONE,
          py::arg("multicastMasks") = std::vector<Value>{})
      .def(
          "create_async_tdm_copy_local_to_global",
          [](TritonOpBuilder &self, Value desc, Value src,
             std::optional<Value> barrier) {
            self.create<amdgpu::AsyncTDMCopyLocalToGlobalOp>(
                desc, src, barrier.value_or(Value()));
          },
          py::arg("desc"), py::arg("src"), py::arg("barrier").none())
      .def(
          "create_update_tensor_descriptor",
          [](TritonOpBuilder &self, Value desc, std::vector<Value> addOffsets,
             std::vector<Value> setBounds, std::optional<Value> pred,
             bool clampBounds) -> Value {
            Value res = self.create<amdgpu::UpdateTensorDescriptorOp>(
                desc.getType(), desc, ValueRange(addOffsets),
                ValueRange(setBounds), pred.value_or(Value()));
            if (clampBounds)
              res.getDefiningOp()->setAttr("clamp_bounds",
                                           self.getBuilder().getUnitAttr());
            return res;
          },
          py::arg("desc"), py::arg("addOffsets"), py::arg("setBounds"),
          py::arg("pred").none(), py::arg("clampBounds"))
      .def("create_tdm_prefetch",
           [](TritonOpBuilder &self, Value desc, std::vector<Value> indices,
              Value pred, bool speculative) {
             Value pred1 = pred;
             if (auto intTy = dyn_cast<IntegerType>(pred.getType())) {
               if (intTy.getWidth() != 1) {
                 pred1 = self.create<arith::TruncIOp>(
                     self.getBuilder().getI1Type(), pred);
               }
             }
             self.create<amdgpu::TDMPrefetchOp>(desc, indices, pred1,
                                                speculative,
                                                /*returnOffsets=*/nullptr);
           })
      .def("create_async_tdm_wait",
           [](TritonOpBuilder &self, std::vector<Value> asyncTokens,
              unsigned pendings) -> mlir::Value {
             return self.create<amdgpu::AsyncTDMWait>(asyncTokens, pendings);
           })
      .def("create_memdesc_trans",
           [](TritonOpBuilder &self, Value &arg,
              std::vector<int32_t> order) -> mlir::Value {
             return self.create<ttg::MemDescTransOp>(arg, order);
           })
      .def("create_memdesc_reshape",
           [](TritonOpBuilder &self, Value &src,
              std::vector<int64_t> shape) -> mlir::Value {
             Value reshapeSrc = materializeConcreteMemDesc(self, src);
             // The (src, shape) builder only asserts that inference succeeds.
             std::string msg;
             ScopedDiagnosticHandler handler(
                 self.getContext(),
                 [&](Diagnostic &diag) { msg += diag.str(); });
             ttg::MemDescType dstTy;
             if (failed(ttg::MemDescReshapeOp::inferReturnTypes(
                     self.getContext(), self.getLastLoc(),
                     cast<ttg::MemDescType>(reshapeSrc.getType()), shape,
                     dstTy)))
               throw std::runtime_error(msg);
             return self.create<ttg::MemDescReshapeOp>(dstTy, reshapeSrc);
           })
      .def(
          "create_memdesc_reinterpret",
          [](TritonOpBuilder &self, Value &src, Type &newElementType,
             std::vector<int64_t> newShape,
             std::optional<Attribute> newEncoding) -> mlir::Value {
            auto oldType = cast<ttg::MemDescType>(src.getType());
            assert(oldType && "Expect MemDescType for src");
            auto encoding = newEncoding.value_or(oldType.getEncoding());

            auto newType = ttg::MemDescType::get(
                newShape, newElementType, encoding, oldType.getMemorySpace(),
                oldType.getMutableMemory());
            return self.create<ttg::MemDescReinterpretOp>(newType, src);
          },
          py::arg("src"), py::arg("newElementType"), py::arg("newShape"),
          py::arg("newEncoding") = std::nullopt)
      .def("get_dense_i32_array_attr",
           [](TritonOpBuilder &self, std::vector<int32_t> values) -> Attribute {
             return self.getBuilder().getDenseI32ArrayAttr(values);
           })
      .def("get_memdesc_type",
           [](TritonOpBuilder &self, std::vector<int64_t> shape,
              Type &elementType, Attribute &encoding,
              std::string storage) -> Type {
             auto context = self.getBuilder().getContext();
             Attribute memorySpace;
             if (storage == "tmem")
               memorySpace = ttng::TensorMemorySpaceAttr::get(context);
             else if (storage == "smem") {
               memorySpace = ttg::SharedMemorySpaceAttr::get(context);
             } else if (storage == "smemCluster") {
               memorySpace = ttng::SharedClusterMemorySpaceAttr::get(context);
             } else {
               llvm_unreachable("Unknown storage type");
             }
             return ttg::MemDescType::get(shape, elementType, encoding,
                                          memorySpace, /*mutableMemory=*/true);
           })
      .def(
          "create_local_alloc",
          [](TritonOpBuilder &self, std::vector<int64_t> shape,
             Type &elementType, Attribute &encoding, std::optional<Value> alias,
             std::optional<Value> storageAlias) -> mlir::Value {
            auto context = self.getBuilder().getContext();
            auto memorySpace = ttg::SharedMemorySpaceAttr::get(context);
            auto memDesc =
                ttg::MemDescType::get(shape, elementType, encoding, memorySpace,
                                      /*mutableMemory=*/true);
            if (alias)
              return self.create<tlx::LocalAliasOp>(memDesc, *alias);
            else if (storageAlias)
              return self.create<tlx::StorageAliasLocalAllocOp>(memDesc,
                                                                *storageAlias);
            else
              return self.create<ttg::LocalAllocOp>(memDesc);
          },
          py::arg("shape"), py::arg("elementType"), py::arg("encoding"),
          py::arg("alias").none(), py::arg("storageAlias").none())
      .def(
          "create_storage_alias_spec",
          [](TritonOpBuilder &self, const std::string &storage,
             std::optional<int64_t> bufferSizeBytes) -> mlir::Value {
            auto context = self.getBuilder().getContext();

            // Parse storage kind (smemCluster is not allowed)
            tlx::StorageKind storageKind;
            if (storage == "smem") {
              storageKind = tlx::StorageKind::smem;
            } else if (storage == "tmem") {
              storageKind = tlx::StorageKind::tmem;
            } else if (storage == "smemCluster") {
              throw std::invalid_argument("smemCluster storage is not "
                                          "supported for storage_alias_spec");
            } else {
              throw std::invalid_argument("Unknown storage type: " + storage);
            }

            // Create the result type
            auto resultType = tlx::StorageAliasSpecType::get(
                context, storageKind, bufferSizeBytes);

            // Create the attributes
            auto storageAttr = tlx::StorageKindAttr::get(context, storageKind);
            mlir::IntegerAttr bufferSizeAttr = nullptr;
            if (bufferSizeBytes) {
              bufferSizeAttr =
                  self.getBuilder().getI64IntegerAttr(*bufferSizeBytes);
            }
            // buffer_shape is computed by the StorageAliasSizeDefinition pass
            mlir::DenseI64ArrayAttr bufferShapeAttr = nullptr;

            // Create the operation
            return self.create<tlx::StorageAliasSpecOp>(
                resultType, storageAttr, bufferSizeAttr, bufferShapeAttr);
          },
          py::arg("storage"), py::arg("bufferSizeBytes").none())
      .def("create_reuse_group",
           [](TritonOpBuilder &self, const std::vector<mlir::Value> &elements,
              const std::string &groupKind, int64_t groupSize) -> mlir::Value {
             auto context = self.getBuilder().getContext();

             // Parse group kind
             tlx::ReuseGroupKind groupKindEnum;
             if (groupKind == "shared") {
               groupKindEnum = tlx::ReuseGroupKind::shared;
             } else if (groupKind == "distinct") {
               groupKindEnum = tlx::ReuseGroupKind::distinct;
             } else {
               throw std::invalid_argument("Unknown group_kind: " + groupKind +
                                           ", expected 'shared' or 'distinct'");
             }

             // Validate group_size
             if (groupSize < 1) {
               throw std::invalid_argument(
                   "group_size must be a positive integer, got " +
                   std::to_string(groupSize));
             }

             // Create the result type
             auto resultType = tlx::ReuseGroupType::get(context, groupKindEnum);

             // Create the group_kind attribute
             auto groupKindAttr =
                 tlx::ReuseGroupKindAttr::get(context, groupKindEnum);

             // Create the group_size attribute
             auto groupSizeAttr =
                 self.getBuilder().getI64IntegerAttr(groupSize);

             // Create the operation (no storage_alias_spec - that's handled by
             // set_buffer_overlap)
             return self.create<tlx::ReuseGroupOp>(
                 resultType, elements, groupKindAttr, groupSizeAttr);
           })
      .def("create_set_buffer_overlap",
           [](TritonOpBuilder &self, mlir::Value storageAliasSpec,
              mlir::Value overlapDef) -> void {
             // Create the set_buffer_overlap operation
             // This links the storage_alias_spec to the reuse_group tree
             self.create<tlx::SetBufferOverlapOp>(storageAliasSpec, overlapDef);
           })
      // The element type of a CLC response buffer. A CLC response is a 16-byte
      // opaque hardware object, so it is stored as one `ui128` per stage. This
      // is exposed to Python so that `tlx.clc_response_type.to_ir()` rebuilds
      // the exact same memdesc type as `create_alloc_clc_responses` below --
      // any divergence only shows up when a CLC context crosses a `tt.call`
      // (a CLC context passed into a @triton.jit helper), where the callee's
      // parameter type is rebuilt from the frontend type and TTIR verification
      // then fails with a `tt.call` operand type mismatch.
      .def("get_clc_response_element_ty",
           [](TritonOpBuilder &self) -> Type {
             return getCLCResponseElementType(self.getBuilder());
           })
      .def("create_alloc_clc_responses",
           [](TritonOpBuilder &self, int numResponses,
              Attribute clcResEncoding) -> mlir::Value {
             auto context = self.getBuilder().getContext();
             auto memorySpace = ttg::SharedMemorySpaceAttr::get(context);
             auto memDescType = ttg::MemDescType::get(
                 {numResponses}, getCLCResponseElementType(self.getBuilder()),
                 clcResEncoding, memorySpace, /*mutableMemory=*/true);

             mlir::Value bufferViews =
                 self.create<ttg::LocalAllocOp>(memDescType);

             return bufferViews;
           })
      .def("clc_issue",
           [](TritonOpBuilder &self, Value responseAddr, Value mbar) -> void {
             self.create<ttng::AsyncCLCTryCancelOp>(mbar, responseAddr);
           })
      // clc_query: Extract CTA ID (3D) from CLC response.
      //
      // Returns a vector of 3 values {ctaIdX, ctaIdY, ctaIdZ} decoded from the
      // CLC response buffer. The X dimension is offset by cluster_cta_rank()
      // so each CTA gets a unique tile assignment (CTA 0 gets tile N, CTA 1
      // gets tile N+1, etc.). Returns {-1, -1, -1} if no work available.
      //
      // Note: For single-CTA clusters, cluster_cta_rank() returns 0, so the
      // offset is a no-op. This allows the same code path for both cases.
      .def("clc_query",
           [](TritonOpBuilder &self, Value responseAddr) -> std::vector<Value> {
             auto queryOp = self.create<ttng::CLCQueryCancelOp>(responseAddr);
             Value ctaIdX = queryOp.getCtaIdX();
             Value ctaIdY = queryOp.getCtaIdY();
             Value ctaIdZ = queryOp.getCtaIdZ();
             // Always offset X by cluster_cta_rank() - for single CTA, rank=0
             Value ctaRank = self.create<triton::nvgpu::ClusterCTAIdOp>(
                 self.getBuilder().getI32Type());
             Value negOne = self.create<mlir::arith::ConstantIntOp>(-1, 32);
             Value isNegOne = self.create<mlir::arith::CmpIOp>(
                 mlir::arith::CmpIPredicate::eq, ctaIdX, negOne);
             Value offset = self.create<mlir::arith::AddIOp>(ctaIdX, ctaRank);
             ctaIdX =
                 self.create<mlir::arith::SelectOp>(isNegOne, ctaIdX, offset);
             return std::vector<Value>{ctaIdX, ctaIdY, ctaIdZ};
           })
      .def("vote_ballot_sync",
           [](TritonOpBuilder &self, Value mask, Value pred) -> Value {
             auto &builder = self.getBuilder();
             Type predType = pred.getType();

             // Determine result type based on predicate type
             Type resultType;
             if (auto tensorType = dyn_cast<RankedTensorType>(predType)) {
               // For tensor input, return tensor of i32 with same
               // shape/encoding
               resultType = RankedTensorType::get(tensorType.getShape(),
                                                  builder.getI32Type(),
                                                  tensorType.getEncoding());
             } else {
               // Scalar input -> scalar i32 result
               resultType = builder.getI32Type();
             }

             return self.create<ttng::VoteBallotSyncOp>(resultType, mask, pred);
           })
      .def("create_async_TMA_load",
           [](TritonOpBuilder &self, std::vector<Value> &multicastTargets,
              Value desc, std::vector<Value> &coord, Value mbarrier, Value pred,
              Value result, CacheModifier cacheModifier,
              EvictionPolicy evictionPolicy, bool isVolatile,
              bool twoCta) -> void {
             Value multicastTargetBitMask;
             if (multicastTargets.empty()) {
               multicastTargetBitMask = Value();
             } else {
               auto one = self.create<arith::ConstantIntOp>(
                   self.getBuilder().getI32Type(), 1);
               multicastTargetBitMask = self.create<arith::ConstantIntOp>(
                   self.getBuilder().getI32Type(), 0);
               for (auto ctaIdx : multicastTargets) {
                 // activate the bit corresponding to the ctaIdx (e.g. last bit
                 // for idx 0, second last bit for idx 1, etc.)
                 multicastTargetBitMask = self.create<arith::OrIOp>(
                     multicastTargetBitMask,
                     self.create<arith::ShLIOp>(one, ctaIdx));
               }
             }
             bool multicast = !multicastTargets.empty();
             self.create<ttng::AsyncTMACopyGlobalToLocalOp>(
                 multicastTargetBitMask, desc, coord,
                 /*offsets=*/std::vector<Value>{}, mbarrier, result, pred,
                 multicast,
                 buildCachePolicy(self.getBuilder(), cacheModifier,
                                  evictionPolicy),
                 isVolatile, twoCta);
           })
      .def(
          "create_async_TMA_gather",
          [](TritonOpBuilder &self, Value desc, Value xOffsets, Value yOffset,
             Value mbarrier, Value result, Value pred, bool multicast) -> void {
            multicast &=
                ttng::hasCGABroadcast(cast<ttg::MemDescType>(result.getType()));
            self.create<ttng::AsyncTMAGatherOp>(
                desc, xOffsets, yOffset, mbarrier, result, pred, multicast);
          })
      .def("create_async_TMA_scatter",
           [](TritonOpBuilder &self, Value desc, Value xOffsets, Value yOffset,
              Value source) -> void {
             self.create<ttng::AsyncTMAScatterOp>(desc, xOffsets, yOffset,
                                                  source);
           })
      .def("create_async_TMA_prefetch",
           [](TritonOpBuilder &self, Value desc, std::vector<Value> &coord,
              Value pred, EvictionPolicy evictionPolicy) -> void {
             self.create<ttng::AsyncTMAPrefetchOp>(desc, coord, pred,
                                                   evictionPolicy);
           })
      .def(
          "create_prefetch",
          [](TritonOpBuilder &self, Value ptr, std::optional<Value> mask,
             CacheModifier cache) -> void {
            Value maskVal = mask.has_value() ? mask.value() : Value();
            self.create<ttng::PrefetchOp>(ptr, maskVal, cache);
          },
          py::arg("ptr"), py::arg("mask").none(), py::arg("cache"))
      .def("create_prefetch_tensormap",
           [](TritonOpBuilder &self, Value desc) -> void {
             self.create<ttng::PrefetchTensormapOp>(desc);
           })
      .def("create_async_TMA_store",
           [](TritonOpBuilder &self, Value desc, std::vector<Value> &coord,
              Value source, tt::EvictionPolicy evictionPolicy) -> void {
             self.create<ttng::AsyncTMACopyLocalToGlobalOp>(
                 desc, coord, source,
                 buildCachePolicy(self.getBuilder(), tt::CacheModifier::NONE,
                                  evictionPolicy));
           })
      .def("create_async_TMA_reduce",
           [](TritonOpBuilder &self, tt::DescriptorReduceKind kind, Value desc,
              std::vector<Value> &coord, Value source,
              tt::EvictionPolicy evictionPolicy) -> void {
             self.create<ttng::AsyncTMAReduceOp>(kind, desc, coord, source,
                                                 evictionPolicy);
           })
      .def("create_async_TMA_store_wait",
           [](TritonOpBuilder &self, int pendings, bool readOnly) {
             self.create<ttng::TMAStoreWaitOp>(pendings, readOnly);
           })
      .def(
          "create_async_store",
          [](TritonOpBuilder &self, Value src, Value dst, Value size,
             tt::DescriptorReduceKind storeReduce,
             bool storeReduceSigned) -> void {
            self.create<ttng::AsyncStoreOp>(src, dst, size, storeReduce,
                                            storeReduceSigned);
          },
          py::arg("src"), py::arg("dst"), py::arg("size"),
          py::arg("store_reduce") = tt::DescriptorReduceKind::NONE,
          py::arg("store_reduce_signed") = false)
      .def("create_fence_async_shared",
           [](TritonOpBuilder &self, bool bCluster) -> OpState {
             return self.create<ttng::FenceAsyncSharedOp>(bCluster);
           })
      .def("create_threadfence",
           [](TritonOpBuilder &self, const std::string &scope) -> void {
             self.create<ttng::FenceOp>(
                 StringAttr::get(self.getContext(), scope));
           }) // Warp specialize ops
      .def(
          "create_warp_specialize_op",
          [](TritonOpBuilder &self, std::vector<int> partitionNumWarps,
             std::optional<std::vector<int>> requestedRegisters,
             std::optional<int> defaultRequestedRegisters,
             int numPartitionRegions,
             std::optional<std::vector<int>> warpGroupStartIds,
             std::optional<std::vector<int>> partitionNumReplicas)
              -> ttg::WarpSpecializeOp {
            ArrayRef<Type> dummyTypes;
            auto wsOp = self.create<ttg::WarpSpecializeOp>(
                dummyTypes, partitionNumWarps, numPartitionRegions);

            wsOp.setRequestedRegisters(requestedRegisters);
            wsOp.setDefaultRequestedRegisters(defaultRequestedRegisters);
            wsOp.setWarpGroupStartIds(warpGroupStartIds);
            wsOp.setPartitionNumReplicas(partitionNumReplicas);

            return wsOp;
          },
          py::arg("partitionNumWarps"), py::arg("requestedRegisters").none(),
          py::arg("defaultRequestedRegisters").none(),
          py::arg("numPartitionRegions"), py::arg("warpGroupStartIds").none(),
          py::arg("partitionNumReplicas").none() = py::none())
      .def("create_replica_id",
           [](TritonOpBuilder &self) -> Value {
             return self.create<ttg::ReplicaIdOp>();
           })
      .def("create_warp_yield_op",
           [](TritonOpBuilder &self) -> void {
             self.create<ttg::WarpYieldOp>(ValueRange{});
           })
      .def("create_warp_return_op",
           [](TritonOpBuilder &self) -> void {
             self.create<ttg::WarpReturnOp>();
           })
      .def(
          "create_warp_predicate_op",
          [](TritonOpBuilder &self, std::vector<Type> &resultTypes,
             Value predicate, std::vector<Value> &inits,
             bool waveUniform) -> Operation * {
            UnitAttr waveUniformAttr =
                waveUniform ? self.getBuilder().getUnitAttr() : UnitAttr();
            return self.create<ttg::WarpPredicateOp>(resultTypes, predicate,
                                                     inits, waveUniformAttr);
          },
          py::rv_policy::reference)
      .def("create_predicate_yield_op",
           [](TritonOpBuilder &self, std::vector<Value> &values) -> void {
             self.create<ttg::PredicateYieldOp>(values);
           })
      .def(
          "create_async_load",
          [](TritonOpBuilder &self, Value ptrTensor, Value result,
             std::optional<Value> mask, std::optional<Value> other,
             CacheModifier cacheModifier, EvictionPolicy evictionPolicy,
             bool isVolatile, std::optional<Value> bulkSize,
             std::optional<Value> barrier, bool useBulk) -> mlir::Value {
            return self.create<ttg::AsyncCopyGlobalToLocalOp>(
                ptrTensor, result, mask.value_or(Value()),
                other.value_or(Value()), bulkSize.value_or(Value()),
                barrier.value_or(Value()),
                buildCachePolicy(self.getBuilder(), cacheModifier,
                                 evictionPolicy),
                isVolatile, useBulk);
          },
          py::arg("ptrTensor"), py::arg("result"), py::arg("mask").none(),
          py::arg("other").none(), py::arg("cacheModifier"),
          py::arg("evictionPolicy"), py::arg("isVolatile"),
          py::arg("bulkSize").none(), py::arg("barrier").none(),
          py::arg("useBulk"))
      .def("create_clock64",
           [](TritonOpBuilder &self) -> mlir::Value {
             return self.create<triton::gpu::Clock64Op>(
                 self.getBuilder().getIntegerType(64));
           })
      .def("create_thread_id",
           [](TritonOpBuilder &self, unsigned axis) -> mlir::Value {
             static constexpr mlir::gpu::Dimension dims[] = {
                 mlir::gpu::Dimension::x, mlir::gpu::Dimension::y,
                 mlir::gpu::Dimension::z};
             Value threadId = self.create<::mlir::gpu::ThreadIdOp>(
                 self.getBuilder().getIndexType(), dims[axis]);
             threadId = self.create<arith::IndexCastOp>(
                 self.getBuilder().getI32Type(), threadId);
             return threadId;
           })
      .def("create_cond_barrier",
           [](TritonOpBuilder &self, Value pred) -> void {
             // Conditional s_barrier: only lanes with pred==true participate.
             // Deliberately diverges the two warp-halves to phase-shift a
             // hand-rolled ping-pong; caller must pair cond_barrier(pred) with
             // cond_barrier(~pred) so all threads cross the same barrier count.
             self.create<amdgpu::CondBarrierOp>(pred);
           })
      .def("create_workgroup_barrier",
           [](TritonOpBuilder &self) -> void {
             // Fenced full-workgroup barrier: a local (LDS-fenced) ttg.barrier
             // bracketed by SchedBarrier(0) guards so the scheduler cannot
             // hoist operations across the barrier.
             self.create<ROCDL::SchedBarrier>(ROCDL::SchedGroupMask::none);
             self.create<ttg::BarrierOp>(ttg::AddrSpace::Local);
             self.create<ROCDL::SchedBarrier>(ROCDL::SchedGroupMask::none);
           })
      .def("create_cvt_rs",
           [](TritonOpBuilder &self, Value &src, Type &dstType,
              Value rbits) -> Value {
             // Create rounding mode attribute
             auto roundingAttr = tt::RoundingModeAttr::get(
                 self.getContext(), tt::RoundingMode::RS);
             return self.create<FpToFpOp>(dstType, src, rbits, roundingAttr);
           })
      .def("create_cluster_cta_rank",
           [](TritonOpBuilder &self) -> Value {
             // The naming of ClusterCTAIdOp is bad. It actually returns the
             // cluster CTA rank (1D) instead of cluster CTA ID (3D)
             Value rank = self.create<triton::nvgpu::ClusterCTAIdOp>(
                 self.getBuilder().getI32Type());
             return rank;
           })
      .def("create_cluster_size_1d",
           [](TritonOpBuilder &self) -> Value {
             return self.create<ttng::ClusterSize1DOp>(
                 self.getBuilder().getI32Type());
           })
      .def("create_map_to_remote_buffer",
           [](TritonOpBuilder &self, Value &src,
              Value &clusterCTARank) -> Value {
             auto bufferType = cast<ttg::MemDescType>(src.getType());
             assert(
                 isa<ttg::SharedMemorySpaceAttr>(bufferType.getMemorySpace()) &&
                 "Input of MapToRemoteBuffer has to be local SMEM");
             auto newBufferType = ttg::MemDescType::get(
                 bufferType.getShape(), bufferType.getElementType(),
                 bufferType.getEncoding(),
                 ttng::SharedClusterMemorySpaceAttr::get(self.getContext()),
                 bufferType.getMutableMemory(), bufferType.getAllocShape());
             Value remoteBuf = self.create<ttng::MapToRemoteBufferOp>(
                 newBufferType, src, clusterCTARank);
             return remoteBuf;
           })
      .def("create_global_scratch_alloc",
           [](TritonOpBuilder &self, int nbytes, int alignment) -> Value {
             auto ptrType = triton::PointerType::get(
                 self.getBuilder().getI8Type(), triton::PtrAddrSpace::Global);
             return self.create<ttg::GlobalScratchAllocOp>(
                 ptrType, nbytes, alignment, mlir::UnitAttr());
           })
      // Make a tensor descriptor with optional desc_ptr
      .def("create_make_tensor_descriptor",
           [](TritonOpBuilder &self, Value &base, std::vector<Value> &shape,
              std::vector<Value> &strides, Value &descPtr,
              std::vector<int32_t> &tensorShape, bool isSignedInteger,
              tt::PaddingOption paddingOption) -> Value {
             return self.create<tt::MakeTensorDescOp>(
                 base, shape, strides, descPtr, tensorShape, isSignedInteger,
                 paddingOption);
           })
      // AMD buffer ops
      .def(
          "create_buffer_load",
          [](TritonOpBuilder &self, Value ptr, Value offsets,
             std::optional<Value> mask, std::optional<Value> other,
             tt::CacheModifier cache, uint32_t contiguity) -> Value {
            auto offsetsType = cast<RankedTensorType>(offsets.getType());
            auto ptrType = cast<tt::PointerType>(ptr.getType());
            auto resultType = RankedTensorType::get(offsetsType.getShape(),
                                                    ptrType.getPointeeType(),
                                                    offsetsType.getEncoding());
            return self.create<ttag::BufferLoadOp>(
                resultType, ptr, offsets, Value() /*stride*/,
                buildCachePolicy(self.getBuilder(), cache),
                mask.value_or(Value()), other.value_or(Value()), contiguity,
                /*soffset=*/Value(), /*scope=*/tt::MemSyncScopeAttr());
          },
          py::arg("ptr"), py::arg("offsets"), py::arg("mask").none(),
          py::arg("other").none(), py::arg("cache"), py::arg("contiguity"))
      .def(
          "create_buffer_store",
          [](TritonOpBuilder &self, Value storedValue, Value ptr, Value offsets,
             std::optional<Value> mask, tt::CacheModifier cache,
             uint32_t contiguity) -> OpState {
            return self.create<ttag::BufferStoreOp>(
                storedValue, ptr, offsets, Value() /*stride*/,
                buildCachePolicy(self.getBuilder(), cache),
                mask.value_or(Value()), contiguity,
                /*soffset=*/Value(), /*scope=*/tt::MemSyncScopeAttr());
          },
          py::arg("storedValue"), py::arg("ptr"), py::arg("offsets"),
          py::arg("mask").none(), py::arg("cache"), py::arg("contiguity"))
      .def(
          "create_buffer_atomic_rmw",
          [](TritonOpBuilder &self, tt::RMWOp op, Value ptr, Value offsets,
             Value value, tt::MemSemantic sem, tt::MemSyncScope scope,
             std::optional<Value> mask, uint32_t contiguity,
             bool clusterScope) -> Value {
            return self.create<ttag::BufferAtomicRMWOp>(
                value.getType(), op, ptr, offsets, value, Value() /*stride*/,
                sem, scope, mask.value_or(Value()), contiguity, clusterScope);
          },
          py::arg("op"), py::arg("ptr"), py::arg("offsets"), py::arg("value"),
          py::arg("sem"), py::arg("scope"), py::arg("mask").none(),
          py::arg("contiguity"), py::arg("cluster_scope") = false)
      .def(
          "create_buffer_atomic_load",
          [](TritonOpBuilder &self, Value ptr, Value offsets,
             tt::MemSemantic sem, tt::MemSyncScope scope,
             std::optional<Value> mask, bool loadAllLanes) -> Value {
            auto offsetsType = cast<RankedTensorType>(offsets.getType());
            auto ptrType = cast<tt::PointerType>(ptr.getType());
            auto resultType = RankedTensorType::get(offsetsType.getShape(),
                                                    ptrType.getPointeeType(),
                                                    offsetsType.getEncoding());
            return self.create<ttag::BufferAtomicLoadOp>(
                resultType, ptr, offsets, mask.value_or(Value()),
                /*soffset=*/Value(), sem, scope, loadAllLanes);
          },
          py::arg("ptr"), py::arg("offsets"), py::arg("sem"), py::arg("scope"),
          py::arg("mask").none(), py::arg("load_all_lanes") = false)
      .def(
          "create_buffer_load_to_local",
          [](TritonOpBuilder &self, Value dest, Value ptr, Value offsets,
             std::optional<Value> mask, std::optional<Value> other,
             tt::CacheModifier cache, uint32_t contiguity) -> Value {
            return self.create<ttag::BufferLoadToLocalOp>(
                dest, ptr, offsets, mask.value_or(Value()),
                other.value_or(Value()), Value() /*stride*/,
                buildCachePolicy(self.getBuilder(), cache), contiguity,
                /*soffset=*/Value(), /*scope=*/tt::MemSyncScopeAttr());
          },
          py::arg("dest"), py::arg("ptr"), py::arg("offsets"),
          py::arg("mask").none(), py::arg("other").none(), py::arg("cache"),
          py::arg("contiguity"))
      .def("create_assume_uniform",
           [](TritonOpBuilder &self, Value value) -> Value {
             return self.create<ttag::AssumeUniformOp>(value.getType(), value);
           });
}

void init_triton_tlx_passes(py::module_ &m) {
  m.def(
      "add_tlx_propagate_layout",
      [](mlir::PassManager &pm, bool onlyHandPlacedLds) {
        tlx::TlxPropagateLayoutOptions options;
        options.onlyHandPlacedLds = onlyHandPlacedLds;
        pm.addPass(tlx::createTlxPropagateLayout(options));
      },
      py::arg("pm"), py::arg("only_hand_placed_lds") = false);
  ADD_PASS_WRAPPER_0("add_tlx_insert_require_layout",
                     tlx::createTLXInsertRequireLayout);
  ADD_PASS_WRAPPER_0("add_tlx_rewrite_local_alias",
                     tlx::createTLXRewriteLocalAlias);
  ADD_PASS_WRAPPER_0("add_tlx_resolve_placeholder_layouts",
                     tlx::createTLXResolvePlaceholderLayouts);
  ADD_PASS_WRAPPER_0("add_tlx_finalize_user_layouts",
                     tlx::createTLXFinalizeUserLayouts);
  ADD_PASS_WRAPPER_0("add_tlx_print_ttgir_to_tlx",
                     tlx::createTLXPrintTTGIRToTLX);
  ADD_PASS_WRAPPER_0("add_tlx_dump_layout", tlx::createTLXDumpLayout);
  ADD_PASS_WRAPPER_0("add_tlx_storage_alias_lowering",
                     tlx::createTLXStorageAliasLowering);
  // Custom wrapper for TritonTLXFixup to handle cluster_dims as vector
  //  ADD_PASS_WRAPPER_5 cannot handle the clusterDims list
  m.def("add_triton_tlx_fixup",
        [](mlir::PassManager &pm, std::string target, int32_t numWarps,
           int32_t threadsPerWarp, int32_t numCTAs,
           std::vector<int32_t> clusterDims) {
          tlx::TritonTLXFixupOptions options;
          options.target = target;
          options.numWarps = numWarps;
          options.threadsPerWarp = threadsPerWarp;
          options.numCTAs = numCTAs;
          // SmallVector doesn't have operator= for std::vector, use assign()
          options.clusterDims.assign(clusterDims.begin(), clusterDims.end());
          pm.addPass(tlx::createTritonTLXFixup(options));
        });
}

// Mirror of init_plugin_passes (python/src/passes.cc) under tlx_passes, so a
// TLX pipeline can insert an out-of-tree pass without reaching into the core
// `passes.plugin` namespace. loadPlugins() is memoized, so this re-walks the
// already-loaded plugins rather than dlopening anything a second time; the
// pass list is the same one `passes.plugin` exposes.
void init_triton_tlx_plugin_passes(py::module_ &m) {
  for (const auto &plugin : mlir::triton::plugin::loadPlugins()) {
    for (const auto &pass : plugin.listPasses()) {
      std::string wrapped = std::string("add_") + pass.name;
      m.def(
          wrapped.c_str(),
          [pass](mlir::PassManager &pm, std::vector<std::string> args) {
            pass.addPass(&pm, args);
          },
          py::arg("pm"), py::arg("args") = std::vector<std::string>());
    }
  }
}

void init_triton_tlx(py::module_ &m) {
  // load dialects
  m.def("load_dialects", [](mlir::MLIRContext &context) {
    mlir::DialectRegistry registry;
    // ir.load_dialects already registers these, but only because compiler.py
    // happens to call it before backend.load_dialects. Register them here too
    // so a plugin dialect is available on any context TLX is loaded into.
    for (const auto &plugin : mlir::triton::plugin::loadPlugins())
      plugin.registerDialects(registry);
    registry.insert<mlir::triton::tlx::TLXDialect>();
    registry.insert<ttag::TritonAMDGPUDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  auto ir = m.def_submodule("tlx_ir");
  init_triton_tlx_ir(ir);
  auto passes = m.def_submodule("tlx_passes");
  init_triton_tlx_passes(passes);
  auto plugin = passes.def_submodule("plugin");
  init_triton_tlx_plugin_passes(plugin);
}
