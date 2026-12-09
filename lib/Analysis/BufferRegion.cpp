#include "triton/Analysis/BufferRegion.h"

#include <limits>
#include <optional>

#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/MathExtras.h"

namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

using namespace mlir;

namespace {
// TODO: move to Utility.cpp/unify with TritonInstrument/Utility.cpp
FailureOr<SmallVector<uint32_t, 2>>
getAllocationOffsets(ttg::LocalAllocOp op, Allocation *allocation) {
  if (allocation) {
    SmallVector<uint32_t, 2> offsets;
    for (auto id : allocation->getBufferIds(op.getResult()))
      offsets.push_back(allocation->getOffset(id));
    assert(!offsets.empty() && "shared allocation must have allocated buffers");
    return offsets;
  }
  auto offsetAttr = op->getAttr("allocation.offset");
  if (!offsetAttr) {
    op.emitError("ConcurrencySanitizer should run after "
                 "AllocateSharedMemory pass");
    return failure();
  }
  SmallVector<uint32_t, 2> offsets;
  if (auto array = dyn_cast<ArrayAttr>(offsetAttr))
    for (Attribute offset : array)
      offsets.push_back(cast<IntegerAttr>(offset).getInt());
  else
    offsets.push_back(cast<IntegerAttr>(offsetAttr).getInt());
  return offsets;
}

SmallVector<uint32_t, 2> advancePartitionBases(ArrayRef<uint32_t> bases,
                                               uint32_t offset) {
  return llvm::to_vector<2>(llvm::map_range(bases, [=](uint32_t base) {
    uint64_t advanced = static_cast<uint64_t>(base) + offset;
    assert(advanced <= std::numeric_limits<uint32_t>::max());
    return static_cast<uint32_t>(advanced);
  }));
}

uint64_t getAllocationOffset(ttng::TMEMAllocOp op) {
  auto colOffsetAttr = op->getAttr("tensor_memory_col_offset");
  auto rowOffsetAttr = op->getAttr("tensor_memory_row_offset");
  if (!colOffsetAttr || !rowOffsetAttr) {
    llvm::report_fatal_error(
        "ConcurrencySanitizer should run after AllocateSharedMemory and "
        "TensorMemoryAllocation pass.");
  }
  int colOffset = cast<IntegerAttr>(colOffsetAttr).getInt();
  int rowOffset = cast<IntegerAttr>(rowOffsetAttr).getInt();
  return colOffset | (rowOffset << 16);
}

// An NPOT view is the leading box of its pow2 alloc shape: each NPOT extent
// takes ceil(log2) bits of the inverse. Flag off, the pow2 alloc shape is the
// shape.
bool hasNpotLayoutExtent(ArrayRef<int64_t> layoutShape) {
  return !llvm::equal(ttg::getNpotPow2AllocShape(layoutShape), layoutShape);
}

// Flag on, the allocator places an NPOT tile on the pow2 alloc shape that its
// layout is built on, so the tile's views have exact regions.
bool isNpotPow2Allocation(ttg::MemDescType ty) {
  auto tile = ttg::dropPipeliningDim(ty.getAllocShape(), ty.getEncoding());
  SmallVector<int64_t> physical =
      ttg::getAllocationShapePerCTA(ty.getEncoding(), tile);
  return !llvm::all_of(tile, llvm::isPowerOf2_64) &&
         llvm::all_of(physical, llvm::isPowerOf2_64) &&
         llvm::equal(physical, ttg::getNpotPow2AllocShape(tile));
}

// Flag on, the allocator gives a dense NPOT tile exactly product(tile)
// elements; a radix-2 dense layout keeps the bit-walk regions exact.
bool isNpotDenseAllocation(ttg::MemDescType ty) {
  auto tile = ttg::dropPipeliningDim(ty.getAllocShape(), ty.getEncoding());
  if (!hasNpotLayoutExtent(tile))
    return false;
  FailureOr<triton::LinearLayout> dense =
      ttg::getNpotDenseSharedLayout(ty.getEncoding(), tile);
  return succeeded(dense) && dense->isRadix2();
}

uint32_t applySharedPadding(uint32_t byteOffset, ttg::MemDescType ty) {
  auto padded = ttg::getPaddedEncoding(ty.getEncoding());
  if (!padded)
    return byteOffset;
  uint64_t elementSize = getIntOrFloatOrPtrBitWidth(ty.getElementType()) / 8;
  uint64_t elementOffset = byteOffset / elementSize;
  uint64_t paddedOffset =
      (padded.getPaddedSize({static_cast<int64_t>(elementOffset + 1)}) - 1) *
          elementSize +
      byteOffset % elementSize;
  assert(paddedOffset <= std::numeric_limits<uint32_t>::max());
  return static_cast<uint32_t>(paddedOffset);
}

uint32_t getMemDescStorageOffset(ttg::MemDescType ty, unsigned index);

using MemDescFootprint = SmallVector<triton::BufferRegion::CTAAddresses, 2>;

triton::AddressSet &getAddressesForCTA(MemDescFootprint &footprint,
                                       uint32_t cta) {
  auto it = llvm::partition_point(
      footprint, [cta](const auto &entry) { return entry.first < cta; });
  if (it == footprint.end() || it->first != cta)
    it = footprint.insert(it, triton::BufferRegion::CTAAddresses{cta, {}});
  return it->second;
}

MemDescFootprint getMemDescAddresses(
    uint32_t storageBase, uint32_t affineOffset, ttg::MemDescType ty,
    llvm::DenseMap<std::pair<Type, uint32_t>, MemDescFootprint> *cache =
        nullptr,
    ArrayRef<uint32_t> partitionBases = {}, uint32_t affinePartitionOffset = 0,
    uint32_t affineCTAOffset = 0) {
  bool isTmem = isa<ttng::TensorMemorySpaceAttr>(ty.getMemorySpace());
  auto collectPages = [&]() {
    ttg::MemDescType pageTy =
        ty.cloneWith(ty.getShape().drop_front(), ty.getElementType());
    MemDescFootprint footprint;
    for (int64_t page = 0; page < ty.getDimSize(0); ++page) {
      uint32_t pageOffset = getMemDescStorageOffset(pageTy, page);
      MemDescFootprint pageFootprint = getMemDescAddresses(
          storageBase + pageOffset, affineOffset, pageTy, /*cache=*/nullptr,
          advancePartitionBases(partitionBases, pageOffset),
          affinePartitionOffset, affineCTAOffset);
      for (const auto &[cta, addresses] : pageFootprint)
        getAddressesForCTA(footprint, cta).insert(addresses);
    }
    return footprint;
  };
  if (cast<ttg::LayoutEncodingTrait>(ty.getEncoding()).getRank() !=
      ty.getRank())
    return collectPages();
  if (cache && partitionBases.empty()) {
    auto [found, inserted] =
        cache->try_emplace(std::make_pair(Type(ty), affineOffset));
    if (inserted)
      found->second = getMemDescAddresses(0, affineOffset, ty);
    MemDescFootprint footprint;
    for (const auto &[cta, addresses] : found->second)
      getAddressesForCTA(footprint, cta ^ affineCTAOffset) =
          addresses.translated(storageBase);
    return footprint;
  }
  triton::LinearLayout layout = ttg::toLinearLayoutIgnoringPadding(
      ttg::dropPipeliningDim(ty.getAllocShape(), ty.getEncoding()),
      ty.getEncoding());
  if (llvm::size(layout.getOutDimNames()) != ty.getRank())
    return collectPages();
  triton::LinearLayout inverse = layout.pseudoinvert();
  MLIRContext *ctx = ty.getContext();
  SmallVector<StringAttr> dims = triton::standardOutDimNames(ctx, ty.getRank());
  ArrayRef<int64_t> shape = ty.getShape();
  uint64_t numPoints = product(shape);
  bool npotView = hasNpotLayoutExtent(shape);
  // An NPOT view walks the Gray code of its pow2 alloc shape and keeps only the
  // points whose coordinates lie inside the logical box.
  auto isInsideBox = [&](uint64_t index) {
    uint64_t gray = index ^ (index >> 1);
    for (int64_t dimSize : shape) {
      unsigned numBits = llvm::Log2_64_Ceil(dimSize);
      if (static_cast<int64_t>(gray & ((uint64_t{1} << numBits) - 1)) >=
          dimSize)
        return false;
      gray >>= numBits;
    }
    return true;
  };
  uint32_t bitWidth = getIntOrFloatOrPtrBitWidth(ty.getElementType());

  StringAttr offsetName = StringAttr::get(ctx, "offset");
  StringAttr blockName = StringAttr::get(ctx, "block");
  StringAttr partitionName = StringAttr::get(ctx, "partition");
  StringAttr rowName = StringAttr::get(ctx, "row");
  StringAttr colName = StringAttr::get(ctx, "col");

  MemDescFootprint footprint;
  auto addPhysicalAddress = [&](uint32_t offset, uint32_t row, uint32_t col,
                                uint32_t partition, uint32_t block) {
    uint32_t cta = block ^ affineCTAOffset;
    auto &addresses = getAddressesForCTA(footprint, cta);
    if (isTmem) {
      uint64_t bitBegin = static_cast<uint64_t>(col) * bitWidth;
      uint32_t firstWord = bitBegin / 32;
      uint32_t lastWord = llvm::divideCeil(bitBegin + bitWidth, uint64_t{32});
      uint32_t relative = (row << 16) | firstWord;
      uint64_t begin =
          static_cast<uint64_t>(storageBase) + affineOffset + relative;
      for (uint32_t word = firstWord; word < lastWord; ++word) {
        uint64_t address = begin + (word - firstWord);
        assert(address <= std::numeric_limits<uint32_t>::max());
        addresses.set(address);
      }
    } else {
      uint32_t base = storageBase;
      if (!partitionBases.empty())
        base = partitionBases[partition ^ affinePartitionOffset];
      uint32_t relative = offset * (bitWidth / 8);
      uint32_t combined = affineOffset ^ relative;
      uint64_t begin =
          static_cast<uint64_t>(base) + applySharedPadding(combined, ty);
      for (uint32_t byte = 0; byte < bitWidth / 8; ++byte) {
        assert(begin + byte <= std::numeric_limits<uint32_t>::max());
        addresses.set(begin + byte);
      }
    }
  };

  struct PhysicalBasis {
    uint32_t offset = 0;
    uint32_t row = 0;
    uint32_t col = 0;
    uint32_t partition = 0;
    uint32_t block = 0;
  };
  SmallVector<PhysicalBasis> bases;
  for (auto [dim, dimSize] : llvm::zip_equal(dims, shape)) {
    unsigned numBits =
        npotView ? llvm::Log2_64_Ceil(dimSize) : llvm::Log2_64(dimSize);
    for (unsigned bit = 0; bit < numBits; ++bit) {
      auto basis = [&, dim = dim](StringAttr name) {
        return inverse.hasOutDim(name)
                   ? static_cast<uint32_t>(inverse.getBasis(dim, bit, name))
                   : 0;
      };
      uint32_t block = basis(blockName);
      bases.push_back({basis(offsetName), basis(rowName), basis(colName),
                       basis(partitionName), block});
    }
  }
  // Include storage reserved by zero allocation bases, but not bases excluded
  // by the subview. The pseudoinverse above selects only one representative.
  for (StringAttr dim : layout.getInDimNames()) {
    uint32_t zeroBits = (layout.getInDimSize(dim) - 1) &
                        ~triton::getInputBasisMask(layout, dim, dims);
    // A zero row-16 basis leaves half of each warp's rows unallocated.
    if (dim == rowName)
      zeroBits &= ~uint32_t{16};
    for (; zeroBits; zeroBits &= zeroBits - 1) {
      uint32_t bit = uint32_t{1} << llvm::countr_zero(zeroBits);
      bases.push_back({dim == offsetName ? bit : 0, dim == rowName ? bit : 0,
                       dim == colName ? bit : 0, 0,
                       dim == blockName ? bit : 0});
      numPoints *= 2;
    }
  }

  if (npotView)
    numPoints = uint64_t{1} << bases.size();

  PhysicalBasis physical;
  for (uint64_t index = 0; index < numPoints; ++index) {
    if (index != 0) {
      const PhysicalBasis &basis = bases[llvm::countr_zero(index)];
      physical.offset ^= basis.offset;
      physical.row ^= basis.row;
      physical.col ^= basis.col;
      physical.partition ^= basis.partition;
      physical.block ^= basis.block;
    }
    if (npotView && !isInsideBox(index))
      continue;
    addPhysicalAddress(physical.offset, physical.row, physical.col,
                       physical.partition, physical.block);
  }
  return footprint;
}

uint32_t getMemDescStorageOffset(ttg::MemDescType ty, unsigned index) {
  if (isa<ttng::TensorMemorySpaceAttr>(ty.getMemorySpace()))
    return index * ttng::getTmemAllocSizes(ty).numCols;
  // A pow2 or dense allocation's pages are strided as memdesc_index lowers
  // them.
  uint64_t stageElems =
      isNpotPow2Allocation(ty) || isNpotDenseAllocation(ty)
          ? ttg::getAllocationElems(
                ty.getEncoding(),
                ttg::dropPipeliningDim(ty.getAllocShape(), ty.getEncoding()))
          : ttg::getAllocationElems(ty.getEncoding(), ty.getShape(),
                                    ty.getAllocShape());
  uint64_t elementSize = getIntOrFloatOrPtrBitWidth(ty.getElementType()) / 8;
  uint64_t byteOffset = static_cast<uint64_t>(index) * stageElems * elementSize;
  uint64_t offset = applySharedPadding(byteOffset, ty);
  assert(offset <= std::numeric_limits<uint32_t>::max() &&
         "memdesc index offset exceeds 32-bit range");
  return static_cast<uint32_t>(offset);
}

// toLinearLayout asserts that every dim is a power of two
// (LinearLayoutConversions.cpp). BufferRegion only ever passes it the
// allocation shape with pipelining dims dropped
// (dropPipeliningDim(allocShape, encoding)), so a leading NPOT stage or page
// dim never reaches the assert: pipelined kernels legitimately use NPOT
// logical shapes (e.g. memdesc<3x32x32> subviews or multibuffered
// memdesc<5x1x2x1x2x256xi8> allocs) whose layout-relevant suffix is still all
// powers of two. Degrade to Unknown only when the dims that actually reach
// toLinearLayout are NPOT. Padded encodings take the paddedLinearLayout path
// and distributed encodings bypass the assert, so neither needs the guard.
bool reachesNPOTLinearLayoutAssert(Type type) {
  auto ty = cast<ttg::MemDescType>(type);
  auto encoding = ty.getEncoding();
  if (isa<ttg::DistributedEncodingTrait>(encoding) ||
      ttg::isPaddedEncoding(encoding))
    return false;
  return !llvm::all_of(ttg::dropPipeliningDim(ty.getAllocShape(), encoding),
                       llvm::isPowerOf2_64) &&
         !isNpotPow2Allocation(ty) && !isNpotDenseAllocation(ty);
}

struct MemDescSubsliceOffsets {
  uint32_t storageOffset = 0;
  uint32_t byteOffset = 0;
  uint32_t partitionOffset = 0;
  uint32_t ctaOffset = 0;
};

MemDescSubsliceOffsets
getMemDescSubsliceUnpaddedOffsets(ttg::MemDescSubsliceOp op) {
  auto srcTy = op.getSrc().getType();
  auto offsets = op.getOffsets();
  if (offsets.empty())
    return MemDescSubsliceOffsets{};

  Attribute encoding = srcTy.getEncoding();
  auto layoutOffsets = ttg::dropPipeliningDim(offsets, encoding);
  auto layoutRank = layoutOffsets.size();
  mlir::triton::LinearLayout layout = ttg::toLinearLayoutIgnoringPadding(srcTy);

  MLIRContext *ctx = op->getContext();
  SmallVector<StringAttr> dimNames =
      mlir::triton::standardOutDimNames(ctx, layoutRank);
  SmallVector<std::pair<StringAttr, int32_t>> logicalOffsets;
  logicalOffsets.reserve(layoutRank);
  for (auto &&[dimName, offset] : llvm::zip_equal(dimNames, layoutOffsets))
    logicalOffsets.emplace_back(dimName, static_cast<int32_t>(offset));

  StringAttr offsetDim = StringAttr::get(ctx, "offset");
  StringAttr blockDim = StringAttr::get(ctx, "block");
  StringAttr partitionDim = StringAttr::get(ctx, "partition");
  mlir::triton::LinearLayout inverse = layout.pseudoinvert();
  auto mapped = inverse.apply(logicalOffsets);
  uint64_t elementOffset = 0;
  uint32_t blockOffset = 0;
  uint32_t partitionOffset = 0;
  for (auto [dim, offset] : mapped) {
    if (dim == offsetDim)
      elementOffset = static_cast<uint32_t>(offset);
    else if (dim == blockDim)
      blockOffset = static_cast<uint32_t>(offset);
    else if (dim == partitionDim)
      partitionOffset = static_cast<uint32_t>(offset);
  }
  uint64_t storageElementOffset = 0;
  if (offsets.size() != layoutRank) {
    uint64_t stride = ttg::getAllocationElems(
        encoding, ttg::dropPipeliningDim(srcTy.getAllocShape(), encoding));
    // The pipeline prefix advances every physical base by addition. Only the
    // layout-ranked suffix composes by XOR; nested prefix offsets may carry.
    // Padded pipeline subslices are rejected by the verifier.
    storageElementOffset = static_cast<uint64_t>(offsets.front()) * stride;
  }

  uint64_t elementSizeBytes =
      getIntOrFloatOrPtrBitWidth(srcTy.getElementType()) / 8;
  assert(elementSizeBytes > 0 && "element size must be non-zero");
  uint64_t storageOffset = storageElementOffset * elementSizeBytes;
  uint64_t byteOffset = elementOffset * elementSizeBytes;
  assert(storageOffset <= std::numeric_limits<uint32_t>::max() &&
         "memdesc_subslice storage offset exceeds 32-bit range");
  assert(byteOffset <= std::numeric_limits<uint32_t>::max() &&
         "memdesc_subslice byte offset exceeds 32-bit range");
  return MemDescSubsliceOffsets{static_cast<uint32_t>(storageOffset),
                                static_cast<uint32_t>(byteOffset),
                                partitionOffset, blockOffset};
}

} // namespace

namespace mlir::triton {

AddressSet AddressSet::fromRange(uint32_t begin, uint32_t length) {
  uint64_t end = static_cast<uint64_t>(begin) + length;
  assert(end <= std::numeric_limits<uint32_t>::max() &&
         "address range exceeds 32-bit address space");
  AddressSet result;
  for (uint64_t address = begin; address < end; ++address)
    result.set(address);
  return result;
}

void AddressSet::set(uint32_t address) { addresses.set(address); }

void AddressSet::insert(const AddressSet &other) {
  addresses |= other.addresses;
}

AddressSet AddressSet::intersection(const AddressSet &other) const {
  AddressSet result = *this;
  result.addresses &= other.addresses;
  return result;
}

void AddressSet::subtract(const AddressSet &other) {
  addresses.intersectWithComplement(other.addresses);
}

bool AddressSet::intersects(const AddressSet &other) const {
  return addresses.intersects(other.addresses);
}

bool AddressSet::contains(const AddressSet &other) const {
  return addresses.contains(other.addresses);
}

AddressSet AddressSet::translated(uint32_t delta) const {
  AddressSet result;
  for (uint32_t address : addresses) {
    uint64_t translated = static_cast<uint64_t>(address) + delta;
    assert(translated <= std::numeric_limits<uint32_t>::max() &&
           "translated address set exceeds 32-bit address space");
    result.set(translated);
  }
  return result;
}

// Hash every equality field, including the exact address sets.
size_t BufferRegionView::hash() const {
  if (cachedHash)
    return *cachedHash;
  auto hash = llvm::hash_combine(
      allocationFrame, region.baseOffset, region.length, storageBase,
      affineOffset, affinePartitionOffset, affineCTAOffset, allocation,
      llvm::hash_combine_range(partitionBases.begin(), partitionBases.end()));
  for (const auto &[cta, addresses] : region.ctaAddresses)
    hash = llvm::hash_combine(
        hash, cta,
        llvm::hash_combine_range(addresses.begin(), addresses.end()));
  cachedHash = hash;
  return *cachedHash;
}

BufferRegionView
BufferRegionView::translated(uint32_t offset,
                             uint32_t newAllocationFrame) const {
  BufferRegion translatedRegion = region;
  translatedRegion.baseOffset += offset;
  for (auto &[cta, addresses] : translatedRegion.ctaAddresses)
    addresses = addresses.translated(offset);
  auto translatedBases = partitionBases;
  for (uint32_t &base : translatedBases)
    base += offset;
  return {std::move(translatedRegion),
          storageBase + offset,
          affineOffset,
          std::move(translatedBases),
          affinePartitionOffset,
          affineCTAOffset,
          newAllocationFrame,
          allocation};
}

BufferStatePlan createBufferStatePlan(ArrayRef<BufferRegion> regions,
                                      bool includeUnknown) {
  BufferStatePlan plan;
  plan.regionMasks.resize(regions.size());

  SmallVector<AddressSet> projectedAddresses(regions.size());
  for (auto [region, projected] : llvm::zip(regions, projectedAddresses))
    for (const auto &[cta, addresses] : region.ctaAddresses)
      projected.insert(addresses);

  llvm::SmallBitVector assigned(regions.size());
  SmallVector<SmallVector<unsigned>> components;
  for (unsigned first = 0; first < regions.size(); ++first) {
    if (assigned.test(first) || projectedAddresses[first].empty())
      continue;
    SmallVector<unsigned> component;
    SmallVector<unsigned> worklist = {first};
    assigned.set(first);
    while (!worklist.empty()) {
      unsigned current = worklist.pop_back_val();
      component.push_back(current);
      for (unsigned candidate = 0; candidate < regions.size(); ++candidate) {
        if (assigned.test(candidate) || !projectedAddresses[current].intersects(
                                            projectedAddresses[candidate]))
          continue;
        assigned.set(candidate);
        worklist.push_back(candidate);
      }
    }
    llvm::sort(component);
    components.push_back(std::move(component));
  }

  struct ComponentPlan {
    SmallVector<unsigned> regionIds;
    SmallVector<llvm::SmallBitVector> atomMemberships;
  };
  using Atom = std::pair<AddressSet, llvm::SmallBitVector>;
  SmallVector<ComponentPlan> componentPlans;
  for (const SmallVector<unsigned> &component : components) {
    SmallVector<Atom> atoms;
    for (auto [localId, regionId] : llvm::enumerate(component)) {
      AddressSet uncovered = projectedAddresses[regionId];
      for (size_t atomId = 0, atomCount = atoms.size();
           atomId < atomCount && !uncovered.empty(); ++atomId) {
        auto &[addresses, atomMembership] = atoms[atomId];
        AddressSet overlap = addresses.intersection(uncovered);
        if (overlap.empty())
          continue;

        uncovered.subtract(overlap);
        if (addresses == overlap) {
          atomMembership.set(localId);
          continue;
        }

        llvm::SmallBitVector membership = atomMembership;
        membership.set(localId);
        addresses.subtract(overlap);
        atoms.push_back({std::move(overlap), std::move(membership)});
      }

      if (!uncovered.empty()) {
        llvm::SmallBitVector membership(component.size());
        membership.set(localId);
        atoms.push_back({std::move(uncovered), std::move(membership)});
      }
    }

    // Preserve the original lane order by each atom's first address.
    llvm::sort(atoms, llvm::less_first());

    SmallVector<llvm::SmallBitVector> atomMemberships;
    atomMemberships.reserve(atoms.size());
    for (Atom &atom : atoms)
      atomMemberships.push_back(std::move(atom.second));

    plan.numLanes += atomMemberships.size();
    componentPlans.push_back({component, std::move(atomMemberships)});
  }

  if (includeUnknown)
    plan.unknownMask = llvm::SmallBitVector(++plan.numLanes, true);

  for (llvm::SmallBitVector &mask : plan.regionMasks)
    mask.resize(plan.numLanes);

  unsigned laneBegin = 0;
  for (const ComponentPlan &componentPlan : componentPlans) {
    for (auto [atomId, membership] :
         llvm::enumerate(componentPlan.atomMemberships)) {
      unsigned lane = laneBegin + atomId;
      for (auto [localId, regionId] :
           llvm::enumerate(componentPlan.regionIds)) {
        if (!membership.test(localId))
          continue;
        plan.regionMasks[regionId].set(lane);
      }
    }

    laneBegin += componentPlan.atomMemberships.size();
  }
  assert(laneBegin + includeUnknown == plan.numLanes);
  return plan;
}

unsigned getMemDescSize(ttg::MemDescType ty) {
  auto encoding = ty.getEncoding();
  auto shape = ttg::dropPipeliningDim(ty.getShape(), encoding);
  auto allocShape = ttg::dropPipeliningDim(ty.getAllocShape(), encoding);
  uint64_t stages = product(ty.getShape().drop_back(shape.size()));

  if (isa<ttng::TensorMemorySpaceAttr>(ty.getMemorySpace())) {
    if (stages == 1)
      return ttng::getTmemAllocSizes(ty).numCols;
    uint32_t stageCols =
        ttng::getTMemSubSliceOffset(ty, /*offset=*/1, /*dim=*/0);
    return (stages - 1) * stageCols +
           ttng::getTmemAllocSizes(ty).numCols / stages;
  }
  assert(isa<ttg::SharedMemorySpaceAttr>(ty.getMemorySpace()) &&
         "Unsupported memory space");
  unsigned elSize = getIntOrFloatOrPtrBitWidth(ty.getElementType()) / 8;
  if (auto padded = ttg::getPaddedEncoding(encoding)) {
    uint64_t logicalElements = product(ttg::getShapePerCTA(ty));
    return padded.getPaddedSize({static_cast<int64_t>(logicalElements)}) *
           elSize;
  }

  auto allocation = ttg::toLinearLayoutIgnoringPadding(allocShape, encoding);
  auto view = allocation.pseudoinvert();
  auto logicalDims = llvm::to_vector(view.getInDimNames());
  bool npotView = hasNpotLayoutExtent(shape);
  for (auto [dim, size] : llvm::zip_equal(logicalDims, shape))
    view = view.resizeInDim(dim, npotView ? llvm::PowerOf2Ceil(size) : size);
  auto offsetDim = StringAttr::get(ty.getContext(), "offset");
  // Zero physical bases are still owned by the allocation and its subviews.
  uint64_t zeroMask = (allocation.getInDimSize(offsetDim) - 1) &
                      ~getInputBasisMask(allocation, offsetDim, logicalDims);
  uint64_t viewSpan =
      (getOutputBasisMask(view, logicalDims, offsetDim) | zeroMask) + 1;
  // A densely mapped NPOT tile is allocated without the rest of its cover.
  uint64_t stageElems = allocation.getInDimSize(offsetDim);
  if (hasNpotLayoutExtent(allocShape) &&
      succeeded(ttg::getNpotDenseSharedLayout(encoding, allocShape)))
    stageElems = product(allocShape);
  return ((stages - 1) * stageElems + std::min(viewSpan, stageElems)) * elSize;
}

BufferRegionView
BufferRegionAnalysis::getAllocView(Value allocation, uint32_t storageBase,
                                   ArrayRef<uint32_t> partitionBases) {
  Operation *op = allocation.getDefiningOp();
  // TMEM allocation assigns module-wide addresses; only shared allocations
  // need a per-function frame and translation by a call's shared-memory offset.
  auto memory = cast<ttg::MemDescType>(allocation.getType());
  uint32_t allocationFrame =
      isa<ttng::TensorMemorySpaceAttr>(memory.getMemorySpace())
          ? getOperationId(op->getParentOfType<ModuleOp>())
          : getOperationId(op->getParentOfType<FunctionOpInterface>());
  return getSubView(allocation.getType(), {{},
                                           storageBase,
                                           0,
                                           llvm::to_vector<2>(partitionBases),
                                           0,
                                           0,
                                           allocationFrame,
                                           op});
}

std::optional<BufferRegionView>
BufferRegionAnalysis::getWholeAllocView(Value allocationValue,
                                        ArrayRef<uint32_t> offsets) {
  Operation *op = allocationValue.getDefiningOp();
  if (offsets.size() != 1)
    return std::nullopt;
  uint64_t size;
  if (Allocation *allocation = getAllocation(op)) {
    SmallVector<Allocation::BufferId> ids =
        allocation->getBufferIds(allocationValue);
    if (ids.size() != 1)
      return std::nullopt;
    size = allocation->getAllocatedSize(ids.front());
  } else {
    // Without a module allocation the offset comes from `allocation.offset`;
    // size the buffer the way the allocator does.
    auto ty = cast<ttg::MemDescType>(allocationValue.getType());
    if (isa<ttg::PartitionedSharedEncodingAttr>(ty.getEncoding()))
      return std::nullopt;
    int64_t numElems =
        ttg::getAllocationElems(ty.getEncoding(), ty.getAllocShape());
    if (auto padded = ttg::getPaddedEncoding(ty.getEncoding()))
      numElems = padded.getPaddedSize({numElems});
    size = numElems * getIntOrFloatOrPtrBitWidth(ty.getElementType()) / 8;
  }
  assert(size <= std::numeric_limits<uint32_t>::max());
  uint32_t length = static_cast<uint32_t>(size);
  BufferRegion region;
  region.baseOffset = offsets.front();
  region.length = length;
  AddressSet addresses = AddressSet::fromRange(offsets.front(), length);
  unsigned numCTAs = ttg::lookupNumCTAs(op);
  for (unsigned cta = 0; cta < numCTAs; ++cta)
    region.ctaAddresses.emplace_back(cta, addresses);
  return BufferRegionView(
      std::move(region), offsets.front(), /*affineOffset=*/0,
      /*partitionBases=*/{},
      /*affinePartitionOffset=*/0, /*affineCTAOffset=*/0,
      getOperationId(op->getParentOfType<FunctionOpInterface>()), op);
}

BufferRegionView
BufferRegionAnalysis::getSubView(Type type, const BufferRegionView &view,
                                 uint32_t storageOffset, uint32_t byteOffset,
                                 uint32_t partitionOffset, uint32_t ctaOffset) {
  auto ty = cast<ttg::MemDescType>(type);
  uint64_t wideStorageBase =
      static_cast<uint64_t>(view.storageBase) + storageOffset;
  assert(wideStorageBase <= std::numeric_limits<uint32_t>::max());
  uint32_t storageBase = static_cast<uint32_t>(wideStorageBase);
  SmallVector<uint32_t, 2> partitionBases =
      advancePartitionBases(view.partitionBases, storageOffset);
  uint32_t affineOffset;
  if (isa<ttng::TensorMemorySpaceAttr>(ty.getMemorySpace())) {
    uint64_t wideAffineOffset =
        static_cast<uint64_t>(view.affineOffset) + byteOffset;
    assert(wideAffineOffset <= std::numeric_limits<uint32_t>::max());
    affineOffset = static_cast<uint32_t>(wideAffineOffset);
  } else {
    affineOffset = view.affineOffset ^ byteOffset;
  }
  uint32_t affinePartitionOffset = view.affinePartitionOffset ^ partitionOffset;
  uint32_t affineCTAOffset = view.affineCTAOffset ^ ctaOffset;
  MemDescFootprint footprint = getMemDescAddresses(
      storageBase, affineOffset, ty, &footprintCache, partitionBases,
      affinePartitionOffset, affineCTAOffset);
  uint32_t runtimeStorageBase = partitionBases.empty()
                                    ? storageBase
                                    : partitionBases[affinePartitionOffset];
  uint64_t wideBaseOffset =
      static_cast<uint64_t>(runtimeStorageBase) +
      (isa<ttng::TensorMemorySpaceAttr>(ty.getMemorySpace())
           ? affineOffset
           : applySharedPadding(affineOffset, ty));
  assert(wideBaseOffset <= std::numeric_limits<uint32_t>::max());
  uint32_t baseOffset = static_cast<uint32_t>(wideBaseOffset);
  return {{baseOffset, getMemDescSize(ty), std::move(footprint)},
          storageBase,
          affineOffset,
          std::move(partitionBases),
          affinePartitionOffset,
          affineCTAOffset,
          view.allocationFrame,
          view.allocation};
}

LogicalResult BufferRegionAnalysis::initialize(Operation *top) {
  top->walk([&](Operation *operation) {
    if (isa<ModuleOp, FunctionOpInterface, CallOpInterface>(operation))
      operationInterner.insert(operation);
  });

  // Mark all warp-specialize partitions as live.
  if (failed(Base::initialize(top)))
    return failure();

  top->walk([&](ttg::WarpSpecializeOp wsOp) {
    for (Region *region : wsOp.getPartitionRegions()) {
      if (region->empty())
        continue;
      Block &entry = region->front();
      auto *exec =
          getOrCreate<dataflow::Executable>(getProgramPointBefore(&entry));
      propagateIfChanged(exec, exec->setToLive());
    }
  });
  return success();
}

bool mayOverlap(const BufferRegionFootprint *lhs,
                const BufferRegionFootprint *rhs) {
  if (!lhs || !rhs || !lhs->memorySpace || !rhs->memorySpace)
    return true;
  if (lhs->memorySpace != rhs->memorySpace)
    return false;
  const RegionInfo &left = lhs->regionInfo;
  const RegionInfo &right = rhs->regionInfo;
  if (left.kind != RegionInfo::Kind::Exact || left.views.empty() ||
      right.kind != RegionInfo::Kind::Exact || right.views.empty())
    return true;
  return llvm::any_of(left.views, [&](const BufferRegionView &a) {
    return llvm::any_of(right.views, [&](const BufferRegionView &b) {
      bool sameFrame =
          a.allocationFrame && a.allocationFrame == b.allocationFrame;
      return !sameFrame || a.region.intersects(b.region);
    });
  });
}

const BufferRegionFootprint *
BufferRegionAnalysis::getFootprint(Value value,
                                   FunctionOpInterface allocationFrame) {
  auto memory = dyn_cast<ttg::MemDescType>(value.getType());
  if (!memory)
    return nullptr;
  auto [it, inserted] = valueFootprints.try_emplace(value);
  if (inserted) {
    const RegionInfo &info = getRegionInfo(value);
    if (info.kind == RegionInfo::Kind::Exact && !info.views.empty())
      it->second = std::make_unique<BufferRegionFootprint>(
          BufferRegionFootprint{memory.getMemorySpace(), info});
  }
  const auto *footprint = it->second.get();
  if (footprint && allocationFrame &&
      llvm::any_of(footprint->regionInfo.views, [&](const auto &view) {
        return view.allocationFrame != getOperationId(allocationFrame);
      }))
    return nullptr;
  return footprint;
}

const BufferRegionFootprint *
BufferRegionAnalysis::getScratchFootprint(Operation *op) {
  auto [it, inserted] = scratchFootprints.try_emplace(op);
  if (!inserted)
    return it->second.get();

  uint32_t base, length;
  if (auto *allocation = getAllocation(op)) {
    auto id = allocation->getBufferId(op);
    if (id == Allocation::InvalidBufferId)
      return nullptr;
    base = allocation->getOffset(id);
    length = allocation->getAllocatedSize(id);
  } else {
    auto offset = op->getAttrOfType<IntegerAttr>("allocation.offset");
    auto size = op->getAttrOfType<IntegerAttr>("allocation.size");
    if (!offset || !size)
      return nullptr;
    base = offset.getInt();
    length = size.getInt();
  }
  BufferRegion region{base, length};
  uint32_t allocationFrame =
      getOperationId(op->getParentOfType<FunctionOpInterface>());
  AddressSet addresses = AddressSet::fromRange(base, length);
  unsigned numCTAs = ttg::lookupNumCTAs(op);
  uint32_t broadcastMask = getAtomicScratchBroadcastMask(op).value_or(0);
  for (unsigned cta = 0; cta < numCTAs; ++cta)
    if (!(cta & broadcastMask))
      region.ctaAddresses.emplace_back(cta, addresses);
  it->second = std::make_unique<BufferRegionFootprint>(BufferRegionFootprint{
      ttg::SharedMemorySpaceAttr::get(op->getContext()),
      RegionInfo({{std::move(region), base, 0, {}, 0, 0, allocationFrame}})});
  return it->second.get();
}

const BufferRegionFootprint *BufferRegionAnalysis::translateToCallsite(
    const BufferRegionFootprint *footprint, CallOpInterface call,
    FunctionOpInterface callee) {
  if (!footprint)
    return nullptr;
  uint32_t calleeFrame = getOperationId(callee);
  if (llvm::none_of(footprint->regionInfo.views, [&](const auto &view) {
        return view.allocationFrame == calleeFrame;
      }))
    return footprint;
  auto [it, inserted] =
      callsiteFootprints.try_emplace({footprint, call.getOperation()});
  if (inserted) {
    uint32_t callerFrame =
        getOperationId(call->getParentOfType<FunctionOpInterface>());
    uint32_t offset = getCallOffset(call);
    RegionInfo info(RegionInfo::ViewList{});
    for (const BufferRegionView &view : footprint->regionInfo.views)
      info.views.insert(view.allocationFrame == calleeFrame
                            ? view.translated(offset, callerFrame)
                            : view);
    it->second = std::make_unique<BufferRegionFootprint>(
        BufferRegionFootprint{footprint->memorySpace, std::move(info)});
  }
  return it->second.get();
}

Allocation *BufferRegionAnalysis::getAllocation(Operation *op) const {
  if (!moduleAllocation)
    return nullptr;
  auto *allocation =
      moduleAllocation->getFuncData(op->getParentOfType<FunctionOpInterface>());
  assert(allocation && "function allocation must be available");
  return allocation;
}

uint32_t BufferRegionAnalysis::getCallOffset(CallOpInterface call) const {
  if (auto *allocation = getAllocation(call)) {
    auto id = allocation->getBufferId(call);
    return id == Allocation::InvalidBufferId ? 0 : allocation->getOffset(id);
  }
  auto offset = call->getAttrOfType<IntegerAttr>("allocation.offset");
  return offset ? offset.getInt() : 0;
}

LogicalResult BufferRegionAnalysis::visitOperation(
    Operation *op,
    llvm::ArrayRef<const dataflow::Lattice<RegionInfo> *> operands,
    llvm::ArrayRef<dataflow::Lattice<RegionInfo> *> results) {
  RegionInfo regionInfo(RegionInfo::ViewList{});
  auto propagateRegions = [&](const RegionInfo &info) {
    for (auto *result : results)
      propagateIfChanged(result, result->join(info));
    return success();
  };
  if (auto localAllocOp = dyn_cast<ttg::LocalAllocOp>(op)) {
    // Descriptor views preserve memory space, so shared origins cannot
    // contribute to a tensor-memory footprint.
    if (mode == Mode::TensorMemoryOnly)
      return propagateRegions(RegionInfo::getPessimisticValueState());
    FailureOr<SmallVector<uint32_t, 2>> offsets =
        getAllocationOffsets(localAllocOp, getAllocation(op));
    if (failed(offsets))
      return failure();
    if (reachesNPOTLinearLayoutAssert(localAllocOp.getResult().getType())) {
      // No linear layout describes this shape, but the allocation's bytes are
      // known: cover all of them rather than all of shared memory. Views
      // derived from it with power-of-two shapes (e.g. one mbarrier of a
      // three-slot ring) still get exact footprints.
      std::optional<BufferRegionView> whole =
          getWholeAllocView(localAllocOp.getResult(), *offsets);
      if (!whole)
        return propagateRegions(RegionInfo::getPessimisticValueState());
      regionInfo.views.insert(std::move(*whole));
      return propagateRegions(regionInfo);
    }
    ArrayRef<uint32_t> partitionBases = offsets->size() > 1
                                            ? ArrayRef<uint32_t>(*offsets)
                                            : ArrayRef<uint32_t>();
    regionInfo.views.insert(getAllocView(localAllocOp.getResult(),
                                         offsets->front(), partitionBases));
    return propagateRegions(regionInfo);
  }
  if (auto tmemAllocOp = dyn_cast<ttng::TMEMAllocOp>(op)) {
    uint64_t storageBase = getAllocationOffset(tmemAllocOp);
    assert(storageBase <= std::numeric_limits<uint32_t>::max());
    if (reachesNPOTLinearLayoutAssert(tmemAllocOp.getResult().getType()))
      return propagateRegions(RegionInfo::getPessimisticValueState());
    regionInfo.views.insert(getAllocView(tmemAllocOp.getResult(),
                                         static_cast<uint32_t>(storageBase)));
    return propagateRegions(regionInfo);
  }
  if (auto memdescIndexOp = dyn_cast<ttg::MemDescIndexOp>(op)) {
    const RegionInfo &in = operands[0]->getValue();
    if (in.isUnknown())
      return propagateRegions(in);
    if (reachesNPOTLinearLayoutAssert(memdescIndexOp.getType()))
      return propagateRegions(RegionInfo::getPessimisticValueState());
    int numSubBuffers =
        cast<ttg::MemDescType>(memdescIndexOp.getSrc().getType()).getShape()[0];
    int firstSubBuffer = 0;
    int endSubBuffer = numSubBuffers;
    APInt constantIndex;
    if (matchPattern(memdescIndexOp.getIndex(),
                     m_ConstantInt(&constantIndex))) {
      int64_t index = constantIndex.getSExtValue();
      firstSubBuffer = index;
      endSubBuffer = index + 1;
    }
    for (const BufferRegionView &view : in.views) {
      for (int i = firstSubBuffer; i < endSubBuffer; ++i) {
        uint32_t stageOffset =
            getMemDescStorageOffset(memdescIndexOp.getType(), i);
        regionInfo.views.insert(
            getSubView(memdescIndexOp.getType(), view, stageOffset));
      }
    }

    return propagateRegions(regionInfo);
  }
  if (auto memdescSubsliceOp = dyn_cast<ttg::MemDescSubsliceOp>(op)) {
    const RegionInfo &in = operands[0]->getValue();
    if (in.isUnknown())
      return propagateRegions(in);
    if (reachesNPOTLinearLayoutAssert(memdescSubsliceOp.getSrc().getType()) ||
        reachesNPOTLinearLayoutAssert(memdescSubsliceOp.getType()))
      return propagateRegions(RegionInfo::getPessimisticValueState());
    MemDescSubsliceOffsets relativeOffset =
        getMemDescSubsliceUnpaddedOffsets(memdescSubsliceOp);
    for (const BufferRegionView &view : in.views)
      regionInfo.views.insert(
          getSubView(memdescSubsliceOp.getType(), view,
                     relativeOffset.storageOffset, relativeOffset.byteOffset,
                     relativeOffset.partitionOffset, relativeOffset.ctaOffset));
    return propagateRegions(regionInfo);
  }
  if (isa<ttg::MemDescDynamicSubsliceOp>(op)) {
    // The runtime offset prevents selecting one exact affine region.  Keep
    // the source allocation's regions so alias and membar analyses remain
    // conservative without degrading every shared-memory access to unknown.
    return propagateRegions(operands[0]->getValue());
  }
  if (auto tmemSubsliceOp = dyn_cast<ttng::TMEMSubSliceOp>(op)) {
    const RegionInfo &in = operands[0]->getValue();
    if (in.isUnknown())
      return propagateRegions(in);
    if (reachesNPOTLinearLayoutAssert(tmemSubsliceOp.getSrc().getType()) ||
        reachesNPOTLinearLayoutAssert(tmemSubsliceOp.getType()))
      return propagateRegions(RegionInfo::getPessimisticValueState());
    uint32_t relativeOffset = ttng::getTMemSubSliceOffset(
        tmemSubsliceOp.getSrc().getType(), tmemSubsliceOp.getOffset(),
        tmemSubsliceOp.getDim());
    for (const BufferRegionView &view : in.views)
      regionInfo.views.insert(getSubView(tmemSubsliceOp.getType(), view,
                                         /*storageOffset=*/0, relativeOffset));
    return propagateRegions(regionInfo);
  }
  if (auto selectOp = dyn_cast<arith::SelectOp>(op)) {
    if (isa<ttg::MemDescType>(selectOp.getType())) {
      regionInfo =
          RegionInfo::join(operands[1]->getValue(), operands[2]->getValue());
      return propagateRegions(regionInfo);
    }
  }
  if (auto reinterpretOp = dyn_cast<ttg::MemDescReinterpretOp>(op)) {
    const RegionInfo &in = operands[0]->getValue();
    if (in.isUnknown())
      return propagateRegions(in);
    if (reachesNPOTLinearLayoutAssert(reinterpretOp.getType()))
      return propagateRegions(RegionInfo::getPessimisticValueState());
    for (const BufferRegionView &view : in.views)
      regionInfo.views.insert(getSubView(reinterpretOp.getType(), view));
    return propagateRegions(regionInfo);
  }
  if (isa<ttg::MemDescTransOp, ttg::MemDescReshapeOp>(op))
    return propagateRegions(operands[0]->getValue());
  if (isa<ttng::WarpGroupDotWaitOp>(op)) {
    for (auto [operand, result] : llvm::zip_equal(operands, results))
      propagateIfChanged(result, result->join(operand->getValue()));
    return success();
  }
  for (auto [result, lattice] : llvm::zip_equal(op->getResults(), results)) {
    if (isa<ttg::MemDescType>(result.getType()))
      propagateIfChanged(
          lattice, lattice->join(RegionInfo::getPessimisticValueState(result)));
  }
  return success();
}

void BufferRegionAnalysis::calculateUsedBufferRegions(Operation *op) {
  op->walk([&](Operation *op) {
    for (const MemoryAccess &access : getMemoryAccesses(op)) {
      const RegionInfo &regionInfo =
          getLatticeElement(access.value)->getValue();
      auto addRegions = [&](RegionType regionType) {
        if (regionInfo.isUnknown())
          usedUnknownBufferRegions[regionType] = true;
        for (const BufferRegionView &view : regionInfo.views)
          usedBufferRegions[regionType].insert(view.region);
      };

      auto type = dyn_cast<ttg::MemDescType>(access.value.getType());
      if (!type)
        continue;
      bool isTensorMemory =
          isa<ttng::TensorMemorySpaceAttr>(type.getMemorySpace());
      addRegions(isTensorMemory ? TENSOR_MEMORY : SHARED_MEMORY);
      if (auto barrierOp = dyn_cast<ttg::MBarrierOpInterface>(op))
        if (llvm::is_contained(barrierOp.getBarriers(), access.value))
          addRegions(BARRIER);
    }
  });
}

SmallVector<MemoryAccess> getMemoryAccesses(Operation *op,
                                            std::optional<ttg::SharedKind> kind,
                                            std::optional<RW> rw) {
  SmallVector<MemoryAccess> accesses;
  auto memoryEffects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memoryEffects)
    return accesses;

  SmallVector<MemoryEffects::EffectInstance> effects;
  memoryEffects.getEffects(effects);
  for (const MemoryEffects::EffectInstance &effect : effects) {
    bool isWrite = isa<MemoryEffects::Write>(effect.getEffect());
    bool isRead = isa<MemoryEffects::Read>(effect.getEffect());
    if (!isWrite && !isRead)
      continue;
    if (rw && (*rw == RW::Read ? !isRead : !isWrite))
      continue;
    Value value = effect.getValue();
    if (!value || !isa<ttg::MemDescType>(value.getType()))
      continue;

    std::optional<ttg::SharedKind> sharedKind;
    if (auto shared = dyn_cast<ttg::SharedMemoryEffect>(&effect))
      sharedKind = shared.getKind();
    else if (!isa<ttng::TensorMemory>(effect.getResource()))
      continue;
    if (kind && sharedKind != kind)
      continue;

    auto existing = llvm::find_if(accesses, [&](const MemoryAccess &access) {
      return access.value == value && access.sharedKind == sharedKind;
    });
    if (existing == accesses.end())
      accesses.push_back({value, isWrite, isRead, sharedKind});
    else {
      existing->isWrite |= isWrite;
      existing->isRead |= isRead;
    }
  }
  return accesses;
}

bool hasSharedAccess(Operation *op, std::optional<ttg::SharedKind> kind,
                     std::optional<RW> rw) {
  return llvm::any_of(
      getMemoryAccesses(op, kind, rw),
      [](const MemoryAccess &access) { return access.isShared(); });
}

} // namespace mlir::triton
