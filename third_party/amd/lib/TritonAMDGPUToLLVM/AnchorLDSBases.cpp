#include "TritonAMDGPUToLLVM/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"

#define DEBUG_TYPE "tritonamdgpu-anchor-lds-bases"

using namespace llvm;
using namespace llvm::PatternMatch;

namespace {

// DS instructions take one address VGPR plus an unsigned 16-bit immediate.
constexpr int64_t kDSOffsetLimit = 1 << 16;
// Constants of one anchored base stay this close, leaving room for the small
// offsets that later GEPs add before the access.
constexpr int64_t kWindow = 40000;
// Accesses of 4 bytes or less may become ds_*2addr_b32, whose two offsets are
// 8-bit dword counts, so their anchors cover at most 1020 bytes.
constexpr int64_t kNarrowWindow = 1024;
constexpr unsigned kLDSAddrSpace = 3;

struct Access {
  GetElementPtrInst *gep;
  int64_t offset;
};

// Accesses grouped by LDS global, lane offset, and whether all of them are
// 4 bytes or less.
using GroupKey = std::tuple<GlobalVariable *, Value *, unsigned>;
using AccessGroups = MapVector<GroupKey, SmallVector<Access>>;

} // namespace

// Peel `add nuw %x, C` and `or disjoint %x, C` chains off a lane offset.
static Value *peelConstant(Value *v, int64_t &offset) {
  while (true) {
    Value *x;
    ConstantInt *c;
    if (match(v, m_NUWAdd(m_Value(x), m_ConstantInt(c))) ||
        match(v, m_DisjointOr(m_Value(x), m_ConstantInt(c)))) {
      offset += c->getSExtValue();
      v = x;
      continue;
    }
    return v;
  }
}

// Return true if every user of gep is a load or store of at most 4 bytes.
static bool hasOnlyNarrowUsers(GetElementPtrInst *gep, const DataLayout &dl) {
  return llvm::all_of(gep->users(), [&](User *user) {
    Type *ty = nullptr;
    if (auto *load = dyn_cast<LoadInst>(user))
      ty = load->getType();
    else if (auto *store = dyn_cast<StoreInst>(user))
      ty = store->getValueOperand()->getType();
    return ty && dl.getTypeStoreSize(ty) <= 4;
  });
}

// Add inst to its group if it is an inbounds LDS GEP
// `@global_smem + C + laneOffset` whose constant C does not fit the DS
// immediate.
// TODO: Also anchor non-inbounds GEPs.
static void collectAccess(Instruction &inst, const DataLayout &dl,
                          AccessGroups &groups) {
  auto *gep = dyn_cast<GetElementPtrInst>(&inst);
  if (!gep || !gep->isInBounds() || gep->getAddressSpace() != kLDSAddrSpace ||
      !gep->getSourceElementType()->isIntegerTy(8) || gep->getNumIndices() != 1)
    return;
  APInt baseOffset(dl.getIndexTypeSizeInBits(gep->getType()), 0);
  auto *gv = dyn_cast<GlobalVariable>(
      gep->getPointerOperand()->stripAndAccumulateConstantOffsets(
          dl, baseOffset, /*AllowNonInbounds=*/false));
  Value *index = gep->getOperand(1);
  if (!gv || isa<Constant>(index) || !index->getType()->isIntegerTy(32))
    return;
  int64_t offset = baseOffset.getSExtValue();
  Value *root = peelConstant(index, offset);
  if (offset < kDSOffsetLimit)
    return;
  unsigned narrow = hasOnlyNarrowUsers(gep, dl) ? 1u : 0u;
  groups[{gv, root, narrow}].push_back({gep, offset});
}

// Return where the first anchor of a lane offset goes: right after its
// definition (after the PHIs of its block), or at the function entry when it
// is not an instruction.
static BasicBlock::iterator getFirstAnchorPoint(Value *root, Function &F) {
  auto *rootInst = dyn_cast<Instruction>(root);
  if (!rootInst)
    return F.getEntryBlock().getFirstInsertionPt();
  if (isa<PHINode>(rootInst))
    return rootInst->getParent()->getFirstInsertionPt();
  return std::next(rootInst->getIterator());
}

// Create `freeze(@global_smem + baseOffset + root)` at the builder's position.
// The GEPs are not inbounds: root is not known to be non-negative, so this
// address can be outside @global_smem. Only the final address of each access
// is known to be in bounds.
static Instruction *createAnchor(IRBuilder<> &builder, GlobalVariable *gv,
                                 Value *root, int64_t baseOffset) {
  Type *i8 = builder.getInt8Ty();
  Value *start = builder.CreateGEP(i8, gv, builder.getInt32(baseOffset),
                                   "lds.anchor.start");
  Value *lane = builder.CreateGEP(i8, start, root, "lds.anchor");
  return cast<Instruction>(builder.CreateFreeze(lane, "lds.anchor.fz"));
}

// Rewrite each access of one group as an anchor plus a small constant. Starts
// a new anchor whenever an access is a full window past the current one.
// Anchors are inserted right after the lane offset, then each after the
// previous anchor, since rewritten accesses are erased.
static void anchorGroup(Function &F, const GroupKey &key,
                        SmallVector<Access> &accesses) {
  auto [gv, root, narrow] = key;
  int64_t window = narrow ? kNarrowWindow : kWindow;
  llvm::sort(accesses, [](const Access &a, const Access &b) {
    return a.offset < b.offset;
  });
  Instruction *anchor = nullptr;
  int64_t baseOffset = 0;
  for (Access &access : accesses) {
    if (!anchor || access.offset - baseOffset >= window) {
      IRBuilder<> builder(F.getContext());
      builder.SetInsertPoint(anchor ? std::next(anchor->getIterator())
                                    : getFirstAnchorPoint(root, F));
      baseOffset = access.offset;
      anchor = createAnchor(builder, gv, root, baseOffset);
    }
    IRBuilder<> builder(access.gep);
    // Not inbounds, since the anchor may be out of bounds.
    Value *replacement =
        builder.CreateGEP(builder.getInt8Ty(), anchor,
                          builder.getInt32(access.offset - baseOffset));
    replacement->takeName(access.gep);
    access.gep->replaceAllUsesWith(replacement);
    access.gep->eraseFromParent();
  }
}

// Rewrite LDS accesses `@global_smem + C + laneOffset` whose constant C does
// not fit the 16-bit DS immediate. For each lane offset, compute
// `@global_smem + base + laneOffset` once, right after the lane offset is
// defined, and rewrite each access as that base plus `C - base`, which fits
// the immediate. One base serves all constants within kWindow above it.
//
// Without this, CodeGenPrepare sinks each address next to its access, inside
// the loop, to fold it into the addressing mode; for a large C the fold fails
// and every iteration recomputes the address with a VALU add. The base is
// frozen because CodeGenPrepare does not look through `freeze`.
//
// Before, with %lane defined outside the loop:
//   loop:
//     %off = add nuw i32 %lane, 2176
//     %p = getelementptr inbounds i8, ptr addrspace(3) getelementptr inbounds
//            (i8, ptr addrspace(3) @global_smem, i32 69632), i32 %off
//     %v = load <4 x i32>, ptr addrspace(3) %p
//
// After:
//     %lds.anchor = getelementptr i8, ptr addrspace(3) getelementptr
//            (i8, ptr addrspace(3) @global_smem, i32 69632), i32 %lane
//     %lds.anchor.fz = freeze ptr addrspace(3) %lds.anchor
//   loop:
//     %p = getelementptr i8, ptr addrspace(3) %lds.anchor.fz, i32 2176
//     %v = load <4 x i32>, ptr addrspace(3) %p
static bool anchorLDSBases(Function &F) {
  const DataLayout &dl = F.getDataLayout();
  AccessGroups groups;
  for (Instruction &inst : instructions(F))
    collectAccess(inst, dl, groups);
  for (auto &[key, accesses] : groups)
    anchorGroup(F, key, accesses);
  return !groups.empty();
}

namespace mlir::triton::AMD {
bool runAnchorLDSBasesPass(llvm::Function &F) {
  bool changed = anchorLDSBases(F);
  assert(!llvm::verifyFunction(F) &&
         "expected function to verify successfully");
  return changed;
}
} // namespace mlir::triton::AMD
