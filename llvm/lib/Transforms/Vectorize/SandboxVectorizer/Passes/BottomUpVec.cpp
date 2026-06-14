//===- BottomUpVec.cpp - Bottom-up vectorizer pass
//-------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Vectorize/SandboxVectorizer/Passes/BottomUpVec.h"
#include "llvm/SandboxIR/Function.h"
#include "llvm/SandboxIR/Instruction.h"
#include "llvm/SandboxIR/Module.h"
#include "llvm/SandboxIR/Region.h"
#include "llvm/SandboxIR/Utils.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/Debug.h"

namespace llvm {

static constexpr unsigned long StopAtDisabled =
    std::numeric_limits<unsigned long>::max();

static cl::opt<unsigned long>
    StopAt("sbvec-stop-at", cl::init(StopAtDisabled), cl::Hidden,
           cl::desc("Vectorize if the invocation count is < than this. 0 "
                    "disables vectorization."));

static constexpr unsigned long StopBundleDisabled =
    std::numeric_limits<unsigned long>::max();

static cl::opt<unsigned long>
    BottomUpStopBundle("sbvec-stop-bndl", cl::init(StopBundleDisabled),
                       cl::Hidden,
                       cl::desc("Vectorize up to this many bundles."));

#ifndef NDEBUG
static cl::opt<bool>
    AlwaysVerify("sbvec-always-verify", cl::init(false), cl::Hidden,
                 cl::desc("Helps find bugs by verifying the IR whenever "
                          "we emit new instructions (*very* expensive)."));
#endif // NDEBUG
} // namespace llvm

namespace llvm::sandboxir {

Value *BottomUpVec::createVectorInstr(ArrayRef<Value *> Bndl,
                                      ArrayRef<Value *> Operands) {
  assert(all_of(Bndl, [](auto *V) { return isa<Instruction>(V); }) &&
         "Expect Instructions!");
  auto &Ctx = Bndl[0]->getContext();

  Type *ScalarTy = VecUtils::getElementType(Utils::getExpectedType(Bndl[0]));
  auto *VecTy = VecUtils::getWideType(ScalarTy, VecUtils::getNumLanes(Bndl));

  BasicBlock::iterator WhereIt =
      getInsertPointAfterInstrs(Bndl, cast<Instruction>(Bndl[0])->getParent());

  auto Opcode = cast<Instruction>(Bndl[0])->getOpcode();
  Value *NewI = nullptr;
  switch (Opcode) {
  case Instruction::Opcode::ZExt:
  case Instruction::Opcode::SExt:
  case Instruction::Opcode::FPToUI:
  case Instruction::Opcode::FPToSI:
  case Instruction::Opcode::FPExt:
  case Instruction::Opcode::PtrToInt:
  case Instruction::Opcode::IntToPtr:
  case Instruction::Opcode::SIToFP:
  case Instruction::Opcode::UIToFP:
  case Instruction::Opcode::Trunc:
  case Instruction::Opcode::FPTrunc:
  case Instruction::Opcode::BitCast: {
    assert(Operands.size() == 1u && "Casts are unary!");
    NewI = CastInst::create(VecTy, Opcode, Operands[0], WhereIt, Ctx, "VCast");
    break;
  }
  case Instruction::Opcode::FCmp:
  case Instruction::Opcode::ICmp: {
    auto Pred = cast<CmpInst>(Bndl[0])->getPredicate();
    assert(all_of(drop_begin(Bndl),
                  [Pred](auto *SBV) {
                    return cast<CmpInst>(SBV)->getPredicate() == Pred;
                  }) &&
           "Expected same predicate across bundle.");
    NewI =
        CmpInst::create(Pred, Operands[0], Operands[1], WhereIt, Ctx, "VCmp");
    break;
  }
  case Instruction::Opcode::Select: {
    NewI = SelectInst::create(Operands[0], Operands[1], Operands[2], WhereIt,
                              Ctx, "Vec");
    break;
  }
  case Instruction::Opcode::FNeg: {
    auto *UOp0 = cast<UnaryOperator>(Bndl[0]);
    auto OpC = UOp0->getOpcode();
    NewI = UnaryOperator::createWithCopiedFlags(OpC, Operands[0], UOp0, WhereIt,
                                                Ctx, "Vec");
    break;
  }
  case Instruction::Opcode::Add:
  case Instruction::Opcode::FAdd:
  case Instruction::Opcode::Sub:
  case Instruction::Opcode::FSub:
  case Instruction::Opcode::Mul:
  case Instruction::Opcode::FMul:
  case Instruction::Opcode::UDiv:
  case Instruction::Opcode::SDiv:
  case Instruction::Opcode::FDiv:
  case Instruction::Opcode::URem:
  case Instruction::Opcode::SRem:
  case Instruction::Opcode::FRem:
  case Instruction::Opcode::Shl:
  case Instruction::Opcode::LShr:
  case Instruction::Opcode::AShr:
  case Instruction::Opcode::And:
  case Instruction::Opcode::Or:
  case Instruction::Opcode::Xor: {
    auto *BinOp0 = cast<BinaryOperator>(Bndl[0]);
    auto *LHS = Operands[0];
    auto *RHS = Operands[1];
    NewI = BinaryOperator::createWithCopiedFlags(BinOp0->getOpcode(), LHS, RHS,
                                                 BinOp0, WhereIt, Ctx, "Vec");
    break;
  }
  case Instruction::Opcode::Load: {
    auto *Ld0 = cast<LoadInst>(Bndl[0]);
    Value *Ptr = Ld0->getPointerOperand();
    NewI = LoadInst::create(VecTy, Ptr, Ld0->getAlign(), WhereIt, Ctx, "VecL");
    break;
  }
  case Instruction::Opcode::Store: {
    auto Align = cast<StoreInst>(Bndl[0])->getAlign();
    Value *Val = Operands[0];
    Value *Ptr = Operands[1];
    NewI = StoreInst::create(Val, Ptr, Align, WhereIt, Ctx);
    break;
  }
  case Instruction::Opcode::UncondBr:
  case Instruction::Opcode::CondBr:
  case Instruction::Opcode::Ret:
  case Instruction::Opcode::PHI:
  case Instruction::Opcode::AddrSpaceCast:
  case Instruction::Opcode::Call:
  case Instruction::Opcode::GetElementPtr:
    llvm_unreachable("Unimplemented");
    break;
  default:
    llvm_unreachable("Unimplemented");
    break;
  }
  return NewI;
}

Value *BottomUpVec::createShuffle(Value *VecOp, const ShuffleMask &Mask,
                                  BasicBlock *UserBB) {
  BasicBlock::iterator WhereIt = getInsertPointAfterInstrs({VecOp}, UserBB);
  return ShuffleVectorInst::create(VecOp, VecOp, Mask, WhereIt,
                                   VecOp->getContext(), "VShuf");
}

Value *BottomUpVec::createPack(ArrayRef<Value *> ToPack, BasicBlock *UserBB) {
  BasicBlock::iterator WhereIt = getInsertPointAfterInstrs(ToPack, UserBB);

  Type *ScalarTy = VecUtils::getCommonScalarType(ToPack);
  unsigned Lanes = VecUtils::getNumLanes(ToPack);
  Type *VecTy = VecUtils::getWideType(ScalarTy, Lanes);

  Value *LastInsert = PoisonValue::get(VecTy);
  Context &Ctx = ToPack[0]->getContext();
  unsigned InsertIdx = 0;

  for (Value *Elm : ToPack) {
    if (Elm->getType()->isVectorTy()) {
      unsigned NumElms =
          cast<FixedVectorType>(Elm->getType())->getNumElements();
      for (auto ExtrLane : seq<int>(0, NumElms)) {
        Constant *ExtrLaneC =
            ConstantInt::getSigned(Type::getInt32Ty(Ctx), ExtrLane);
        auto *ExtrI =
            ExtractElementInst::create(Elm, ExtrLaneC, WhereIt, Ctx, "VPack");
        if (!isa<Constant>(ExtrI))
          WhereIt = std::next(cast<Instruction>(ExtrI)->getIterator());
        Constant *InsertLaneC =
            ConstantInt::getSigned(Type::getInt32Ty(Ctx), InsertIdx++);
        LastInsert = InsertElementInst::create(LastInsert, ExtrI, InsertLaneC,
                                               WhereIt, Ctx, "VPack");
        if (!isa<Constant>(LastInsert))
          WhereIt = std::next(cast<Instruction>(LastInsert)->getIterator());
      }
    } else {
      Constant *InsertLaneC =
          ConstantInt::getSigned(Type::getInt32Ty(Ctx), InsertIdx++);
      LastInsert = InsertElementInst::create(LastInsert, Elm, InsertLaneC,
                                             WhereIt, Ctx, "VPack");
      if (!isa<Constant>(LastInsert))
        WhereIt = std::next(cast<Instruction>(LastInsert)->getIterator());
    }
  }
  return LastInsert;
}

void BottomUpVec::collectPotentiallyDeadInstrs(ArrayRef<Value *> Bndl) {
  for (Value *V : Bndl)
    DeadInstrCandidates.insert(cast<Instruction>(V));
  auto Opcode = cast<Instruction>(Bndl[0])->getOpcode();
  switch (Opcode) {
  case Instruction::Opcode::Load: {
    for (Value *V : drop_begin(Bndl))
      if (auto *Ptr =
              dyn_cast<Instruction>(cast<LoadInst>(V)->getPointerOperand()))
        DeadInstrCandidates.insert(Ptr);
    break;
  }
  case Instruction::Opcode::Store: {
    for (Value *V : drop_begin(Bndl))
      if (auto *Ptr =
              dyn_cast<Instruction>(cast<StoreInst>(V)->getPointerOperand()))
        DeadInstrCandidates.insert(Ptr);
    break;
  }
  default:
    break;
  }
}

void BottomUpVec::tryEraseDeadInstrs(StringRef PassName) {
  DenseMap<BasicBlock *, SmallVector<Instruction *>> SortedDeadInstrCandidates;
  for (auto *DeadI : DeadInstrCandidates)
    SortedDeadInstrCandidates[DeadI->getParent()].push_back(DeadI);
  for (auto &Pair : SortedDeadInstrCandidates)
    sort(Pair.second,
         [](Instruction *I1, Instruction *I2) { return I1->comesBefore(I2); });
  for (const auto &Pair : SortedDeadInstrCandidates) {
    for (Instruction *I : reverse(Pair.second)) {
      if (I->hasNUses(0)) {
        LLVM_DEBUG(dbgs() << PassName << "Erase dead: " << *I << "\n");
        I->eraseFromParent();
      }
    }
  }
  DeadInstrCandidates.clear();
}

void BottomUpVec::emitUnpacksForExternalUses(ArrayRef<Value *> Bndl,
                                             Value *Vec) {
  BasicBlock::iterator WhereIt;
  if (auto *VecI = dyn_cast<Instruction>(Vec)) {
    WhereIt = std::next(VecI->getIterator());
  } else {
    // If Vec is a constant then it should be safe to emit the unpacks at the
    // top of the block.
    // Note: Extracts from constants are usually folded to constants.
    assert(isa<Constant>(Vec) && "Expected constant!");
    assert(isa<Instruction>(Bndl[0]) &&
           "A widened Bndl should contain instrs!");
    BasicBlock *BB = cast<Instruction>(Bndl[0])->getParent();
    WhereIt =
        BB->empty()
            ? BB->begin()
            : std::next(
                  VecUtils::getLastPHIOrSelf(&*BB->begin())->getIterator());
  }

  for (auto [Lane, Elm] : VecUtils::enumerateLanes(Bndl)) {
    for (User *U : Elm->users()) {
      // Skip users that we just vectorized.
      if (IMaps->isVectorized(U))
        continue;
      auto *LastUnpackV = VecUtils::unpack(Vec, Elm->getType(), Lane, WhereIt);
      Elm->replaceAllUsesWith(LastUnpackV);
    }
  }
}

Action *BottomUpVec::vectorizeRec(ArrayRef<Value *> Bndl,
                                  ArrayRef<Value *> UserBndl, unsigned Depth,
                                  LegalityAnalysis &Legality) {
  LLVM_DEBUG(dbgs() << DEBUG_PREFIX << "canVectorize() Bundle:\n";
             VecUtils::dump(Bndl));

  const LegalityResult &LegalityRes = [&]() -> const LegalityResult & {
    if (Direction == VecDirection::BottomUp) {
      bool StopForDebug = DebugBndlCnt++ >= BottomUpStopBundle &&
                          BottomUpStopBundle != StopBundleDisabled;
      if (StopForDebug)
        return Legality.getForcedPackForDebugging();
      return Legality.canVectorize(Bndl);
    }
    return Legality.canVectorize(Bndl, /*SkipScheduling=*/true);
  }();

  LLVM_DEBUG(dbgs() << DEBUG_PREFIX << "Legality: " << LegalityRes << "\n");

  if (Direction == VecDirection::TopDown) {
    auto ActionPtr = std::make_unique<Action>(&LegalityRes, Bndl,
                                              ArrayRef<Value *>(), Depth);

    if (LegalityRes.getSubclassID() == LegalityResultID::Widen)
      IMaps->registerVector(Bndl, ActionPtr.get());

    // Pre-order push so defs are before uses.
    Action *Action = ActionPtr.get();
    Actions.push_back(std::move(ActionPtr));

    if (LegalityRes.getSubclassID() == LegalityResultID::Widen) {
      // Find users of Bndl to recurse down.
      // Group the first user of each element if they match.
      SmallVector<Value *, 4> NextUserBndl;
      bool CanFormUserBndl = true;
      for (Value *V : Bndl) {
        if (V->user_begin() == V->user_end()) {
          CanFormUserBndl = false;
          break;
        }
        NextUserBndl.push_back(*V->user_begin());
      }

      if (CanFormUserBndl) {
        auto *U0 = dyn_cast<Instruction>(NextUserBndl[0]);
        if (!U0 || IMaps->isVectorized(U0))
          CanFormUserBndl = false;
        else {
          for (Value *U : drop_begin(NextUserBndl)) {
            auto *UI = dyn_cast<Instruction>(U);
            if (!UI || UI->getOpcode() != U0->getOpcode() ||
                UI->getType() != U0->getType() || IMaps->isVectorized(UI)) {
              CanFormUserBndl = false;
              break;
            }
          }
        }
      }

      if (CanFormUserBndl)
        vectorizeRec(NextUserBndl, {}, Depth + 1, Legality);
    }

    return Action;
  }

  // Bottom up direction
  auto ActionPtr =
      std::make_unique<Action>(&LegalityRes, Bndl, UserBndl, Depth);
  SmallVector<Action *> Operands;
  switch (LegalityRes.getSubclassID()) {
  case LegalityResultID::Widen: {
    auto *I = cast<Instruction>(Bndl[0]);
    switch (I->getOpcode()) {
    case Instruction::Opcode::Load:
      break;
    case Instruction::Opcode::Store: {
      // Don't recurse towards the pointer operand.
      Action *OpA =
          vectorizeRec(getOperand(Bndl, 0), Bndl, Depth + 1, Legality);
      Operands.push_back(OpA);
      break;
    }
    default:
      // Visit all operands.
      for (auto OpIdx : seq<unsigned>(I->getNumOperands())) {
        Action *OpA =
            vectorizeRec(getOperand(Bndl, OpIdx), Bndl, Depth + 1, Legality);
        Operands.push_back(OpA);
      }
      break;
    }
    // Update the maps to mark Bndl as "vectorized".
    IMaps->registerVector(Bndl, ActionPtr.get());
    break;
  }
  case LegalityResultID::DiamondReuse:
  case LegalityResultID::DiamondReuseWithShuffle:
  case LegalityResultID::DiamondReuseMultiInput:
  case LegalityResultID::Pack:
    break;
  }
  // Create actions in post-order.
  ActionPtr->Operands = std::move(Operands);
  auto *Action = ActionPtr.get();
  Actions.push_back(std::move(ActionPtr));
  return Action;
}

Value *BottomUpVec::emitVectors() {
  Value *NewVec = nullptr;
  for (const auto &ActionPtr : Actions) {
    ArrayRef<Value *> Bndl = ActionPtr->Bndl;
    ArrayRef<Value *> UserBndl = ActionPtr->UserBndl;
    const LegalityResult &LegalityRes = *ActionPtr->LegalityRes;
    unsigned Depth = ActionPtr->Depth;
    BasicBlock *UserBB = !UserBndl.empty()
                             ? cast<Instruction>(UserBndl[0])->getParent()
                             : cast<Instruction>(Bndl[0])->getParent();

    switch (LegalityRes.getSubclassID()) {
    case LegalityResultID::Widen: {
      auto *I = cast<Instruction>(Bndl[0]);
      SmallVector<Value *, 2> VecOperands;
      if (Direction == VecDirection::TopDown) {
        switch (I->getOpcode()) {
        case Instruction::Opcode::Load:
          VecOperands.push_back(cast<LoadInst>(I)->getPointerOperand());
          break;
        case Instruction::Opcode::Store: {
          auto OpBndl = getOperand(Bndl, 0);
          if (Action *OpA = IMaps->getVectorForOrig(OpBndl[0]))
            VecOperands.push_back(OpA->Vec);
          else
            VecOperands.push_back(createPack(OpBndl, UserBB));
          VecOperands.push_back(cast<StoreInst>(I)->getPointerOperand());
          break;
        }
        default:
          for (unsigned OpIdx = 0; OpIdx < I->getNumOperands(); ++OpIdx) {
            SmallVector<Value *, 4> OpBndl = getOperand(Bndl, OpIdx);
            if (Action *OpA = IMaps->getVectorForOrig(OpBndl[0]))
              VecOperands.push_back(OpA->Vec);
            else
              VecOperands.push_back(createPack(OpBndl, UserBB));
          }
          break;
        }
      } else {
        switch (I->getOpcode()) {
        case Instruction::Opcode::Load:
          VecOperands.push_back(cast<LoadInst>(I)->getPointerOperand());
          break;
        case Instruction::Opcode::Store:
          VecOperands.push_back(ActionPtr->Operands[0]->Vec);
          VecOperands.push_back(cast<StoreInst>(I)->getPointerOperand());
          break;
        default:
          for (Action *OpA : ActionPtr->Operands)
            VecOperands.push_back(OpA->Vec);
          break;
        }
      }
      NewVec = createVectorInstr(ActionPtr->Bndl, VecOperands);
      LLVM_DEBUG(dbgs() << DEBUG_PREFIX << "New instr: " << *NewVec << "\n");
      if (NewVec != nullptr)
        collectPotentiallyDeadInstrs(Bndl);
      emitUnpacksForExternalUses(ActionPtr->Bndl, NewVec);
      break;
    }
    case LegalityResultID::DiamondReuse: {
      NewVec = cast<DiamondReuse>(LegalityRes).getVector()->Vec;
      break;
    }
    case LegalityResultID::DiamondReuseWithShuffle: {
      auto *VecOp = cast<DiamondReuseWithShuffle>(LegalityRes).getVector()->Vec;
      const ShuffleMask &Mask =
          cast<DiamondReuseWithShuffle>(LegalityRes).getMask();
      NewVec = createShuffle(VecOp, Mask, UserBB);
      if (Direction == VecDirection::BottomUp)
        assert(NewVec->getType() == VecOp->getType() &&
               "Expected same type! Bad mask ?");
      break;
    }
    case LegalityResultID::DiamondReuseMultiInput: {
      const auto &Descr =
          cast<DiamondReuseMultiInput>(LegalityRes).getCollectDescr();
      Type *ResTy = VecUtils::getWideType(Bndl[0]->getType(), Bndl.size());

      SmallVector<Value *, 4> DescrInstrs;
      for (const auto &ElmDescr : Descr.getDescrs()) {
        auto *V = ElmDescr.needsExtract() ? ElmDescr.getValue()->Vec
                                          : ElmDescr.getScalar();
        if (auto *Inst = dyn_cast<Instruction>(V))
          DescrInstrs.push_back(Inst);
      }
      BasicBlock::iterator WhereIt =
          getInsertPointAfterInstrs(DescrInstrs, UserBB);

      Value *LastV = PoisonValue::get(ResTy);
      Context &Ctx = LastV->getContext();
      unsigned Lane = 0;
      for (const auto &ElmDescr : Descr.getDescrs()) {
        Value *ValueToInsert;
        if (ElmDescr.needsExtract()) {
          Value *VecOp = ElmDescr.getValue()->Vec;
          ConstantInt *IdxC =
              ConstantInt::get(Type::getInt32Ty(Ctx), ElmDescr.getExtractIdx());
          ValueToInsert = ExtractElementInst::create(
              VecOp, IdxC, WhereIt, VecOp->getContext(), "VExt");
        } else {
          ValueToInsert = ElmDescr.getScalar();
        }
        auto NumLanesToInsert = VecUtils::getNumLanes(ValueToInsert);
        if (NumLanesToInsert == 1) {
          ConstantInt *LaneC = ConstantInt::get(Type::getInt32Ty(Ctx), Lane);
          LastV = InsertElementInst::create(LastV, ValueToInsert, LaneC,
                                            WhereIt, Ctx, "VIns");
        } else {
          for (unsigned LnCnt = 0; LnCnt != NumLanesToInsert; ++LnCnt) {
            auto *ExtrIdxC = ConstantInt::get(Type::getInt32Ty(Ctx), LnCnt);
            auto *ExtrI = ExtractElementInst::create(ValueToInsert, ExtrIdxC,
                                                     WhereIt, Ctx, "VExt");
            unsigned InsLane = Lane + LnCnt;
            auto *InsLaneC = ConstantInt::get(Type::getInt32Ty(Ctx), InsLane);
            LastV = InsertElementInst::create(LastV, ExtrI, InsLaneC, WhereIt,
                                              Ctx, "VIns");
          }
        }
        Lane += NumLanesToInsert;
      }
      NewVec = LastV;
      break;
    }
    case LegalityResultID::Pack: {
      if (Depth == 0)
        return nullptr;
      NewVec = createPack(Bndl, UserBB);
      break;
    }
    }
    if (NewVec != nullptr) {
      Change = true;
      ActionPtr->Vec = NewVec;
    }
#ifndef NDEBUG
    if (AlwaysVerify) {
      Instruction *I0 =
          (isa<Instruction>(Bndl[0]) ? cast<Instruction>(Bndl[0])
                                     : cast<Instruction>(UserBndl[0]));
      assert(!Utils::verifyFunction(I0->getParent()->getParent(), dbgs()) &&
             "Broken function!");
    }
#endif // NDEBUG
  }
  return NewVec;
}

bool BottomUpVec::shouldSkipVectorization() {
  return InvocationCnt++ >= StopAt && StopAt != StopAtDisabled;
}

bool BottomUpVec::tryVectorize(ArrayRef<Value *> Bndl,
                               LegalityAnalysis &Legality) {
  Change = false;
  if (LLVM_UNLIKELY(shouldSkipVectorization()))
    return false;
  DeadInstrCandidates.clear();
  Legality.clear();
  Actions.clear();
  DebugBndlCnt = 0;
  vectorizeRec(Bndl, {}, /*Depth=*/0, Legality);
  LLVM_DEBUG(dbgs() << DEBUG_PREFIX
                    << (Direction == VecDirection::TopDown ? "TopDownVec"
                                                           : "BottomUpVec")
                    << ": Vectorization Actions:\n";
             Actions.dump());
  emitVectors();
  tryEraseDeadInstrs(DEBUG_PREFIX);
  return Change;
}

bool BottomUpVec::runOnRegion(Region &Rgn, const Analyses &A) {
  const auto &SeedSlice = Rgn.getAux();
  assert(SeedSlice.size() >= 2 && "Bad slice!");

  Function &F = *SeedSlice[0]->getParent()->getParent();
  IMaps = std::make_unique<InstrMaps>();
  LegalityAnalysis Legality(A.getAA(), A.getScalarEvolution(),
                            F.getParent()->getDataLayout(), F.getContext(),
                            *IMaps);

  SmallVector<Value *> SeedSliceVals(SeedSlice.begin(), SeedSlice.end());
  return tryVectorize(SeedSliceVals, Legality);
}

} // namespace llvm::sandboxir
