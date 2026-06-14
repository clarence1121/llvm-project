//===- BottomUpVec.h --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A bottom-up vectorizer pass. TopDownVec reuses this implementation with a
// different traversal direction.
//

#ifndef LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_PASSES_BOTTOMUPVEC_H
#define LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_PASSES_BOTTOMUPVEC_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/SandboxIR/Pass.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/InstrMaps.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/Legality.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/VecUtils.h"

namespace llvm::sandboxir {

enum class VecDirection { TopDown, BottomUp };

/// This is a simple bottom-up vectorizer Region pass.
/// It expects a "seed slice" as an input in the Region's Aux vector.
/// The "seed slice" is a vector of instructions that can be used as a starting
/// point for vectorization, like stores to consecutive memory addresses.
/// Starting from the seed instructions, it walks up the def-use chain looking
/// for more instructions that can be vectorized. This pass will generate vector
/// code if it can legally vectorize the code, regardless of whether it is
/// profitable or not. For now profitability is checked at the end of the region
/// pass pipeline by a dedicated pass that accepts or rejects the IR
/// transaction, depending on the cost.
class LLVM_ABI BottomUpVec : public RegionPass {
protected:
  VecDirection Direction;
  /// Set to true whenever the pass emits vector code in the current region.
  bool Change = false;
  /// Scalar instructions that may be dead after vectorization.
  DenseSet<Instruction *> DeadInstrCandidates;
  /// Maps scalar values/instructions to their vector counterparts.
  std::unique_ptr<InstrMaps> IMaps;
  /// Helper counter for debugging — counts bundles attempted in vectorizeRec.
  unsigned DebugBndlCnt = 0;

  /// Ordered list of vectorization decisions produced by vectorizeRec.
  class ActionsVector {
    SmallVector<std::unique_ptr<Action>, 16> Actions;

  public:
    auto begin() const { return Actions.begin(); }
    auto end() const { return Actions.end(); }
    auto rbegin() const { return Actions.rbegin(); }
    auto rend() const { return Actions.rend(); }
    void push_back(std::unique_ptr<Action> &&ActPtr) {
      ActPtr->Idx = Actions.size();
      Actions.push_back(std::move(ActPtr));
    }
    void clear() { Actions.clear(); }
#ifndef NDEBUG
    void print(raw_ostream &OS) const {
      for (auto [Idx, Action] : enumerate(Actions)) {
        Action->print(OS);
        OS << "\n";
      }
    }
    LLVM_DUMP_METHOD void dump() const { print(dbgs()); }
#endif // NDEBUG
  };
  ActionsVector Actions;

  explicit BottomUpVec(StringRef Name, VecDirection Dir)
      : RegionPass(Name), Direction(Dir) {}

  /// Recursively try to vectorize \p Bndl. For bottom-up vectorization \p
  /// UserBndl tracks the bundle of users that led to this recursion.
  Action *vectorizeRec(ArrayRef<Value *> Bndl, ArrayRef<Value *> UserBndl,
                       unsigned Depth, LegalityAnalysis &Legality);

  /// \Returns the operand at \p OpIdx for each instruction in \p Bndl.
  static SmallVector<Value *, 4> getOperand(ArrayRef<Value *> Bndl,
                                            unsigned OpIdx) {
    SmallVector<Value *, 4> Operands;
    for (Value *BndlV : Bndl)
      Operands.push_back(cast<Instruction>(BndlV)->getOperand(OpIdx));
    return Operands;
  }

  /// \Returns the BB iterator after the lowest instruction in \p Vals, or the
  /// top of BB (after any PHIs) if no instruction is found in \p Vals.
  static BasicBlock::iterator getInsertPointAfterInstrs(ArrayRef<Value *> Vals,
                                                        BasicBlock *BB) {
    auto *BotI = VecUtils::getLastPHIOrSelf(VecUtils::getLowest(Vals, BB));
    if (BotI == nullptr)
      return BB->empty() ? BB->begin()
                         : std::next(VecUtils::getLastPHIOrSelf(&*BB->begin())
                                         ->getIterator());
    return std::next(BotI->getIterator());
  }

  /// Creates and returns a new vector instruction widening \p Bndl with
  /// \p Operands as the vector operands.
  static Value *createVectorInstr(ArrayRef<Value *> Bndl,
                                  ArrayRef<Value *> Operands);

  /// Creates a shuffle of \p VecOp according to \p Mask, inserted in \p UserBB.
  static Value *createShuffle(Value *VecOp, const ShuffleMask &Mask,
                              BasicBlock *UserBB);

  /// Packs all scalars/vectors in \p ToPack into a single vector, inserted in
  /// \p UserBB.
  static Value *createPack(ArrayRef<Value *> ToPack, BasicBlock *UserBB);

  /// Adds the instructions in \p Bndl (and pointer operands of loads/stores)
  /// to DeadInstrCandidates for later cleanup.
  void collectPotentiallyDeadInstrs(ArrayRef<Value *> Bndl);

  /// Erases all zero-use instructions from DeadInstrCandidates.
  /// \p PassName is used as the debug-output prefix.
  void tryEraseDeadInstrs(StringRef PassName);

  /// For each element of \p Bndl that has external uses (users not yet
  /// vectorized), emits extract instructions from \p Vec and replaces the
  /// scalar uses with them.
  void emitUnpacksForExternalUses(ArrayRef<Value *> Bndl, Value *Vec);

  /// Generate vector instructions based on `Actions` and return the last vector
  /// created.
  Value *emitVectors();

  /// \Returns true if vectorization should be skipped due to the stop-at limit.
  bool shouldSkipVectorization();

private:
  unsigned long InvocationCnt = 0;

  bool tryVectorize(ArrayRef<Value *> Bndl, LegalityAnalysis &Legality);

public:
  BottomUpVec() : BottomUpVec("bottom-up-vec", VecDirection::BottomUp) {}

  bool runOnRegion(Region &Rgn, const Analyses &A) override;
};

/// Top-down vectorizer Region pass. It expects a "seed slice" in the Region's
/// Aux vector and walks down the def-use chain from the seed instructions.
class LLVM_ABI TopDownVec final : public BottomUpVec {
public:
  TopDownVec() : BottomUpVec("top-down-vec", VecDirection::TopDown) {}
};

} // namespace llvm::sandboxir

#endif // LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_PASSES_BOTTOMUPVEC_H
