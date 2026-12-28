||| ABI Layout Verification
|||
||| This module provides formal proofs about memory layout, alignment,
||| and padding for C-compatible structs.

module Abi.Layout

import Abi.Types
import Data.Vect
import Data.So

%default total

--------------------------------------------------------------------------------
-- Alignment Invariants
--------------------------------------------------------------------------------

||| Predicate: n divides m
public export
data Divides : (n, m : Nat) -> Type where
  MkDivides : (k : Nat) -> (0 prf : m = k * n) -> Divides n m

||| Implementation of divides for common sizes
public export
div8_24 : Divides 8 24
div8_24 = MkDivides 3 Refl

public export
div4_0 : Divides 4 0
div4_0 = MkDivides 0 Refl

public export
div8_8 : Divides 8 8
div8_8 = MkDivides 1 Refl

public export
div8_16 : Divides 8 16
div8_16 = MkDivides 2 Refl

||| Calculate padding required for an offset to meet alignment
public export
paddingFor : (offset : Nat) -> (alignment : Nat) -> Nat
paddingFor offset 0 = 0
paddingFor offset alignment =
  let m = offset `mod` alignment in
  if m == 0
    then 0
    else alignment `minus` m

||| Align a size up to the next multiple of alignment
public export
alignUp : (size : Nat) -> (alignment : Nat) -> Nat
alignUp size alignment =
  size + paddingFor size alignment

--------------------------------------------------------------------------------
-- Struct Model
--------------------------------------------------------------------------------

||| Representation of a single field in a struct
public export
record Field where
  constructor MkField
  name : String
  offset : Nat
  size : Nat
  alignment : Nat

||| Valid memory layout for a C struct
public export
record StructLayout where
  constructor MkStructLayout
  {n : Nat}
  fields : Vect n Field
  totalSize : Nat
  alignment : Nat
  {auto 0 aligned : Divides alignment totalSize}

--------------------------------------------------------------------------------
-- Compliance Predicates
--------------------------------------------------------------------------------

||| Proof that all fields in a struct are correctly aligned
public export
data FieldsAligned : Vect n Field -> Type where
  NoFields : FieldsAligned []
  ConsField :
    (f : Field) ->
    (rest : Vect n Field) ->
    (0 prf : Divides f.alignment f.offset) ->
    FieldsAligned rest ->
    FieldsAligned (f :: rest)

||| Predicate: Struct is C-ABI compliant
public export
data CABICompliant : StructLayout -> Type where
  CABIOk : (l : StructLayout) ->
           (0 prf : FieldsAligned l.fields) ->
           CABICompliant l

--------------------------------------------------------------------------------
-- SimulationResult Layout
--------------------------------------------------------------------------------

||| SimulationResult struct layout: three 8-byte fields at offsets 0, 8 and
||| 16, as C lays out three doubles. Only the field names tie it to
||| `Abi.Types.SimulationResult`.
public export
simulationResultLayout : StructLayout
simulationResultLayout =
  MkStructLayout
    [ MkField "time" 0 8 8        -- Double at offset 0
    , MkField "population" 8 8 8  -- Double at offset 8
    , MkField "elites" 16 8 8     -- Double at offset 16
    ]
    24  -- Total size: 24 bytes
    8   -- Alignment: 8 bytes
    {aligned = div8_24}

||| Proof that SimulationResult layout is valid
export
simulationResultLayoutValid : CABICompliant Abi.Layout.simulationResultLayout
simulationResultLayoutValid = CABIOk Abi.Layout.simulationResultLayout (
  ConsField (MkField "time" 0 8 8) _ (MkDivides 0 Refl) (
  ConsField (MkField "population" 8 8 8) _ div8_8 (
  ConsField (MkField "elites" 16 8 8) _ div8_16 (
  NoFields))))
