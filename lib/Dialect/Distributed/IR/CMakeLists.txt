add_triton_library(DistributedIR
  Dialect.cpp
  Ops.cpp

  DEPENDS
  DistributedTableGen
  DistributedAttrDefsIncGen

  # MLIRLLVMDialect removed: symbols resolved from libtriton.so at runtime.
  # Linking the static lib would embed a second copy of LLVM -> duplicate
  # CommandLine option registration.
)
