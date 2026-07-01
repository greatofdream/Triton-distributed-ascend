add_triton_library(SIMTIR
  Dialect.cpp
  Ops.cpp

  DEPENDS
  SIMTTableGen
  SIMTAttrDefsIncGen

  # MLIRLLVMDialect/TritonIR/TritonGPUIR removed: symbols resolved from
  # libtriton.so at runtime. Linking the static libs would embed a second
  # copy of LLVM -> duplicate CommandLine option registration.
)
