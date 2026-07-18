/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Plugin entry point for triton-dist. Exports tritonGetPluginInfo() (triton
 * 3.7 standard entry point) and, on Python import, pushes the PluginInfo
 * into libtriton.so's main module via triton_register_plugin(). The main
 * module then registers the ops / passes / dialects onto its own pybind
 * classes / pass manager / dialect registry — avoiding any cross-module
 * pybind scope issues.
 *
 * Op implementations live in python/src/ir.cc (triton_dist_add_*).
 * Pass implementations live in python/src/ascend_passes.cc
 * (triton_dist_add_*).
 */

#include "triton/Tools/PluginUtils.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "TritonDistributed/Dialect/Distributed/IR/Dialect.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <vector>

namespace py = pybind11;
using namespace mlir;
using namespace triton;

// Pass callbacks (defined in python/src/ascend_passes.cc).
void triton_dist_add_convert_distributed_to_hivm(
    mlir::PassManager *pm, const std::vector<std::string> &args);

namespace {

// --- Dialect callback ---

void register_distributed_dialect(mlir::DialectRegistry *registry) {
  registry->insert<mlir::triton::distributed::DistributedDialect,
                   mlir::triton::gpu::TritonGPUDialect, LLVM::LLVMDialect,
                   mlir::ub::UBDialect>();
  mlir::LLVM::registerInlinerInterface(*registry);
  registerBuiltinDialectTranslation(*registry);
  registerLLVMDialectTranslation(*registry);
}

// --- PluginInfo ---
// Field order/names follow upstream triton 3.7's PluginUtils.h so this
// PluginInfo can be consumed by loadPlugins() unchanged.

// Ops are def'd directly onto the builder class (see PYBIND11_MODULE below)
// because AddOpCallback (3.7, vector<Value> + void return) can't express
// distributed ops with string/Type/bool params or return values. g_ops kept
// empty for PluginInfo struct layout; pass/dialect still use the 3.7 plugin
// mechanism (AddPassCallback / RegisterDialectCallback).
mlir::triton::plugin::OpInfo g_ops[1] = {};

mlir::triton::plugin::PassInfo g_passes[] = {
    {"convert_triton_distributed_to_hivm", "1.0.0",
     triton_dist_add_convert_distributed_to_hivm, nullptr},
};

mlir::triton::plugin::DialectInfo g_dialects[] = {
    {"triton-distributed", "1.0.0", register_distributed_dialect},
};

mlir::triton::plugin::PluginInfo g_plugin_info = {
    TRITON_PLUGIN_API_VERSION,
    "triton-distributed",
    "1.0.0",
    g_passes,
    sizeof(g_passes) / sizeof(g_passes[0]),
    g_dialects,
    sizeof(g_dialects) / sizeof(g_dialects[0]),
    g_ops,
    0, // ops def'd directly onto builder class (see PYBIND11_MODULE)
    "3.5.0",
};

} // namespace

// triton 3.7 standard entry point. Overrides the weak default in libtriton.so.
// TRITON_PLUGIN_API = extern "C" __attribute__((visibility("default"))).
TRITON_PLUGIN_API mlir::triton::plugin::PluginInfo *tritonGetPluginInfo() {
  return &g_plugin_info;
}

// Python import entry point. Pushing the PluginInfo into libtriton.so applies
// the ops / passes / dialects to the main module's pybind classes / pass
// manager / dialect registry via the hooks installed by init_triton_ir /
// init_triton_passes / load_dialects.
//
// Also registers the SIGNAL_OP / COMM_SCOPE enums and a load_dialects helper
// under the distributed.ir submodule so existing Python import paths
// (from triton_dist._C.libtriton_dist.distributed import ir) keep working.
PYBIND11_MODULE(libtriton_dist, m) {
  m.doc() = "Triton-distributed plugin registration";

  auto distributed = m.def_submodule("distributed");
  auto ir = distributed.def_submodule("ir");

  py::enum_<distributed::SignalOp>(ir, "SIGNAL_OP", py::module_local())
      .value("SET", distributed::SignalOp::SET)
      .value("ADD", distributed::SignalOp::ADD)
      .export_values();

  py::enum_<distributed::CommScope>(ir, "COMM_SCOPE", py::module_local())
      .value("GPU", distributed::CommScope::GPU)
      .value("INTRA_NODE", distributed::CommScope::INTRA_NODE)
      .value("INTER_NODE", distributed::CommScope::INTER_NODE)
      .export_values();

  ir.def("load_dialects", [](MLIRContext &context) {
    DialectRegistry registry;
    registry.insert<TritonDialect, ::mlir::triton::gpu::TritonGPUDialect,
                    LLVM::LLVMDialect, mlir::ub::UBDialect,
                    ::mlir::triton::distributed::DistributedDialect>();
    mlir::LLVM::registerInlinerInterface(registry);
    registerBuiltinDialectTranslation(registry);
    registerLLVMDialectTranslation(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  // Ops are def'd directly below because AddOpCallback (3.7) can't express
  // non-Value params or return values. Passes and dialects are registered
  // via extend_with (dlopen + tritonGetPluginInfo) from Python
  // (triton_dist/__init__.py calls ir.extend_dialects_with +
  // passes.plugin.extend_with).

  // Def distributed ops directly onto libtriton.so's main builder class.
  // Lambda args are py::object (no pybind cast in this .so); conversion uses
  // module_local Value/Type/OpState registrations), avoiding cross-module
  // cast failures. string/bool use py::cast (C++ built-in types, generic
  // caster, no cross-module issue).
  auto *bc = ir::getBuilderClass();
  if (bc) {
    bc->def("create_symm_at",
            [](TritonOpBuilder &self, py::object ptr,
               py::object rank) -> py::object {
              auto v_ptr = py::cast<mlir::Value>(ptr);
              auto v_rank = py::cast<mlir::Value>(rank);
              return py::cast(
                  mlir::Value(self.create<mlir::triton::distributed::SymmAtOp>(
                      v_ptr.getType(), v_ptr, v_rank)));
            });
    bc->def("create_extern_call",
            [](TritonOpBuilder &self, py::object libName, py::object libPath,
               py::object symbol, py::object argList, py::object retTypes,
               py::object isPure) -> py::object {
              return py::cast(mlir::OpState(
                  self.create<mlir::triton::distributed::ExternCallOp>(
                      py::cast<std::vector<mlir::Type>>(retTypes),
                      py::cast<std::vector<mlir::Value>>(argList),
                      py::cast<std::string>(libName),
                      py::cast<std::string>(libPath),
                      py::cast<std::string>(symbol), py::cast<bool>(isPure))));
            });
    bc->def("create_distributed_wait",
            [](TritonOpBuilder &self, py::object barrierPtrs,
               py::object numBarriers, py::object waitValue, py::object scope,
               py::object semantic, py::object type) -> py::object {
              auto ms = static_cast<MemSyncScope>(py::cast<int>(scope));
              auto sem = static_cast<MemSemantic>(py::cast<int>(semantic));
              return py::cast(
                  mlir::Value(self.create<mlir::triton::distributed::WaitOp>(
                      py::cast<mlir::Type>(type),
                      py::cast<mlir::Value>(barrierPtrs),
                      py::cast<mlir::Value>(numBarriers),
                      py::cast<mlir::Value>(waitValue), ms, sem)));
            });
    bc->def(
        "create_distributed_consume_token",
        [](TritonOpBuilder &self, py::object input,
           py::object token) -> py::object {
          return py::cast(mlir::Value(
              self.create<mlir::triton::distributed::ConsumeTokenOp>(
                  py::cast<mlir::Value>(input), py::cast<mlir::Value>(token))));
        });
    bc->def("create_get_rank",
            [](TritonOpBuilder &self, py::object axis) -> py::object {
              return py::cast(
                  mlir::Value(self.create<mlir::triton::distributed::GetRankOp>(
                      py::cast<mlir::Value>(axis))));
            });
    bc->def("create_get_num_ranks",
            [](TritonOpBuilder &self, py::object axis) -> py::object {
              return py::cast(mlir::Value(
                  self.create<mlir::triton::distributed::GetNumRanksOp>(
                      py::cast<mlir::Value>(axis))));
            });
    bc->def("create_notify",
            [](TritonOpBuilder &self, py::object ptr, py::object signal,
               py::object rank, py::object sigOp,
               py::object commScope) -> void {
              self.create<mlir::triton::distributed::NotifyOp>(
                  py::cast<mlir::Value>(ptr), py::cast<mlir::Value>(signal),
                  py::cast<mlir::Value>(rank),
                  py::cast<distributed::SignalOp>(sigOp),
                  py::cast<distributed::CommScope>(commScope));
            });
  }
}
