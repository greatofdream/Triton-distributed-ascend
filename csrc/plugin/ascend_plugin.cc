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

// --- Op ---
py::object triton_dist_add_extern_call_pyargs(TritonOpBuilder &self,
                                              py::args args,
                                              py::kwargs kwargs) {
  if (args.size() != 6)
    throw std::runtime_error(
        "extern_call expects 6 args "
        "(libName, libPath, symbol, argList, retTypes, isPure)");
  auto libName = py::cast<std::string>(args[0]);
  auto libPath = py::cast<std::string>(args[1]);
  auto symbol = py::cast<std::string>(args[2]);
  auto argList = py::cast<std::vector<mlir::Value>>(args[3]);
  auto retTypes = py::cast<std::vector<mlir::Type>>(args[4]);
  auto isPure = py::cast<bool>(args[5]);
  return py::cast(
      mlir::OpState(self.create<mlir::triton::distributed::ExternCallOp>(
          retTypes, argList, libName, libPath, symbol, isPure)));
}

py::object triton_dist_add_distributed_wait_pyargs(TritonOpBuilder &self,
                                                   py::args args,
                                                   py::kwargs kwargs) {
  if (args.size() != 6)
    throw std::runtime_error(
        "distributed_wait expects 6 args "
        "(barrierPtrs, numBarriers, waitValue, scope, semantic, type)");
  auto barrierPtrs = py::cast<mlir::Value>(args[0]);
  auto numBarriers = py::cast<mlir::Value>(args[1]);
  auto waitValue = py::cast<mlir::Value>(args[2]);
  auto ms = static_cast<MemSyncScope>(py::cast<int>(args[3]));
  auto sem = static_cast<MemSemantic>(py::cast<int>(args[4]));
  auto type = py::cast<mlir::Type>(args[5]);
  return py::cast(mlir::Value(self.create<mlir::triton::distributed::WaitOp>(
      type, barrierPtrs, numBarriers, waitValue, ms, sem)));
}

py::object triton_dist_add_distributed_consume_token_pyargs(
    TritonOpBuilder &self, py::args args, py::kwargs kwargs) {
  if (args.size() != 2)
    throw std::runtime_error(
        "distributed_consume_token expects 2 args (input, token)");
  auto input = py::cast<mlir::Value>(args[0]);
  auto token = py::cast<mlir::Value>(args[1]);
  return py::cast(mlir::Value(
      self.create<mlir::triton::distributed::ConsumeTokenOp>(input, token)));
}

py::object triton_dist_add_get_rank_pyargs(TritonOpBuilder &self, py::args args,
                                           py::kwargs kwargs) {
  if (args.size() != 1)
    throw std::runtime_error("get_rank expects 1 arg (axis)");
  auto axis = py::cast<mlir::Value>(args[0]);
  return py::cast(
      mlir::Value(self.create<mlir::triton::distributed::GetRankOp>(axis)));
}

py::object triton_dist_add_get_num_ranks_pyargs(TritonOpBuilder &self,
                                                py::args args,
                                                py::kwargs kwargs) {
  if (args.size() != 1)
    throw std::runtime_error("get_num_ranks expects 1 arg (axis)");
  auto axis = py::cast<mlir::Value>(args[0]);
  return py::cast(
      mlir::Value(self.create<mlir::triton::distributed::GetNumRanksOp>(axis)));
}

py::object triton_dist_add_notify_pyargs(TritonOpBuilder &self, py::args args,
                                         py::kwargs kwargs) {
  if (args.size() != 5)
    throw std::runtime_error("notify expects 5 args "
                             "(ptr, signal, rank, sigOp, commScope)");
  auto ptr = py::cast<mlir::Value>(args[0]);
  auto signal = py::cast<mlir::Value>(args[1]);
  auto rank = py::cast<mlir::Value>(args[2]);
  auto sigOp = py::cast<distributed::SignalOp>(args[3]);
  auto commScope = py::cast<distributed::CommScope>(args[4]);
  self.create<mlir::triton::distributed::NotifyOp>(ptr, signal, rank, sigOp,
                                                   commScope);
  return py::none();
}

py::object triton_dist_add_symm_at_pyargs(TritonOpBuilder &self, py::args args,
                                          py::kwargs kwargs) {
  if (args.size() != 2)
    throw std::runtime_error("symm_at expects 2 args (ptr, rank)");
  auto ptr = py::cast<mlir::Value>(args[0]);
  auto rank = py::cast<mlir::Value>(args[1]);
  auto result = self.create<mlir::triton::distributed::SymmAtOp>(ptr.getType(),
                                                                 ptr, rank);
  return py::cast(mlir::Value(result));
}

// --- PluginInfo ---
// Field order/names follow upstream triton 3.7's PluginUtils.h so this
// PluginInfo can be consumed by loadPlugins() unchanged.

// All distributed ops are registered through the plugin mechanism via
// addOpWithPyArg (see triton-ascend ir.cc's extend_with lambda). The
// builder.extend_with Python entry point iterates g_ops and registers
// each as builder.create_<name>(*args, **kwargs).
mlir::triton::plugin::OpInfo g_ops[] = {
    {"extern_call", nullptr, triton_dist_add_extern_call_pyargs},
    {"distributed_wait", nullptr, triton_dist_add_distributed_wait_pyargs},
    {"distributed_consume_token", nullptr,
     triton_dist_add_distributed_consume_token_pyargs},
    {"get_rank", nullptr, triton_dist_add_get_rank_pyargs},
    {"get_num_ranks", nullptr, triton_dist_add_get_num_ranks_pyargs},
    {"notify", nullptr, triton_dist_add_notify_pyargs},
    {"symm_at", nullptr, triton_dist_add_symm_at_pyargs},
};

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
    sizeof(g_ops) / sizeof(g_ops[0]), // ops exposed via builder.extend_with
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
}
