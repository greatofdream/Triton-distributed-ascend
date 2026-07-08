# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the MIT License.
#
# 本测试以字符串形式构造包含 distributed dialect 算子的 MLIR IR，
# 调用 add_convert_triton_distributed_to_hivm 将其转换为 hivm.custom，
# 并校验转换后每个 custom 算子上的 gm_addr_args_indices 属性是否正确。
# 纯 IR 级测试，不需要 NPU 硬件。
#
# gm_addr_args_indices 记录的是 custom 算子操作数中：
#   1. 类型为 triton::PointerType（标量 !tt.ptr<T>）；
#   2. 且为函数入口块参数（tt.func 的形参）。
# 的操作数下标。张量指针（tensor<...x!tt.ptr<T>>）、非函数参数的指针
# （如 tt.addptr 的结果）、以及非指针操作数均不应出现在其中。
#
# 注意：本目录的 conftest.py 顶层 import torch，在未安装 NPU 驱动的环境
# 下需设置 TORCH_DEVICE_BACKEND_AUTOLOAD=0 再运行；本测试本身不依赖 torch
# 与 NPU 驱动。

import re
import tempfile
import os

from triton._C import libtriton


def _make_context():
    """构造一个加载了所有相关 dialect 的 MLIRContext。"""
    ir = libtriton.ir
    distributed = libtriton.distributed
    ascend = libtriton.ascend
    ctx = ir.context()
    ctx.disable_multithreading()
    ir.load_dialects(ctx)  # triton + 内置 dialect
    distributed.ir.load_dialects(ctx)  # distributed dialect
    ascend.ir.load_dialects(ctx)  # hivm + annotation + scope
    ascend.load_dialects(ctx)  # triton ascend dialect
    return ctx


def _parse(ctx, ir_str):
    """以字符串形式构造 IR，写临时文件后解析为 module。"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".mlir", delete=False) as f:
        f.write(ir_str)
        path = f.name
    try:
        return libtriton.ir.parse_mlir_module(path, ctx)
    finally:
        os.unlink(path)


def _run_pass(module, ctx):
    """对 module 运行 distributed -> hivm 转换 pass。"""
    pm = libtriton.ir.pass_manager(ctx)
    libtriton.distributed.ascend_passes.ttgpuir.add_convert_triton_distributed_to_hivm(
        pm
    )
    pm.run(module)


def _extract_gm_addr_indices(module_str):
    """从打印后的 IR 中抽取每个 hivm.custom 算子的 symbol 与 gm_addr_args_indices。

    返回 [(symbol, [indices...]), ...]，按出现顺序排列。
    """
    results = []
    for line in module_str.splitlines():
        if "hir.custom" not in line:
            continue
        sym_match = re.search(r'symbol = "([^"]+)"', line)
        idx_match = re.search(r"gm_addr_args_indices = array<i32([^>]*)>", line)
        symbol = sym_match.group(1) if sym_match else "?"
        if not idx_match:
            indices = None  # 属性缺失
        else:
            body = idx_match.group(1)
            # 形如 ": 0, 1" 或 ""（空数组）
            body = body.lstrip(":").strip()
            if body:
                indices = [int(x.strip()) for x in body.split(",")]
            else:
                indices = []
        results.append((symbol, indices))
    return results


# 一段同时包含多种 distributed 算子的 IR：
#   %arg0 : !tt.ptr<f32>  —— 函数参数，标量指针，作为 notify 的 sigAddr，应被捕获
#   %arg1 : i32           —— 函数参数，非指针，不应被捕获
#   %arg2 : !tt.ptr<i32>  —— 函数参数，标量指针，作为 wait 的 barrierPtr，应被捕获
#   %arg3 : !tt.ptr<f32>  —— 函数参数，标量指针，作为 symm_at 的 symmAddr，应被捕获
#   %addptr               —— tt.addptr 结果，指针但非函数参数，作为 consume_token 的
#                            input，不应被捕获（验证非形参指针被排除）。
# 各算子的结果都通过 tt.store 消费，避免被 DCE 删除。
WAIT_CONSUME_IR = r"""
module {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                         %arg1: i32 {tt.divisibility = 16 : i32},
                         %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                         %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
    %addptr = tt.addptr %arg0, %c1_i32 : !tt.ptr<f32>, i32
    %tok = distributed.wait %arg2, %arg1, %c1_i32, scope = gpu semantic = acquire : !tt.ptr<i32>, i32, i32 -> i32
    %ct = distributed.consume_token %addptr, %tok, : !tt.ptr<f32>, i32 -> !tt.ptr<f32>
    %remote = distributed.symm_at %arg3, %arg1, : !tt.ptr<f32>
    "distributed.notify"(%arg0, %c1_i64, %arg1) {sigOp = 1 : i32, commScope = 1 : i32} : (!tt.ptr<f32>, i64, i32) -> ()
    %p0 = tt.splat %ct : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    tt.store %p0, %cst : tensor<1x!tt.ptr<f32>>
    %p1 = tt.splat %remote : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    tt.store %p1, %cst : tensor<1x!tt.ptr<f32>>
    tt.return
  }
}
"""


def test_gm_addr_args_indices_wait_consume_notify():
    """校验 wait/consume_token/symm_at/notify 转换后的 gm_addr_args_indices。"""
    ctx = _make_context()
    module = _parse(ctx, WAIT_CONSUME_IR)
    _run_pass(module, ctx)
    out = module.str()

    indices = _extract_gm_addr_indices(out)
    assert indices, "转换后未找到 hivm.custom 算子"
    by_symbol = {sym: idx for sym, idx in indices}

    # wait: 操作数 (%arg2: ptr, %arg1: i32, %c1: i32)，仅 %arg2 是指针形参 -> [0]
    assert by_symbol["aclshmem_wait_int32"] == [0], (
        f"wait 的 gm_addr_args_indices 应为 [0]，实际为 "
        f"{by_symbol['aclshmem_wait_int32']}"
    )
    # consume_token: 操作数 (%addptr: ptr 非形参, %tok: i32)，没有指针形参 -> []
    assert by_symbol["aclshmem_consume_token_float_ptr_1d"] == [], (
        f"consume_token 的 gm_addr_args_indices 应为 []，实际为 "
        f"{by_symbol['aclshmem_consume_token_float_ptr_1d']}"
    )
    # symm_at: 操作数 (%arg3: ptr 形参, %arg1: i32)，仅 %arg3 -> [0]
    #   symbol 派生自 symmAddr 的 pointee 类型（f32 -> "float"），即 aclshmem_ptr_float
    assert by_symbol["aclshmem_ptr_float"] == [0], (
        f"symm_at 的 gm_addr_args_indices 应为 [0]，实际为 "
        f"{by_symbol['aclshmem_ptr_float']}"
    )
    # notify: 操作数 (%arg0: ptr 形参, %c1_i64: i64, %arg1: i32)，仅 %arg0 -> [0]
    assert by_symbol["aclshmem_int64_p"] == [0], (
        f"notify 的 gm_addr_args_indices 应为 [0]，实际为 "
        f"{by_symbol['aclshmem_int64_p']}"
    )


# get_rank / get_num_ranks 在转换时操作数被清空为 ValueRange()，
# 因此 custom 算子没有任何操作数，gm_addr_args_indices 应为空数组。
# 两者均为 Pure 算子，结果需被消费以免被 DCE 删除，这里通过 tt.store 写出。
GET_RANK_IR = r"""
module {
  tt.func public @kernel(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                         %arg1: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %rank = distributed.get_rank %arg1 : i32
    %nranks = distributed.get_num_ranks %arg1 : i32
    %p0 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %r0 = tt.splat %rank : i32 -> tensor<1xi32>
    tt.store %p0, %r0 : tensor<1x!tt.ptr<i32>>
    %n0 = tt.splat %nranks : i32 -> tensor<1xi32>
    tt.store %p0, %n0 : tensor<1x!tt.ptr<i32>>
    tt.return
  }
}
"""


def test_gm_addr_args_indices_get_rank_empty():
    """get_rank/get_num_ranks 无指针操作数，gm_addr_args_indices 应为空。"""
    ctx = _make_context()
    module = _parse(ctx, GET_RANK_IR)
    _run_pass(module, ctx)
    out = module.str()

    indices = _extract_gm_addr_indices(out)
    assert indices, "转换后未找到 hivm.custom 算子"
    by_symbol = {sym: idx for sym, idx in indices}

    # get_rank/get_num_ranks 操作数被清空，无指针形参 -> []
    assert (
        "aclshmem_my_pe" in by_symbol
    ), f"未找到 get_rank 对应的 custom 算子: {by_symbol}"
    assert by_symbol["aclshmem_my_pe"] == [], (
        f"get_rank 的 gm_addr_args_indices 应为 []，实际为 "
        f"{by_symbol['aclshmem_my_pe']}"
    )
    assert (
        "aclshmem_n_pes" in by_symbol
    ), f"未找到 get_num_ranks 对应的 custom 算子: {by_symbol}"
    assert by_symbol["aclshmem_n_pes"] == [], (
        f"get_num_ranks 的 gm_addr_args_indices 应为 []，实际为 "
        f"{by_symbol['aclshmem_n_pes']}"
    )


# consume_token 的 input 为张量指针（tensor<...x!tt.ptr<T>>）时，
# 其类型为 RankedTensorType 而非 triton::PointerType，不应被捕获。
# wait 的 barrierPtr 仍为标量指针形参 %arg0，应被捕获 -> [0]。
# consume_token 操作数 (%ptr_tensor: 张量指针, %tok: i32) 均非标量指针形参 -> []。
TENSOR_PTR_IR = r"""
module {
  tt.func public @kernel(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                         %arg1: i32 {tt.divisibility = 16 : i32},
                         %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
    %ptr_tensor = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    %tok = distributed.wait %arg0, %arg1, %c1_i32, scope = gpu semantic = acquire : !tt.ptr<i32>, i32, i32 -> i32
    %ct = distributed.consume_token %ptr_tensor, %tok, : tensor<1x!tt.ptr<f32>>, i32 -> tensor<1x!tt.ptr<f32>>
    tt.store %ct, %cst : tensor<1x!tt.ptr<f32>>
    tt.return
  }
}
"""


def test_gm_addr_args_indices_tensor_ptr_not_captured():
    """张量指针（tensor<...x!tt.ptr<T>>）不应被 gm_addr_args_indices 捕获。"""
    ctx = _make_context()
    module = _parse(ctx, TENSOR_PTR_IR)
    _run_pass(module, ctx)
    out = module.str()

    indices = _extract_gm_addr_indices(out)
    assert indices, "转换后未找到 hivm.custom 算子"
    # 本 IR 只有一个 wait 和一个 consume_token，按出现顺序取出
    wait_sym, wait_idx = indices[0]
    consume_sym, consume_idx = indices[1]
    assert (
        wait_sym == "aclshmem_wait_int32"
    ), f"第一个 custom 应为 wait，实际为 {wait_sym}"
    assert (
        consume_sym == "aclshmem_consume_token_float_ptr_1d"
    ), f"第二个 custom 应为 consume_token，实际为 {consume_sym}"
    # wait: barrierPtr=%arg0(标量指针形参) -> [0]
    assert wait_idx == [0], f"wait 的 gm_addr_args_indices 应为 [0]，实际为 {wait_idx}"
    # consume_token: input=%ptr_tensor(张量指针，非 PointerType) -> []
    assert consume_idx == [], (
        f"consume_token 的 gm_addr_args_indices 应为 []（张量指针不应被捕获），"
        f"实际为 {consume_idx}"
    )
