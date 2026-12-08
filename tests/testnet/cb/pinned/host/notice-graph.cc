#include <cuda.h>
#include <cstdint>

namespace {
CUresult conditional(CUgraph graph, CUgraphNode* node, CUgraphConditionalHandle handle,
                     CUgraphConditionalNodeType type, CUcontext ctx, CUgraphNode* dependency,
                     CUgraph& body) {
    CUgraphNodeParams parameters{};
    parameters.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
    parameters.conditional.handle = handle;
    parameters.conditional.type = type;
    parameters.conditional.ctx = ctx;
    parameters.conditional.size = 1;
#if CUDA_VERSION >= 13000
    const auto status = cuGraphAddNode(node, graph, dependency, nullptr, dependency ? 1 : 0, &parameters);
#else
    const auto status = cuGraphAddNode(node, graph, dependency, dependency ? 1 : 0, &parameters);
#endif
    if (status == CUDA_SUCCESS)
        body = parameters.conditional.phGraph_out[0];
    return status;
}
}  // namespace

extern "C" int tc_notice_loop(CUgraphExec* out, CUcontext ctx, CUgraph owner, CUfunction probe,
                              CUdeviceptr notice, CUdeviceptr state, uint64_t bound, uint64_t idle_ns) {
    if (!out || !ctx || !owner || !probe || !notice || !state || !bound || !idle_ns)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph graph = nullptr;
    auto status = cuGraphCreate(&graph, 0);
    if (status != CUDA_SUCCESS)
        return status;
    const auto finish = [&](CUresult result) {
        cuGraphDestroy(graph);
        return result;
    };
    CUgraphConditionalHandle repeat_handle, work_handle;
    status = cuGraphConditionalHandleCreate(&repeat_handle, graph, ctx, 1, CU_GRAPH_COND_ASSIGN_DEFAULT);
    if (status != CUDA_SUCCESS)
        return finish(status);
    status = cuGraphConditionalHandleCreate(&work_handle, graph, ctx, 0, CU_GRAPH_COND_ASSIGN_DEFAULT);
    if (status != CUDA_SUCCESS)
        return finish(status);

    CUgraphNode repeat, ready, branch, child;
    CUgraph loop_body, branch_body;
    status = conditional(graph, &repeat, repeat_handle, CU_GRAPH_COND_TYPE_WHILE, ctx, nullptr, loop_body);
    if (status != CUDA_SUCCESS)
        return finish(status);

    void* arguments[]{&notice, &state, &bound, &idle_ns, &repeat_handle, &work_handle};
    CUDA_KERNEL_NODE_PARAMS gate{};
    gate.func = probe;
    gate.gridDimX = gate.gridDimY = gate.gridDimZ = 1;
    gate.blockDimX = gate.blockDimY = gate.blockDimZ = 1;
    gate.kernelParams = arguments;
    status = cuGraphAddKernelNode(&ready, loop_body, nullptr, 0, &gate);
    if (status != CUDA_SUCCESS)
        return finish(status);
    status = conditional(loop_body, &branch, work_handle, CU_GRAPH_COND_TYPE_IF, ctx, &ready, branch_body);
    if (status != CUDA_SUCCESS)
        return finish(status);
    status = cuGraphAddChildGraphNode(&child, branch_body, nullptr, 0, owner);
    if (status != CUDA_SUCCESS)
        return finish(status);
    return finish(cuGraphInstantiateWithFlags(out, graph, 0));
}

extern "C" void tc_notice_publish(uint64_t* address, uint64_t sequence) {
    __atomic_store_n(address, sequence, __ATOMIC_RELEASE);
}
