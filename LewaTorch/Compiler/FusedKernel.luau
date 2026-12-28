--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Compiler.FusedKernel  single-pass codegen for Fusion groups
--
-- Builds one Kernel evaluating the whole pointwise group per element:
-- no intermediate tensors, one loop, one allocation. Scalar semantics
-- come from Kernels.Elementwise (ScalarFn) -- this module only
-- orchestrates reads, temps, and the contiguous write.
-- Fused steps run in-thread (full range): worker Actors only know
-- Registry kernels, and closures cannot cross VMs (rule 28).
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Enums = Types.Enums
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local IndexMod = require(script.Parent.Parent.Core.Tensor.Index)
local Access = require(script.Parent.Parent.Core.Storage.Access)
local Codec = require(script.Parent.Parent.Core.DType.Codec)
local DTypeDescriptor = require(script.Parent.Parent.Core.DType.Descriptor)
type FusedGroup = {
    members: {Types.GraphNode},
    inputIds: {number},
    outShape: Types.Shape,
    writeDtype: Types.DType,
    program: { { fn: (vals: {number}) -> number, slots: {number} } },
}

local FusedKernel = {}
function FusedKernel.Build(group: FusedGroup): Types.Kernel
    local inputCount: number = #group.inputIds
    local outShape: Types.Shape = table.clone(group.outShape)
    local writeDtype = group.writeDtype
    local program = group.program
    local names: {string} = {}
    for _, m in ipairs(group.members) do table.insert(names, m.operation.name) end
    local kernel: Types.Kernel = {
        name = "fused_" .. table.concat(names, "_"),
        kind = Enums.KernelKind.Generic,
        signature = {operation = "fused", dtype = nil, device = Enums.Device.CPU, inputCount = inputCount, outputCount = 1, kind = Enums.KernelKind.Generic},
        canExecute = function() return true end,
        execute = function(_, ctx: Types.KernelContext)
            local ins = ctx.inputs
            assert(#ins == inputCount, "fused kernel arity mismatch")
            local out = ctx.outputs[1] :: Types.Tensor
            if not out then
                out = Tensor.new(outShape, {dtype = writeDtype})
                ctx.outputs[1] = out
            end
            local readByte = DTypeDescriptor.ByteSize((ins[1] :: Types.Tensor).dtype)
            local writeByte = DTypeDescriptor.ByteSize(writeDtype)
            local outStorage = (out :: Types.TensorPrivate)._storageHandle.storage
            local total = out.numel
            local s, e = 0, total
            if ctx.workRange then s = ctx.workRange[1]; e = ctx.workRange[2] end
            for li = s, e - 1 do
                local vals: {number} = table.create(inputCount)
                for i, inp in ipairs(ins) do
                    local t = inp :: Types.Tensor
                    local off = IndexMod.LinearToOffset(t, li)
                    -- Must stay in sync with Compiler/Fusion.luau NUMBER_DTYPES: wide dtypes
                    -- (Int64/UInt64/Int128/UInt128) must stay out of fusion because this path
                    -- reads raw Codec values as numbers (Access.Read returns word tables for them).
                    vals[i] = Access.Read((t :: Types.TensorPrivate)._storageHandle.storage, t.dtype, (t :: Types.TensorPrivate).offset + off * readByte)
                end
                local temps: {number} = {}
                for ni, st in ipairs(program) do
                    local args: {number} = {}
                    for _, sl in ipairs(st.slots) do
                        if sl > 0 then
                            args[#args + 1] = vals[sl]
                        else
                            args[#args + 1] = temps[-sl]
                        end
                    end
                    temps[ni] = st.fn(args)
                end
                local spans = outStorage:GetSpans(li * writeByte, writeByte)
                Codec.Write(writeDtype, spans[1].buffer, spans[1].offset, temps[#temps])
            end
        end,
    }
    return kernel
end
-- Replay adapters for Tensor-side closure ops (map/map2/sum_expr):
-- replays by calling the same Tensor method (single source; no kernel
-- duplication). In-thread full-range like fused steps: closures cannot
-- cross VMs. Skipped by the compiler cache (closures differ per call).
function FusedKernel.BuildMap(payload: Types.ClosurePayload): Types.Kernel
    local kind: string = payload.kind
    local inputCount = if kind == "map2" then 2 else 1
    local kernel: Types.Kernel = {
        name = "replay_" .. kind,
        kind = Enums.KernelKind.Specialized,
        signature = {operation = kind, dtype = nil, device = Enums.Device.CPU, inputCount = inputCount, outputCount = 1, kind = Enums.KernelKind.Specialized},
        canExecute = function() return true end,
        execute = function(_, ctx: Types.KernelContext)
            local ins = ctx.inputs
            local out: Types.Tensor
            if kind == "map" then
                out = (ins[1] :: Types.Tensor):map(payload.fn, payload.dfn)
            elseif kind == "map2" then
                out = (ins[1] :: Types.Tensor):map2(ins[2], payload.fn)
            else
                out = (ins[1] :: Types.Tensor):sum_expr(payload.dim, payload.fn)
            end
            ctx.outputs[1] = out
        end,
    }
    return kernel
end
return FusedKernel