--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Kernels.Shape  pad kernel (views need none; pad materializes)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Registry = require(script.Parent.Registry)
local TensorStride = require(script.Parent.Parent.Core.Tensor.Stride)
local Enums = Types.Enums
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext
local padKernel: Kernel = {
    name="pad",
    kind=Enums.KernelKind.Generic,
    signature={operation="pad", dtype=nil, device=Enums.Device.CPU, inputCount=1, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local input = ctx.inputs[1] :: Types.Tensor
        local c: Types.ExecutionContext = ctx.execution
        local padding = c.padding or {}
        local mode = (c.mode or "constant") :: string
        local value: number = (c.value or 0) :: number
        local nd = input.ndim
        local npad = #padding / 2
        local left: {number} = table.create(nd, 0)
        local right: {number} = table.create(nd, 0)
        for e=0,npad-1 do
            local dd = nd - e
            left[dd] = padding[2*e+1]
            right[dd] = padding[2*e+2]
        end
        local outShape: {number} = {}
        for d=1,nd do outShape[d] = input.shape[d] + left[d] + right[d] end
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new(outShape, {dtype=input.dtype})
            ctx.outputs[1]=out
        end
        local outStrides = TensorStride.Contiguous(outShape)
        local s,e = 0,out.numel
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        local function mapCoord(ic: number, n: number): number?
            if ic >= 1 and ic <= n then return ic end
            if mode == "constant" then return nil end
            if n == 1 then return 1 end
            if mode == "replicate" then return math.clamp(ic, 1, n) end
            if mode == "reflect" then
                local m = ic
                for _ = 1, 100 do
                    if m >= 1 and m <= n then break end
                    if m < 1 then m = 2 - m else m = 2 * n - m end
                end
                return math.clamp(m, 1, n)
            end
            if mode == "circular" then return ((ic - 1) % n) + 1 end
            error("pad: unknown mode " .. tostring(mode))
        end
        for li=s,e-1 do
            local rem = li
            local oc: {number} = table.create(nd, 0)
            for d=1,nd do
                local cc = math.floor(rem / outStrides[d])
                rem -= cc * outStrides[d]
                oc[d] = cc
            end
            local idx: {number} = table.create(nd, 1)
            local useValue = false
            for d=1,nd do
                local m = mapCoord(oc[d] + 1 - left[d], input.shape[d])
                if m == nil then useValue = true; break end
                idx[d] = m
            end
            local oidx: {number} = table.create(nd, 1)
            for d=1,nd do oidx[d] = oc[d] + 1 end
            out:set_(oidx, if useValue then value else input:get(idx))
        end
    end,
}
Registry.Register(padKernel)
return {}
