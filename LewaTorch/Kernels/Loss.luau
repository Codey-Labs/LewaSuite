--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Kernels.Loss  CTC forward DP (labels are 1-based; blank defaults to 1)
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local Tensor = require(script.Parent.Parent.Core.Tensor.Tensor)
local Registry = require(script.Parent.Registry)
local Enums = Types.Enums
type Kernel = Types.Kernel
type KernelContext = Types.KernelContext

type NumericValue = number | Types.UInt64Value | Types.Int64Value | Types.UInt128Value | Types.Int128Value
local function num(v: NumericValue): number
    if typeof(v) == "number" then return v end
    local t = v :: {lo: number?, w0: number?}
    if t.lo ~= nil then return t.lo end
    if t.w0 ~= nil then return t.w0 end
    error("ctc: non-numeric length/label")
end
local function logaddexp(a: number, b: number): number
    if a == -math.huge then return b end
    if b == -math.huge then return a end
    local m = if a > b then a else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))
end
-- Extended label sequence for batch n (1-based blanks interleaved).
local function extend(targets: Types.Tensor, n: number, sLen: number, blank: number): {number}
    local y: {number} = {}
    for i = 1, sLen do
        table.insert(y, blank)
        table.insert(y, num(targets:get({n, i})))
    end
    table.insert(y, blank)
    return y
end
local ctcKernel: Kernel = {
    name="ctc",
    kind=Enums.KernelKind.Generic,
    signature={operation="ctc", dtype=nil, device=Enums.Device.CPU, inputCount=4, outputCount=1, kind=Enums.KernelKind.Generic},
    canExecute=function() return true end,
    execute=function(_, ctx: KernelContext)
        local lp = ctx.inputs[1] :: Types.Tensor
        local targets = ctx.inputs[2] :: Types.Tensor
        local inLens = ctx.inputs[3] :: Types.Tensor
        local tarLens = ctx.inputs[4] :: Types.Tensor
        local blank = ctx.execution.blank or 1
        local T, N = lp.shape[1], lp.shape[2]
        local out = ctx.outputs[1] :: Types.Tensor
        if not out then
            out = Tensor.new({N}, {dtype=lp.dtype})
            ctx.outputs[1]=out
        end
        local s, e = 0, N
        if ctx.workRange then s=ctx.workRange[1];e=ctx.workRange[2] end
        for nb=s,e-1 do
            local n = nb + 1
            local Tn = num(inLens:get({n}))
            local Sn = num(tarLens:get({n}))
            assert(Tn >= 1 and Tn <= T, "ctc input length out of range")
            assert(Sn >= 0, "ctc target length negative")
            local y = extend(targets, n, Sn, blank)
            local L2 = #y
            local alpha: {{number}} = table.create(Tn)
            for t=1,Tn do alpha[t] = table.create(L2, -math.huge) end
            alpha[1][1] = lp:get({1, n, y[1]})
            if L2 > 1 then alpha[1][2] = lp:get({1, n, y[2]}) end
            for t=2,Tn do
                for ss=1,L2 do
                    local best = alpha[t-1][ss]
                    if ss > 1 then best = logaddexp(best, alpha[t-1][ss-1]) end
                    if ss > 2 and y[ss] ~= blank and y[ss] ~= y[ss-2] then
                        best = logaddexp(best, alpha[t-1][ss-2])
                    end
                    alpha[t][ss] = lp:get({t, n, y[ss]}) + best
                end
            end
            local total = alpha[Tn][L2]
            if L2 > 1 then total = logaddexp(total, alpha[Tn][L2-1]) end
            out:set_({n}, -total)
        end
    end,
}
Registry.Register(ctcKernel)
return {}