--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.SumExpr
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local RouteMod = require(script.Parent.Route)
local Op = {}
-- Direct loop (not a Router task): the reducer is an arbitrary Lua closure
-- that must never cross the Parallel backend boundary (rule 28), exactly
-- like map/map2. Non-differentiable for the same reason.
function Op.Execute(self: Types.Tensor, dim: Types.Indices?, fn: (ctx: Types.SumContext) -> number): Types.Tensor
    local Tensor = require(script.Parent.Parent.Tensor)
    local StrideMod = require(script.Parent.Parent.Stride)
    local red: {[number]: boolean} = {}
    if dim ~= nil then
        for _, d in ipairs(dim) do
            assert(d >= 1 and d <= self.ndim, "sum_expr dim out of range")
            red[d] = true
        end
    else
        for d = 1, self.ndim do red[d] = true end
    end
    local outShape: {number} = {}
    local keep: {number} = {}
    for d = 1, self.ndim do
        if not red[d] then
            table.insert(outShape, self.shape[d])
            table.insert(keep, d)
        end
    end
    -- Task 174fm: a full reduction keeps the 0D scalar shape {}.
    local out = Tensor.new(outShape, {dtype = self.dtype})
    out:zero_()
    local selfStrides = StrideMod.Contiguous(self.shape)
    local outStrides = StrideMod.Contiguous(outShape)
    for li = 0, self.numel - 1 do
        local sc0: {number} = table.create(self.ndim, 0)
        local r = li
        for d = 1, self.ndim do
            local c = math.floor(r / selfStrides[d])
            r -= c * selfStrides[d]
            sc0[d] = c
        end
        local idx1: {number} = table.create(self.ndim, 1)
        for d = 1, self.ndim do idx1[d] = sc0[d] + 1 end
        local contrib = fn({index = li + 1, indices = idx1, value = self:get(idx1)})
        local oli = 0
        local oidx: {number} = {}
        if #keep > 0 then
            for o = 1, #keep do oli += sc0[keep[o]] * outStrides[o] end
            local rr = oli
            for o = 1, #keep do
                local c = math.floor(rr / outStrides[o])
                rr -= c * outStrides[o]
                oidx[o] = c + 1
            end
        end
        out:set_(oidx, out:get(oidx) + contrib)
    end
    RouteMod.RecordCapture("sum_expr", {self}, out, {kind = "sum_expr", fn = fn, dim = dim}, if dim ~= nil then {dim = dim} else nil)
    return out
end
return Op
