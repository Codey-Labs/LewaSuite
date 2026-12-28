--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Op.MatMul
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Parent.Parent.Types)
local ConfigMod = require(script.Parent.Parent.Parent.Config.Config)
local Enums = Types.Enums
local Op = {}

-- Task 174gq: PyTorch matmul ranks. 2-D x 2-D stays on the kernel route unchanged. Every other
-- rank is composed from differentiable Tensor ops so there is one autograd path:
--   1-D . 1-D -> dot (shape {1}, same as Tensor:dot)
--   2-D . 1-D -> mv (shape {M})
--   1-D x 2-D -> reshape [1, K] @ [K, N], then squeeze dim 1 (shape {N})
--   N-D batched -> broadcast batch dims with expand, flatten them, bmm, reshape the result
-- A vector operand's added size-1 axis is removed from the final shape.
local function generalMatmul(a: Types.Tensor, b: Types.Tensor): Types.Tensor
    if type(b) ~= "table" or b.shape == nil or b.ndim == nil or type(b.bmm) ~= "function" then
        error("matmul: expected a Tensor as the second argument, got " .. type(b))
    end
    local an, bn = a.ndim, b.ndim
    if an == 0 or bn == 0 then
        error("matmul: both arguments must be at least 1-D, got " .. tostring(an) .. "D and " .. tostring(bn) .. "D")
    end
    if a.dtype ~= b.dtype then
        error("matmul: mixed dtypes " .. tostring(a.dtype) .. " and " .. tostring(b.dtype)
            .. " are not supported; cast one tensor first")
    end
    if an == 1 and bn == 1 then
        return a:dot(b)
    end
    if an == 2 and bn == 1 then
        return a:mv(b)
    end
    local aVec, bVec = an == 1, bn == 1
    local a2 = if aVec then a:reshape({ 1, a.shape[1] }) else a
    local b2 = if bVec then b:reshape({ b.shape[1], 1 }) else b
    local aN, bN = a2.ndim, b2.ndim
    local M, K = a2.shape[aN - 1], a2.shape[aN]
    local K2, N = b2.shape[bN - 1], b2.shape[bN]
    if K ~= K2 then
        error("matmul: inner mismatch [" .. table.concat(a.shape, "x") .. "] @ [" .. table.concat(b.shape, "x") .. "]")
    end
    if aN == 2 and bN == 2 then
        -- Only 1-D x 2-D reaches here: 1-D . 1-D and 2-D . 1-D returned above.
        return a2:matmul(b2):squeeze(1)
    end
    local aNb, bNb = aN - 2, bN - 2
    local nb = math.max(aNb, bNb)
    local batch = table.create(nb, 1)
    for i = 1, nb do
        local ia = i - (nb - aNb)
        local ib = i - (nb - bNb)
        local da = if ia >= 1 then a2.shape[ia] else 1
        local db = if ib >= 1 then b2.shape[ib] else 1
        if da == db then
            batch[i] = da
        elseif da == 1 then
            batch[i] = db
        elseif db == 1 then
            batch[i] = da
        else
            error("matmul: batch dimensions cannot be broadcast [" .. table.concat(a.shape, "x") .. "] @ ["
                .. table.concat(b.shape, "x") .. "]")
        end
    end
    local aFull = table.create(nb + 2, 1)
    local bFull = table.create(nb + 2, 1)
    for i = 1, nb do
        aFull[i] = batch[i]
        bFull[i] = batch[i]
    end
    aFull[nb + 1] = M
    aFull[nb + 2] = K
    bFull[nb + 1] = K
    bFull[nb + 2] = N
    local flatBatch = 1
    for i = 1, nb do
        flatBatch *= batch[i]
    end
    local out = a2:expand(aFull):reshape({ flatBatch, M, K }):bmm(b2:expand(bFull):reshape({ flatBatch, K, N }))
    local finalShape = {}
    for i = 1, nb do
        finalShape[#finalShape + 1] = batch[i]
    end
    if not aVec then
        finalShape[#finalShape + 1] = M
    end
    if not bVec then
        finalShape[#finalShape + 1] = N
    end
    return out:reshape(finalShape)
end

function Op.Execute(self: Types.Tensor, other: Types.Tensor): Types.Tensor
    if self.ndim ~= 2 or type(other) ~= "table" or other.ndim ~= 2 then
        return generalMatmul(self, other)
    end
    local Route = require(script.Parent.Route)
    local cfg = ConfigMod.Resolve(self._configOverride, nil)
    local isGrad = (self.requires_grad or other.requires_grad) and ConfigMod.IsGradEnabled()
    local ctx: Types.ExecutionContext = {
        mode = Enums.ExecutionMode.Eager,
        training = Enums.TrainingMode.Train,
        autograd = if isGrad then Enums.AutogradMode.Enabled else Enums.AutogradMode.Disabled,
        device = self.device,
        dtype = self.dtype,
        Parallel = cfg.Parallel,
        cacheMode = Enums.CacheMode.None,
        cachePath = false,
    }
    local DPP = require(script.Parent.Parent.Parent.Parent.Parallel.DataParallel)
    local ewM = DPP.EffectiveWorkers({self, other})
    if ewM ~= nil then ctx.Parallel = {Workers = ewM} end
    if DPP.ShouldUse("matmul", self, other, ctx) then
        return DPP.Execute("matmul", nil, self, other, ctx)
    end
    return Route.Execute("matmul", {self :: Types.Tensor, other}, ctx)
end
return Op
