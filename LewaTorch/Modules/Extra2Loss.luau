--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Extra2Loss  torch.nn.*Loss classes (merged into LewaTorch.Modules)
-- Class labels are 1-based. ignore_index default is -100.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module
local Functional = require(script.Parent.Parent.NN.Functional)
local Enums = Types.Enums

local M = {}

export type Reduction = "mean" | "sum" | "none"
export type ReductionArg = Reduction | { reduction: Reduction? }
export type LossOptions = {
    reduction: Reduction?,
    ignore_index: number?,
    label_smoothing: number?,
    weight: Tensor?,
    log_input: boolean?,
    full: boolean?,
    eps: number?,
    blank: number?,
    zero_infinity: boolean?,
    var: Tensor?,
    margin: number?,
    p: number?,
    swap: boolean?,
    delta: number?,
    beta: number?,
}
export type ClassLike = {
    __index: ClassLike?,
    __call: ((self: ClassLike, ...RuntimeValue) -> RuntimeValue)?,
}


local function newClass(name: string)
    local Cls = {}
    Cls.__index = Cls
    setmetatable(Cls, { __index = ModuleBase })
    Cls.__call = ModuleBase.__call
    return Cls
end

local function newOf(Cls: ClassLike, name: string): Module
    return setmetatable(ModuleBase.new(name), Cls) :: Module
end

local function validateReduction(r: RuntimeValue, name: string): string
    assert(r == "mean" or r == "sum" or r == "none", name .. ': reduction must be "mean", "sum" or "none"')
    return r
end

local function reductionFromArg(v: RuntimeValue, name: string): string
    if v == nil then return "mean" end
    if type(v) == "string" then return validateReduction(v, name) end
    if type(v) == "table" then return validateReduction(v.reduction or "mean", name) end
    error(name .. ": reduction must be a string or an opts table")
end

local function reduceElem(elem: Tensor, red: string): Tensor
    validateReduction(red, "loss")
    if red == "mean" then return elem:mean() end
    if red == "sum" then return elem:sum() end
    return elem
end

local function shapeText(shape: { number }): string
    local parts = table.create(#shape)
    for i = 1, #shape do parts[i] = tostring(shape[i]) end
    return "{" .. table.concat(parts, ", ") .. "}"
end

local function lossPair(name: string, input: Tensor, target: Tensor, unitRange: boolean): ()
    if typeof(input) ~= "table" or input.shape == nil then
        error(name .. ": input must be a Tensor, got " .. typeof(input), 2)
    end
    if typeof(target) ~= "table" or target.shape == nil then
        error(name .. ": target must be a Tensor, got " .. typeof(target), 2)
    end
    local same = #input.shape == #target.shape
    if same then
        for i = 1, #input.shape do
            if input.shape[i] ~= target.shape[i] then same = false break end
        end
    end
    if not same then
        error(name .. ": target shape mismatch of " .. shapeText(target.shape) .. ", expected " .. shapeText(input.shape), 2)
    end
    if unitRange and target.numel > 0 then
        for _, v in ipairs(target:to_table()) do
            if v ~= v or v == math.huge or v == -math.huge then
                error(name .. ": target values must be in [0, 1], got non-finite value " .. tostring(v), 2)
            end
        end
        local lo = target:min():item()
        local hi = target:max():item()
        if lo < 0 or hi > 1 then
            error(name .. ": target values must be in [0, 1], got min=" .. tostring(lo) .. ", max=" .. tostring(hi), 2)
        end
    end
end

local function softplus(t: number): number
    if t > 30 then return t end
    return math.log(1 + math.exp(t))
end

local function targetMask(target: Tensor, ignoreIndex: number?): Tensor?
    if ignoreIndex == nil then return nil end
    return target:map(function(v: number): number
        if v == ignoreIndex then return 0 end
        return 1
    end)
end

local function classTargetShape(name: string, logp: Tensor, target: Tensor): ()
    if typeof(logp) ~= "table" or logp.shape == nil then
        error(name .. ": input must be a Tensor, got " .. typeof(logp), 2)
    end
    if typeof(target) ~= "table" or target.shape == nil then
        error(name .. ": target must be a Tensor, got " .. typeof(target), 2)
    end
    if logp.ndim < 2 then
        error(name .. ": input must have at least 2 dimensions [N, C], got " .. shapeText(logp.shape), 2)
    end
    local nd = logp.ndim
    local rows = 1
    for i = 1, nd - 1 do rows *= logp.shape[i] end
    local ts = target.shape
    local ok = false
    if #ts == 0 then
        ok = rows == 1
    elseif #ts == 1 and ts[1] == rows then
        ok = true
    elseif #ts == nd - 1 then
        ok = true
        for i = 1, #ts do
            if ts[i] ~= logp.shape[i] then ok = false break end
        end
    elseif #ts == nd and ts[nd] == 1 then
        ok = true
        for i = 1, nd - 1 do
            if ts[i] ~= logp.shape[i] then ok = false break end
        end
    end
    if not ok then
        local expected = table.create(nd - 1)
        for i = 1, nd - 1 do expected[i] = logp.shape[i] end
        error(name .. ": target shape mismatch of " .. shapeText(ts) .. ", expected " .. shapeText(expected) .. " (leading dims of input " .. shapeText(logp.shape) .. ")", 2)
    end
end

local function checkClassWeight(name: string, weight: Tensor, classes: number): ()
    if typeof(weight) ~= "table" or weight.shape == nil then
        error(name .. ": weight must be a Tensor, got " .. typeof(weight), 2)
    end
    if #weight.shape ~= 1 or weight.shape[1] ~= classes then
        error(name .. ": weight shape mismatch of " .. shapeText(weight.shape) .. ", expected {" .. tostring(classes) .. "}", 2)
    end
end

local function gatherClass(name: string, logp: Tensor, target: Tensor): Tensor
    classTargetShape(name, logp, target)
    assert(target.requires_grad ~= true, "loss target cannot require grad")
    local idx = target
    local unsq = false
    if target.ndim == logp.ndim - 1 then
        idx = target:unsqueeze(logp.ndim)
        unsq = true
    end
    local sel = logp:gather(logp.ndim, idx)
    if unsq then sel = sel:squeeze(logp.ndim) end
    return sel
end

-- MSE / L1 --------------------------------------------------------------
local MSELoss = newClass("MSELoss")
function MSELoss.new(reduction: ReductionArg?): Module
    local self = newOf(MSELoss, "MSELoss")
    self.reduction = reductionFromArg(reduction, "MSELoss")
    return self
end
function MSELoss:forward(input: Tensor, target: Tensor): Tensor
    return reduceElem(input:sub(target):pow(2), self.reduction)
end
M.MSELoss = MSELoss

local L1Loss = newClass("L1Loss")
function L1Loss.new(reduction: ReductionArg?): Module
    local self = newOf(L1Loss, "L1Loss")
    self.reduction = reductionFromArg(reduction, "L1Loss")
    return self
end
function L1Loss:forward(input: Tensor, target: Tensor): Tensor
    return reduceElem(input:sub(target):abs(), self.reduction)
end
M.L1Loss = L1Loss

-- SmoothL1 / Huber ------------------------------------------------------
local SmoothL1Loss = newClass("SmoothL1Loss")
function SmoothL1Loss.new(reduction: ReductionArg?, beta: number?): Module
    local self = newOf(SmoothL1Loss, "SmoothL1Loss")
    local o = if type(reduction) == "table" then reduction else {}
    self.reduction = reductionFromArg(reduction, "SmoothL1Loss")
    self.beta = if beta ~= nil then beta elseif o.beta ~= nil then o.beta else 1.0
    if type(reduction) == "number" and beta == nil then self.beta = reduction; self.reduction = "mean" end
    assert(type(self.beta) == "number" and self.beta > 0, "SmoothL1Loss: beta must be positive")
    return self
end
function SmoothL1Loss:forward(input: Tensor, target: Tensor): Tensor
    if self.reduction == "mean" then return Functional.smooth_l1_loss(input, target, self.beta) end
    if self.reduction == "sum" then return Functional.smooth_l1_loss(input, target, self.beta):mul(input.numel) end
    local d = input:sub(target):abs()
    return d:map(function(v: number): number
        if v < self.beta then return 0.5 * v * v / self.beta end
        return v - 0.5 * self.beta
    end, function(v: number): number
        if v < self.beta then return v / self.beta end
        return 1
    end)
end
M.SmoothL1Loss = SmoothL1Loss

local HuberLoss = newClass("HuberLoss")
function HuberLoss.new(reduction: ReductionArg?, delta: number?): Module
    local self = newOf(HuberLoss, "HuberLoss")
    local o = if type(reduction) == "table" then reduction else {}
    self.reduction = reductionFromArg(reduction, "HuberLoss")
    self.delta = if delta ~= nil then delta elseif o.delta ~= nil then o.delta else 1.0
    if type(reduction) == "number" and delta == nil then self.delta = reduction; self.reduction = "mean" end
    assert(type(self.delta) == "number" and self.delta > 0, "HuberLoss: delta must be positive")
    return self
end
function HuberLoss:forward(input: Tensor, target: Tensor): Tensor
    if self.reduction == "mean" then return Functional.huber_loss(input, target, self.delta) end
    if self.reduction == "sum" then return Functional.huber_loss(input, target, self.delta):mul(input.numel) end
    local d = input:sub(target):abs()
    return d:map(function(v: number): number
        if v < self.delta then return 0.5 * v * v end
        return self.delta * (v - 0.5 * self.delta)
    end, function(v: number): number
        if v < self.delta then return v end
        return self.delta
    end)
end
M.HuberLoss = HuberLoss

-- CrossEntropy / NLL ----------------------------------------------------
local CrossEntropyLoss = newClass("CrossEntropyLoss")
function CrossEntropyLoss.new(opts: LossOptions | Tensor?): Module
    local self = newOf(CrossEntropyLoss, "CrossEntropyLoss")
    local o: LossOptions | Tensor = opts or {}
    if type(o) == "table" and o.shape ~= nil then o = { weight = o } end
    assert(type(o) == "table", "CrossEntropyLoss: opts must be a table")
    self.reduction = validateReduction(o.reduction or "mean", "CrossEntropyLoss")
    self.ignore_index = if o.ignore_index == nil then -100 else o.ignore_index
    self.label_smoothing = if o.label_smoothing == nil then 0.0 else o.label_smoothing
    assert(type(self.ignore_index) == "number", "CrossEntropyLoss: ignore_index must be a number")
    assert(type(self.label_smoothing) == "number" and self.label_smoothing >= 0 and self.label_smoothing < 1,
        "CrossEntropyLoss: label_smoothing must be in [0, 1)")
    self.class_weight = nil
    if o.weight ~= nil then
        assert(type(o.weight) == "table" and o.weight.shape ~= nil, "CrossEntropyLoss: weight must be a Tensor")
        self:register_buffer("weight", o.weight:detach():clone())
        self.class_weight = o.weight
    end
    return self
end
function CrossEntropyLoss:forward(input: Tensor, target: Tensor): Tensor
    validateReduction(self.reduction, "CrossEntropyLoss")
    classTargetShape("CrossEntropyLoss", input, target)
    local logp = Functional.log_softmax(input, input.ndim)
    local sel = gatherClass("CrossEntropyLoss", logp, target):neg()
    local eps = self.label_smoothing
    local C = input.shape[input.ndim]
    if self.class_weight ~= nil then checkClassWeight("CrossEntropyLoss", self.class_weight, C) end
    if eps > 0 then
        local smooth = logp:sum(input.ndim, true):div(C):mul(-eps)
        local unsq = target.ndim == input.ndim - 1
        local smoothFlat = if unsq then smooth:squeeze(input.ndim) else smooth
        sel = sel:mul(1 - eps):add(smoothFlat)
    end
    local factor: Tensor? = nil
    local mask = targetMask(target, self.ignore_index)
    if self.class_weight ~= nil then
        local wv = self.class_weight:to_table()
        local tv = target:to_table()
        local sv = sel:to_table()
        local wf = table.create(#tv)
        for i = 1, #tv do
            local t = tv[i]
            if mask ~= nil and t == self.ignore_index then
                wf[i] = 0
            else
                assert(t == math.floor(t) and t >= 1 and t <= C, "CrossEntropyLoss: target class out of range")
                wf[i] = wv[t]
            end
        end
        local wTensor = require(script.Parent.Parent.ExtraCommon).fromFlat(sel.shape, wf, sel.dtype)
        local weighted = sel:mul(wTensor)
        if self.reduction == "none" then return weighted end
        if self.reduction == "sum" then return weighted:sum() end
        local denom = 0
        for i = 1, #wf do denom += wf[i] end
        if denom == 0 then denom = 1 end
        return weighted:sum():div(denom)
    end
    if mask ~= nil then
        sel = sel:mul(mask)
        if self.reduction == "none" then return sel end
        if self.reduction == "sum" then return sel:sum() end
        local msum = mask:sum()
        local cnt = msum:item()
        if cnt == 0 then return sel:sum() end
        return sel:sum():div(cnt)
    end
    return reduceElem(sel, self.reduction)
end
M.CrossEntropyLoss = CrossEntropyLoss

local NLLLoss = newClass("NLLLoss")
function NLLLoss.new(opts: LossOptions | Tensor?): Module
    local self = newOf(NLLLoss, "NLLLoss")
    local o: LossOptions | Tensor = opts or {}
    if type(o) == "table" and o.shape ~= nil then o = { weight = o } end
    assert(type(o) == "table", "NLLLoss: opts must be a table")
    self.reduction = validateReduction(o.reduction or "mean", "NLLLoss")
    self.ignore_index = if o.ignore_index == nil then -100 else o.ignore_index
    self.class_weight = o.weight
    return self
end
function NLLLoss:forward(input: Tensor, target: Tensor): Tensor
    validateReduction(self.reduction, "NLLLoss")
    classTargetShape("NLLLoss", input, target)
    local sel = gatherClass("NLLLoss", input, target):neg()
    local mask = targetMask(target, self.ignore_index)
    if self.class_weight ~= nil then
        local C = input.shape[input.ndim]
        checkClassWeight("NLLLoss", self.class_weight, C)
        local wv = self.class_weight:to_table()
        local tv = target:to_table()
        local wf = table.create(#tv)
        for i = 1, #tv do
            local t = tv[i]
            if mask ~= nil and t == self.ignore_index then wf[i] = 0
            else
                assert(t == math.floor(t) and t >= 1 and t <= C, "NLLLoss: target class out of range")
                wf[i] = wv[t]
            end
        end
        local C2 = require(script.Parent.Parent.ExtraCommon)
        local weighted = sel:mul(C2.fromFlat(sel.shape, wf, sel.dtype))
        if self.reduction == "none" then return weighted end
        if self.reduction == "sum" then return weighted:sum() end
        local denom = 0
        for i = 1, #wf do denom += wf[i] end
        if denom == 0 then denom = 1 end
        return weighted:sum():div(denom)
    end
    if mask ~= nil then
        sel = sel:mul(mask)
        if self.reduction == "none" then return sel end
        if self.reduction == "sum" then return sel:sum() end
        local cnt = mask:sum():item()
        if cnt == 0 then return sel:sum() end
        return sel:sum():div(cnt)
    end
    return reduceElem(sel, self.reduction)
end
M.NLLLoss = NLLLoss

-- KLDiv / Poisson / Gaussian -------------------------------------------
local KLDivLoss = newClass("KLDivLoss")
function KLDivLoss.new(reduction: ReductionArg?): Module
    local self = newOf(KLDivLoss, "KLDivLoss")
    self.reduction = reductionFromArg(reduction, "KLDivLoss")
    return self
end
function KLDivLoss:forward(input: Tensor, target: Tensor): Tensor
    local elem = input:map2(target, function(xin: number, xt: number): number
        if xt > 0 then return xt * (math.log(xt) - xin) end
        return 0
    end)
    return reduceElem(elem, self.reduction)
end
M.KLDivLoss = KLDivLoss

local PoissonNLLLoss = newClass("PoissonNLLLoss")
function PoissonNLLLoss.new(log_input: LossOptions | boolean?, full: boolean?, eps: number?, reduction: ReductionArg?): Module
    local self = newOf(PoissonNLLLoss, "PoissonNLLLoss")
    if type(log_input) == "table" then
        local o = log_input
        self.log_input = o.log_input ~= false
        self.full = o.full == true
        self.eps = o.eps or 1e-8
        self.reduction = validateReduction(o.reduction or "mean", "PoissonNLLLoss")
    else
        self.log_input = if log_input == nil then true else log_input
        self.full = full == true
        self.eps = eps or 1e-8
        self.reduction = reductionFromArg(reduction, "PoissonNLLLoss")
    end
    return self
end
function PoissonNLLLoss:forward(input: Tensor, target: Tensor): Tensor
    local red = self.reduction
    if red == "mean" then
        return Functional.poisson_nll_loss(input, target, self.log_input, self.full, self.eps)
    end
    local elem = input:map2(target, function(x: number, t: number): number
        local loss
        if self.log_input then
            loss = math.exp(x) - t * x
        else
            loss = x - t * math.log(x + self.eps)
        end
        if self.full then
            if t > 0 then loss += t * math.log(t) - t + 0.5 * math.log(2 * math.pi * t) end
        end
        return loss
    end)
    return reduceElem(elem, red)
end
M.PoissonNLLLoss = PoissonNLLLoss

local GaussianNLLLoss = newClass("GaussianNLLLoss")
function GaussianNLLLoss.new(var: LossOptions | Tensor?, eps: number?, reduction: ReductionArg?, full: boolean?): Module
    local self = newOf(GaussianNLLLoss, "GaussianNLLLoss")
    if type(var) == "table" and var.shape == nil then
        local o = var
        self.var = o.var
        self.eps = o.eps or 1e-6
        self.reduction = validateReduction(o.reduction or "mean", "GaussianNLLLoss")
        self.full = o.full == true
    else
        self.var = var
        self.eps = eps or 1e-6
        self.reduction = reductionFromArg(reduction, "GaussianNLLLoss")
        self.full = full == true
    end
    return self
end
function GaussianNLLLoss:forward(input: Tensor, target: Tensor, variance: Tensor?): Tensor
    local v = variance or self.var
    assert(v ~= nil and v.shape ~= nil, "GaussianNLLLoss: variance must be given")
    local vt = v:clamp(self.eps, math.huge)
    local elem = input:sub(target):pow(2):div(vt):add(vt:log()):mul(0.5)
    if self.full then elem = elem:add(0.5 * math.log(2 * math.pi)) end
    return reduceElem(elem, self.reduction)
end
M.GaussianNLLLoss = GaussianNLLLoss

local CTCLoss = newClass("CTCLoss")
function CTCLoss.new(blank: LossOptions | number?, reduction: ReductionArg?, zero_infinity: boolean?): Module
    local self = newOf(CTCLoss, "CTCLoss")
    if type(blank) == "table" then
        local o = blank
        self.blank = if o.blank == nil then 1 else o.blank
        self.reduction = validateReduction(o.reduction or "mean", "CTCLoss")
        self.zero_infinity = o.zero_infinity == true
    else
        self.blank = if blank == nil then 1 else blank
        self.reduction = reductionFromArg(reduction, "CTCLoss")
        self.zero_infinity = zero_infinity == true
    end
    return self
end
function CTCLoss:forward(log_probs: Tensor, targets: Tensor, input_lengths: Tensor, target_lengths: Tensor): Tensor
    if not self.zero_infinity then
        return Functional.ctc_loss(log_probs, targets, input_lengths, target_lengths, self.blank, self.reduction)
    end
    local per = Functional.ctc_loss(log_probs, targets, input_lengths, target_lengths, self.blank, "none")
    local clean = per:masked_fill(per:isfinite():eq(0), 0)
    if self.reduction == "mean" then return clean:mean() end
    if self.reduction == "sum" then return clean:sum() end
    return clean
end
M.CTCLoss = CTCLoss

-- Margin / hinge / triplet / cosine ------------------------------------
local MarginRankingLoss = newClass("MarginRankingLoss")
function MarginRankingLoss.new(margin: number?, reduction: ReductionArg?): Module
    if margin ~= nil then
        assert(type(margin) == "number" and margin == margin and margin ~= math.huge and margin ~= -math.huge,
            "MarginRankingLoss margin must be a finite number, got " .. tostring(margin))
    end
    local self = newOf(MarginRankingLoss, "MarginRankingLoss")
    self.margin = if margin == nil then 0.0 else margin
    self.reduction = reductionFromArg(reduction, "MarginRankingLoss")
    return self
end
function MarginRankingLoss:forward(input1: Tensor, input2: Tensor, target: Tensor): Tensor
    local elem = input1:sub(input2):mul(target):neg():add(self.margin):clamp(0, math.huge)
    return reduceElem(elem, self.reduction)
end
M.MarginRankingLoss = MarginRankingLoss

local HingeEmbeddingLoss = newClass("HingeEmbeddingLoss")
function HingeEmbeddingLoss.new(margin: number?, reduction: ReductionArg?): Module
    if margin ~= nil then
        assert(type(margin) == "number" and margin == margin and margin ~= math.huge and margin ~= -math.huge,
            "HingeEmbeddingLoss margin must be a finite number, got " .. tostring(margin))
    end
    local self = newOf(HingeEmbeddingLoss, "HingeEmbeddingLoss")
    self.margin = if margin == nil then 1.0 else margin
    self.reduction = reductionFromArg(reduction, "HingeEmbeddingLoss")
    return self
end
function HingeEmbeddingLoss:forward(input: Tensor, target: Tensor): Tensor
    local elem = input:map2(target, function(x: number, t: number): number
        if t == 1 then return x end
        local v = self.margin - x
        if v > 0 then return v end
        return 0
    end)
    return reduceElem(elem, self.reduction)
end
M.HingeEmbeddingLoss = HingeEmbeddingLoss

local TripletMarginLoss = newClass("TripletMarginLoss")
function TripletMarginLoss.new(margin: LossOptions | number?, p: number?, reduction: ReductionArg?, eps: number?, swap: boolean?): Module
    local self = newOf(TripletMarginLoss, "TripletMarginLoss")
    local o = if type(margin) == "table" then margin else nil
    if o ~= nil then
        self.margin = if o.margin == nil then 1.0 else o.margin
        self.p = if o.p == nil then 2.0 else o.p
        self.reduction = validateReduction(o.reduction or "mean", "TripletMarginLoss")
        self.eps = if o.eps == nil then 1e-6 else o.eps
        self.swap = o.swap == true
    else
        self.margin = if margin == nil then 1.0 else margin
        self.p = if p == nil then 2.0 else p
        self.reduction = reductionFromArg(reduction, "TripletMarginLoss")
        self.eps = if eps == nil then 1e-6 else eps
        self.swap = swap == true
    end
    return self
end
function TripletMarginLoss:forward(anchor: Tensor, positive: Tensor, negative: Tensor): Tensor
    local dpos = Functional.pairwise_distance(anchor, positive, self.p, self.eps)
    local dneg = Functional.pairwise_distance(anchor, negative, self.p, self.eps)
    if self.swap then
        local dswap = Functional.pairwise_distance(positive, negative, self.p, self.eps)
        dneg = dneg:where(dneg:le(dswap), dswap)
    end
    local elem = dpos:sub(dneg):add(self.margin):clamp(0, math.huge)
    if self.reduction == "mean" then return elem:mean() end
    if self.reduction == "sum" then return elem:sum() end
    return elem
end
M.TripletMarginLoss = TripletMarginLoss

local CosineEmbeddingLoss = newClass("CosineEmbeddingLoss")
function CosineEmbeddingLoss.new(margin: LossOptions | number?, reduction: ReductionArg?): Module
    local self = newOf(CosineEmbeddingLoss, "CosineEmbeddingLoss")
    if type(margin) == "table" then
        local o = margin
        self.margin = if o.margin == nil then 0.0 else o.margin
        self.reduction = validateReduction(o.reduction or "mean", "CosineEmbeddingLoss")
    else
        self.margin = if margin == nil then 0.0 else margin
        self.reduction = reductionFromArg(reduction, "CosineEmbeddingLoss")
    end
    return self
end
function CosineEmbeddingLoss:forward(input1: Tensor, input2: Tensor, target: Tensor): Tensor
    local similarity = Functional.cosine_similarity(input1, input2)
    local loss = target:map2(similarity, function(t: number, s: number): number
        if t > 0 then return 1 - s end
        return math.max(0, s - self.margin)
    end)
    if self.reduction == "mean" then return loss:mean() end
    if self.reduction == "sum" then return loss:sum() end
    return loss
end
M.CosineEmbeddingLoss = CosineEmbeddingLoss

-- Multi-margin / multi-label / soft margin -----------------------------
local MultiMarginLoss = newClass("MultiMarginLoss")
function MultiMarginLoss.new(p: LossOptions | number?, margin: number?, weight: Tensor?, reduction: ReductionArg?): Module
    local self = newOf(MultiMarginLoss, "MultiMarginLoss")
    if type(p) == "table" and p.shape == nil then
        local o = p
        self.p = if o.p == nil then 1 else o.p
        self.margin = if o.margin == nil then 1.0 else o.margin
        self.class_weight = o.weight
        self.reduction = validateReduction(o.reduction or "mean", "MultiMarginLoss")
    else
        self.p = if p == nil then 1 else p
        self.margin = if margin == nil then 1.0 else margin
        self.class_weight = weight
        self.reduction = reductionFromArg(reduction, "MultiMarginLoss")
    end
    return self
end
function MultiMarginLoss:forward(input: Tensor, target: Tensor): Tensor
    return Functional.multi_margin_loss(input, target, self.p, self.margin, self.class_weight, self.reduction)
end
M.MultiMarginLoss = MultiMarginLoss

local MultiLabelMarginLoss = newClass("MultiLabelMarginLoss")
function MultiLabelMarginLoss.new(reduction: ReductionArg?): Module
    local self = newOf(MultiLabelMarginLoss, "MultiLabelMarginLoss")
    self.reduction = reductionFromArg(reduction, "MultiLabelMarginLoss")
    return self
end
function MultiLabelMarginLoss:forward(input: Tensor, target: Tensor): Tensor
    return Functional.multi_label_margin_loss(input, target, self.reduction)
end
M.MultiLabelMarginLoss = MultiLabelMarginLoss

local SoftMarginLoss = newClass("SoftMarginLoss")
function SoftMarginLoss.new(reduction: ReductionArg?): Module
    local self = newOf(SoftMarginLoss, "SoftMarginLoss")
    self.reduction = reductionFromArg(reduction, "SoftMarginLoss")
    return self
end
function SoftMarginLoss:forward(input: Tensor, target: Tensor): Tensor
    return Functional.soft_margin_loss(input, target, self.reduction)
end
M.SoftMarginLoss = SoftMarginLoss

local BCEWithLogitsLoss = newClass("BCEWithLogitsLoss")
function BCEWithLogitsLoss.new(reduction: ReductionArg?): Module
    local self = newOf(BCEWithLogitsLoss, "BCEWithLogitsLoss")
    self.reduction = reductionFromArg(reduction, "BCEWithLogitsLoss")
    return self
end
function BCEWithLogitsLoss:forward(input: Tensor, target: Tensor): Tensor
    lossPair("BCEWithLogitsLoss", input, target, true)
    local elem = input:map2(target, function(x: number, t: number): number
        local maxv = if x > 0 then x else 0
        return maxv - x * t + math.log(1 + math.exp(-math.abs(x)))
    end)
    return reduceElem(elem, self.reduction)
end
M.BCEWithLogitsLoss = BCEWithLogitsLoss

local BCELoss = newClass("BCELoss")
function BCELoss.new(reduction: ReductionArg?): Module
    local self = newOf(BCELoss, "BCELoss")
    self.reduction = reductionFromArg(reduction, "BCELoss")
    return self
end
function BCELoss:forward(input: Tensor, target: Tensor): Tensor
    lossPair("BCELoss", input, target, true)
    local elem = input:map2(target, function(x: number, t: number): number
        local p = math.clamp(x, 1e-12, 1 - 1e-12)
        return -(t * math.log(p) + (1 - t) * math.log(1 - p))
    end)
    return reduceElem(elem, self.reduction)
end
M.BCELoss = BCELoss

local MultiLabelSoftMarginLoss = newClass("MultiLabelSoftMarginLoss")
function MultiLabelSoftMarginLoss.new(weight: LossOptions | Tensor?, reduction: ReductionArg?): Module
    local self = newOf(MultiLabelSoftMarginLoss, "MultiLabelSoftMarginLoss")
    if type(weight) == "table" and weight.shape == nil then
        local o = weight
        self.class_weight = o.weight
        self.reduction = validateReduction(o.reduction or "mean", "MultiLabelSoftMarginLoss")
    else
        self.class_weight = weight
        self.reduction = reductionFromArg(reduction, "MultiLabelSoftMarginLoss")
    end
    return self
end
function MultiLabelSoftMarginLoss:forward(input: Tensor, target: Tensor): Tensor
    local elem = input:map2(target, function(x: number, t: number): number
        local maxv = if x > 0 then x else 0
        return maxv - x * t + math.log(1 + math.exp(-math.abs(x)))
    end)
    if self.class_weight ~= nil then elem = elem:mul(self.class_weight) end
    return reduceElem(elem, self.reduction)
end
M.MultiLabelSoftMarginLoss = MultiLabelSoftMarginLoss

return M
