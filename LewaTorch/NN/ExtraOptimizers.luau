--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.ExtraOptimizers  additional torch.optim optimizers and schedulers
--
-- Merged into LewaTorch.NN.Optimizers by NN/init.luau. Every optimizer
-- follows the same object shape as SGD/Adam (step, zero_grad, get_lr,
-- set_lr, state_dict, load_state_dict).
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.Parent.ExtraCommon)
local Types = C.Types
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue

export type StateDict = { [string]: RuntimeValue }
export type OptimizerOptions = {
    lr: number?, betas: {number}?, eps: number?, weight_decay: number?,
    amsgrad: boolean?, alpha: number?, momentum: number?, centered: boolean?,
    initial_accumulator_value: number?, lr_decay: number?, rho: number?,
    lambd: number?, t0: number?, max_iter: number?, max_eval: number?,
    tolerance_grad: number?, tolerance_change: number?, history_size: number?,
    beta: number?, gamma: number?, step_size: number?, step_size_up: number?,
    step_size_down: number?, step_sizes: {number}?, base_lr: number?,
    max_lr: number?, total_steps: number?, pct_start: number?, div_factor: number?,
    final_div_factor: number?, anneal_strategy: string?, T_0: number?, T_mult: number?,
    eta_min: number?, milestones: {number}?, total_iters: number?, last_epoch: number?,
    power: number?, factor: number?, start_factor: number?, end_factor: number?,
    mode: string?, etas: {number}?, momentum_decay: number?,
}
export type ParamSource = {parameters: (self: ParamSource) -> {Tensor}} | {Tensor}
export type PackedStepArgs = { n: number, [number]: RuntimeValue? }
export type ClosureFn = () -> RuntimeValue?
export type Optimizer = {
    _params: {Tensor},
    step: (self: Optimizer, ...RuntimeValue) -> RuntimeValue?,
    zero_grad: (self: Optimizer, set_to_none: boolean?) -> (),
    get_lr: (self: Optimizer) -> number,
    set_lr: (self: Optimizer, lr: number) -> (),
    state_dict: (self: Optimizer) -> StateDict,
    load_state_dict: (self: Optimizer, incoming: StateDict) -> Optimizer,
}
export type OptimizerSpec = {
    validateOpts: ((opts: OptimizerOptions) -> ())?,
    makeState: (p: Tensor, opts: OptimizerOptions) -> StateDict,
    step: (p: Tensor, g: Tensor, st: StateDict, lr: number, self: Optimizer, opts: OptimizerOptions, index: number, args: PackedStepArgs) -> (),
}
export type Scheduler = {
    optimizer: Optimizer?,
    last_epoch: number?,
    base_lrs: {number}?,
    step: (self: Scheduler, metric: number?) -> (),
    get_lr: (self: Scheduler) -> number?,
    get_last_lr: ((self: Scheduler) -> {number})?,
    state_dict: (self: Scheduler) -> StateDict,
    load_state_dict: (self: Scheduler, incoming: StateDict) -> Scheduler,
}
export type LrLambda = ((epoch: number) -> number) | { [number]: (epoch: number) -> number }
export type PolynomialLROptions = { total_iters: number, power: number?, last_epoch: number? }

local Optimizers = {}
local ConfigMod = C.Config
local SCHED_FORMAT = 1

local function normalizeParams(target: ParamSource): {Tensor}
    if typeof(target) ~= "table" then
        error("optimizer parameters must be a list of Tensors or a Module with :parameters(), got " .. typeof(target), 2)
    end
    local out = {}
    if type(target.parameters) == "function" then
        out = target:parameters()
    else
        local seen = {}
        for i, p in ipairs(target) do
            if typeof(p) ~= "table" or p.shape == nil then
                error("optimizer parameter " .. i .. " must be a Tensor, got " .. typeof(p), 2)
            end
            if p._lewaTorchRole == "buffer" then
                error("optimizer received a buffer at position " .. i .. "; buffers are state, not parameters", 2)
            end
            if not seen[p] then seen[p] = true; out[#out + 1] = p end
        end
    end
    local D = Types.Enums.DType
    for i, p in ipairs(out) do
        if typeof(p) ~= "table" or p.shape == nil then
            error("optimizer parameter " .. i .. " must be a Tensor, got " .. typeof(p), 2)
        end
        local dt = p.dtype
        if not (dt == D.Float32 or dt == D.Float64 or dt == D.Float16 or dt == D.BFloat16) then
            error("optimizer parameter " .. i .. " has dtype " .. tostring(dt) .. ", which is not floating point; cast it to Float32 or Float64 first", 2)
        end
    end
    return out
end

local function optsOf(opts: OptimizerOptions?, name: string): OptimizerOptions
    if opts ~= nil and type(opts) ~= "table" then
        error(name .. ": opts must be a table, got " .. type(opts), 3)
    end
    return (opts or {}) :: OptimizerOptions
end

local function finiteNumber(v: RuntimeValue): boolean
    return type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge
end
local function checkOptRange(kind: string, field: string, value: RuntimeValue, min: number, max: number?, minOpen: boolean?, maxOpen: boolean?)
    if value == nil then return end
    if not finiteNumber(value) then
        error(kind .. " " .. field .. " must be a finite number, got " .. tostring(value), 3)
    end
    local v = value :: number
    if minOpen then
        assert(v > min, kind .. " " .. field .. " must be > " .. tostring(min) .. ", got " .. tostring(v))
    else
        assert(v >= min, kind .. " " .. field .. " must be >= " .. tostring(min) .. ", got " .. tostring(v))
    end
    if max ~= nil then
        if maxOpen then
            assert(v < max, kind .. " " .. field .. " must be < " .. tostring(max) .. ", got " .. tostring(v))
        else
            assert(v <= max, kind .. " " .. field .. " must be <= " .. tostring(max) .. ", got " .. tostring(v))
        end
    end
end
local function checkOptInteger(kind: string, field: string, value: RuntimeValue, min: number)
    if value == nil then return end
    if not finiteNumber(value) or (value :: number) ~= math.floor(value :: number) or (value :: number) < min then
        error(kind .. " " .. field .. " must be an integer >= " .. tostring(min) .. ", got " .. tostring(value), 3)
    end
end
local function checkOptBetas(kind: string, o: OptimizerOptions)
    if o.betas == nil then return end
    local betas = o.betas
    assert(type(betas) == "table" and #betas == 2, kind .. " betas must be a pair {beta1, beta2}, got " .. tostring(betas))
    for i = 1, 2 do
        local b = betas[i]
        if not finiteNumber(b) or (b :: number) < 0 or (b :: number) >= 1 then
            error(kind .. " betas[" .. i .. "] must be in [0, 1), got " .. tostring(b), 3)
        end
    end
end
local function checkOptTwoPositive(kind: string, field: string, value: RuntimeValue?)
    if value == nil then return end
    local t = value :: {number}
    assert(type(t) == "table" and #t == 2, kind .. " " .. field .. " must be a pair of positive numbers, got " .. tostring(value))
    for i = 1, 2 do
        if not finiteNumber(t[i]) or t[i] <= 0 then
            error(kind .. " " .. field .. "[" .. i .. "] must be a positive finite number, got " .. tostring(t[i]), 3)
        end
    end
end
local function requireSchedOptimizer(name: string, opt: RuntimeValue)
    if type(opt) ~= "table" or type((opt :: Optimizer).get_lr) ~= "function" or type((opt :: Optimizer).set_lr) ~= "function" then
        error(name .. " needs an optimizer with get_lr and set_lr, got " .. type(opt), 3)
    end
end

local function shapeText(t: Tensor): string
    local parts = table.create(t.ndim)
    for i = 1, t.ndim do parts[i] = tostring(t.shape[i]) end
    return "[" .. table.concat(parts, ", ") .. "]"
end

local function resetGrads(ps: {Tensor}, setToNone: boolean?)
    local drop = setToNone ~= false
    for _, p in ipairs(ps) do
        if drop then p:zero_grad()
        elseif p.grad ~= nil then p.grad:zero_() end
    end
end

local function noGradStep(body: () -> ())
    ConfigMod.DoWithGrad(false, body)
end

local function zerosLike(p: Tensor): Tensor
    local z = p:clone()
    z:zero_()
    return z
end

local function sameShape(a: Tensor?, b: Tensor?): boolean
    if a == nil or b == nil or a.ndim ~= b.ndim then return false end
    for i = 1, a.ndim do if a.shape[i] ~= b.shape[i] then return false end end
    return true
end

local function cloneState(v: RuntimeValue): RuntimeValue
    if C.isTensor(v) then return v:clone() end
    if type(v) == "table" then
        local out = {}
        for k, val in pairs(v) do out[k] = cloneState(val) end
        return out
    end
    return v
end

local function restoreInto(dst: StateDict, src: StateDict)
    for k, v in pairs(src) do
        if C.isTensor(v) and C.isTensor(dst[k]) then
            dst[k]:copy_(v)
        elseif type(v) == "table" and type(dst[k]) == "table" then
            restoreInto(dst[k], v)
        else
            dst[k] = cloneState(v)
        end
    end
end

-- Generic optimizer scaffold -------------------------------------------

local function makeOptimizer(params: ParamSource, kind: string, defaultLr: number, opts: OptimizerOptions?, spec: OptimizerSpec): Optimizer
    local ps = normalizeParams(params)
    local o: OptimizerOptions = optsOf(opts, kind)
    if spec.validateOpts ~= nil then spec.validateOpts(o) end
    local lr = o.lr or defaultLr
    assert(type(lr) == "number" and lr >= 0 and lr == lr and lr ~= math.huge, kind .. " needs lr >= 0 (a finite number), got " .. tostring(lr))
    local states: {[Tensor]: StateDict} = {}
    local self: Optimizer
    self = {
        _params = ps,
        step = function(_: Optimizer, ...: RuntimeValue)
            local args = table.pack(...) :: PackedStepArgs
            noGradStep(function()
                for i, p in ipairs(ps) do
                    local g = p.grad
                    if g ~= nil then
                        if typeof(g) ~= "table" or g.shape == nil then
                            error(kind .. ": gradient for parameter " .. i .. " must be a Tensor, got " .. typeof(g), 2)
                        end
                        if not sameShape(g, p) then
                            error(kind .. ": gradient shape mismatch for parameter " .. i .. ": grad has shape " .. shapeText(g) .. ", parameter has shape " .. shapeText(p), 2)
                        end
                        local gDType = g.dtype
                        local D = Types.Enums.DType
                        if not (gDType == D.Float32 or gDType == D.Float64 or gDType == D.Float16 or gDType == D.BFloat16) then
                            error(kind .. ": gradient for parameter " .. i .. " has dtype " .. tostring(gDType) .. ", which is not floating point; cast it to a floating dtype first", 2)
                        end
                        local st = states[p]
                        if st == nil then
                            st = spec.makeState(p, o)
                            states[p] = st
                        end
                        spec.step(p, g, st, lr, self, o, i, args)
                    end
                end
            end)
        end,
        zero_grad = function(_: Optimizer, set_to_none: boolean?) resetGrads(ps, set_to_none) end,
        get_lr = function(_: Optimizer) return lr end,
        set_lr = function(_: Optimizer, v: number)
            assert(type(v) == "number" and v >= 0, kind .. " lr must be non-negative, got " .. tostring(v))
            lr = v
        end,
        state_dict = function(_: Optimizer): StateDict
            local saved: {[number]: RuntimeValue} = {}
            local count = 0
            for i, p in ipairs(ps) do
                local st = states[p]
                if st ~= nil then saved[i] = cloneState(st); count += 1 end
            end
            return { states = saved, count = count, lr = lr, kind = kind, format = 1 }
        end,
        load_state_dict = function(_: Optimizer, incoming: StateDict): Optimizer
            assert(type(incoming) == "table" and type(incoming.states) == "table", kind .. " load_state_dict needs a table with .states")
            if incoming.kind ~= nil then
                assert(incoming.kind == kind, string.format("optimizer state belongs to %s, but this optimizer is %s", tostring(incoming.kind), kind))
            end
            if incoming.strict == true and incoming.count ~= nil then
                assert(incoming.count == #ps, kind .. " state count does not match parameter count")
            end
            for i, entry in pairs(incoming.states) do
                local p = ps[i]
                assert(p ~= nil, kind .. " state refers to an unknown parameter index")
                if type(entry) ~= "table" then
                    error(kind .. " state entry for parameter " .. tostring(i) .. " must be a table, got " .. type(entry), 2)
                end
                if states[p] == nil then states[p] = spec.makeState(p, o) end
                -- shape check every tensor in the entry against existing state
                if type(entry) == "table" then
                    for k, v in pairs(entry) do
                        if C.isTensor(v) and C.isTensor(states[p][k]) then
                            assert(sameShape(v, states[p][k]), string.format("%s state tensor '%s' has wrong shape for parameter %d", kind, tostring(k), i))
                        end
                    end
                end
                restoreInto(states[p], entry)
            end
            if incoming.lr ~= nil then
                assert(type(incoming.lr) == "number" and incoming.lr >= 0, kind .. " state lr must be non-negative")
                lr = incoming.lr
            end
            return self
        end,
    }
    return self
end

-- RMSprop ----------------------------------------------------------------

function Optimizers.RMSprop(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "RMSprop", 1e-2, opts, {
        validateOpts = function(o)
            checkOptRange("RMSprop", "alpha", o.alpha, 0, 1, false, true)
            checkOptRange("RMSprop", "eps", o.eps, 0, nil, true)
            checkOptRange("RMSprop", "momentum", o.momentum, 0)
            checkOptRange("RMSprop", "weight_decay", o.weight_decay, 0)
            if o.centered ~= nil then assert(type(o.centered) == "boolean", "RMSprop centered must be a boolean, got " .. type(o.centered)) end
        end,
        makeState = function(p, o)
            local st = {
                square_avg = zerosLike(p),
                grad_avg = if o and o.centered == true then zerosLike(p) else nil,
                momentum_buffer = if o and (o.momentum or 0) > 0 then zerosLike(p) else nil,
            }
            return st
        end,
        step = function(p, g, st, lr, _, o)
            local alpha = o.alpha or 0.99
            local eps = o.eps or 1e-8
            local wd = o.weight_decay or 0
            local momentum = o.momentum or 0
            local grad = if wd > 0 then g:add(p:mul(wd)) else g
            st.square_avg:copy_(st.square_avg:mul(alpha):add(grad:mul(grad):mul(1 - alpha)))
            local denom
            if o.centered == true then
                st.grad_avg:copy_(st.grad_avg:mul(alpha):add(grad:mul(1 - alpha)))
                denom = st.square_avg:sub(st.grad_avg:mul(st.grad_avg)):clamp(0, math.huge):sqrt():add(eps)
            else
                denom = st.square_avg:sqrt():add(eps)
            end
            if momentum > 0 then
                st.momentum_buffer:copy_(st.momentum_buffer:mul(momentum):add(grad:div(denom)))
                p:copy_(p:sub(st.momentum_buffer:mul(lr)))
            else
                p:copy_(p:sub(grad:div(denom):mul(lr)))
            end
        end,
    })
end

-- Adagrad ----------------------------------------------------------------

function Optimizers.Adagrad(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "Adagrad", 1e-2, opts, {
        validateOpts = function(o)
            checkOptRange("Adagrad", "lr_decay", o.lr_decay, 0)
            checkOptRange("Adagrad", "initial_accumulator_value", o.initial_accumulator_value, 0)
            checkOptRange("Adagrad", "eps", o.eps, 0, nil, true)
            checkOptRange("Adagrad", "weight_decay", o.weight_decay, 0)
        end,
        makeState = function(p, o)
            local init = o.initial_accumulator_value or 0
            local sum = zerosLike(p)
            if init ~= 0 then sum:fill_(init) end
            return { sum = sum, stepCount = 0 }
        end,
        step = function(p, g, st, lr, _, o)
            st.stepCount += 1
            local wd = o.weight_decay or 0
            local lrDecay = o.lr_decay or 0
            local eps = o.eps or 1e-10
            local grad = if wd > 0 then g:add(p:mul(wd)) else g
            st.sum:copy_(st.sum:add(grad:mul(grad)))
            local clr = lr / (1 + (st.stepCount - 1) * lrDecay)
            p:copy_(p:sub(grad:mul(clr):div(st.sum:sqrt():add(eps))))
        end,
    })
end

-- Adadelta ---------------------------------------------------------------

function Optimizers.Adadelta(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "Adadelta", 1.0, opts, {
        validateOpts = function(o)
            checkOptRange("Adadelta", "rho", o.rho, 0, 1, false, true)
            checkOptRange("Adadelta", "eps", o.eps, 0, nil, true)
            checkOptRange("Adadelta", "weight_decay", o.weight_decay, 0)
        end,
        makeState = function(p)
            return { square_avg = zerosLike(p), acc_delta = zerosLike(p) }
        end,
        step = function(p, g, st, lr, _, o)
            local rho = o.rho or 0.9
            local eps = o.eps or 1e-6
            local wd = o.weight_decay or 0
            local grad = if wd > 0 then g:add(p:mul(wd)) else g
            st.square_avg:copy_(st.square_avg:mul(rho):add(grad:mul(grad):mul(1 - rho)))
            local update = st.acc_delta:add(eps):sqrt():div(st.square_avg:add(eps):sqrt()):mul(grad)
            st.acc_delta:copy_(st.acc_delta:mul(rho):add(update:mul(update):mul(1 - rho)))
            p:copy_(p:sub(update:mul(lr)))
        end,
    })
end

-- Adamax -----------------------------------------------------------------

function Optimizers.Adamax(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "Adamax", 2e-3, opts, {
        validateOpts = function(o)
            checkOptBetas("Adamax", o)
            checkOptRange("Adamax", "eps", o.eps, 0, nil, true)
            checkOptRange("Adamax", "weight_decay", o.weight_decay, 0)
        end,
        makeState = function(p)
            return { m = zerosLike(p), u = zerosLike(p), t = 0 }
        end,
        step = function(p, g, st, lr, _, o)
            local betas = o.betas or { 0.9, 0.999 }
            local b1, b2 = betas[1], betas[2]
            local eps = o.eps or 1e-8
            local wd = o.weight_decay or 0
            local grad = if wd > 0 then g:add(p:mul(wd)) else g
            st.m:copy_(st.m:mul(b1):add(grad:mul(1 - b1)))
            st.u:copy_(C.binary(st.u:mul(b2), grad:abs(), function(a, b) return math.max(a, b) end))
            st.t += 1
            local bc1 = 1 - b1 ^ st.t
            p:copy_(p:sub(st.m:div(bc1):mul(lr):div(st.u:add(eps))))
        end,
    })
end

-- ASGD -------------------------------------------------------------------

function Optimizers.ASGD(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "ASGD", 1e-2, opts, {
        validateOpts = function(o)
            checkOptRange("ASGD", "lambd", o.lambd, 0)
            checkOptRange("ASGD", "alpha", o.alpha, 0)
            checkOptRange("ASGD", "t0", o.t0, 0)
            checkOptRange("ASGD", "weight_decay", o.weight_decay, 0)
        end,
        makeState = function(p)
            return { mu = 1, ax = zerosLike(p), ay = zerosLike(p), eta = 0, t = 0 }
        end,
        step = function(p, g, st, lr, _, o)
            local lambd = o.lambd or 1e-4
            local alpha = o.alpha or 0.75
            local t0 = o.t0 or 1e6
            local wd = o.weight_decay or 0
            local grad = if wd > 0 then g:add(p:mul(wd)) else g
            st.t += 1
            local t = st.t
            local eta = lr / ((1 + lambd * lr * t) ^ alpha)
            local mu = if t0 > 0 then 1 / math.max(1, t - t0) else 1
            local ax = p:sub(grad:mul(eta))
            if mu ~= 1 then
                st.ay:copy_(st.ay:mul(1 - mu):add(ax:mul(mu)))
            else
                st.ay:copy_(ax)
            end
            st.eta = eta
            st.mu = mu
            st.ax:copy_(ax)
            p:copy_(st.ay)
        end,
    })
end

-- LBFGS ------------------------------------------------------------------

function Optimizers.LBFGS(params: ParamSource, opts: OptimizerOptions?): Optimizer
    local ps = normalizeParams(params)
    local o: OptimizerOptions = optsOf(opts, "LBFGS")
    local lr = o.lr or 1
    local maxIter = o.max_iter or 20
    local maxEval = o.max_eval or 25
    local tolGrad = o.tolerance_grad or 1e-7
    local tolChange = o.tolerance_change or 1e-9
    local historySize = o.history_size or 100
    if not finiteNumber(lr) or lr < 0 then error("LBFGS lr must be a finite number >= 0, got " .. tostring(lr), 2) end
    if not finiteNumber(maxIter) or maxIter < 1 or maxIter ~= math.floor(maxIter) then error("LBFGS max_iter must be a positive integer, got " .. tostring(maxIter), 2) end
    if not finiteNumber(maxEval) or maxEval < 1 or maxEval ~= math.floor(maxEval) then error("LBFGS max_eval must be a positive integer, got " .. tostring(maxEval), 2) end
    if not finiteNumber(historySize) or historySize < 1 or historySize ~= math.floor(historySize) then error("LBFGS history_size must be a positive integer, got " .. tostring(historySize), 2) end
    if not finiteNumber(tolGrad) or tolGrad < 0 then error("LBFGS tolerance_grad must be a finite number >= 0, got " .. tostring(tolGrad), 2) end
    if not finiteNumber(tolChange) or tolChange < 0 then error("LBFGS tolerance_change must be a finite number >= 0, got " .. tostring(tolChange), 2) end
    local history: {{s: {Tensor}, y: {Tensor}, rho: number}} = {}
    local nEval = 0
    local self: Optimizer

    local function flatGrads(): ({number}, number)
        local flat = {}
        local sq = 0
        for _, p in ipairs(ps) do
            if p.grad ~= nil then
                local gv = C.flatTable(p.grad)
                for i = 1, #gv do flat[#flat + 1] = gv[i]; sq += gv[i] * gv[i] end
            else
                local n = p.numel
                for _ = 1, n do flat[#flat + 1] = 0 end
            end
        end
        return flat, sq
    end

    local function addScaledDir(dir: {number}, scale: number)
        local off = 0
        for _, p in ipairs(ps) do
            local pv = C.flatTable(p)
            for i = 1, p.numel do pv[i] += dir[off + i] * scale end
            p:copy_(C.fromFlat(p.shape, pv, p.dtype))
            off += p.numel
        end
    end

    local function setFlat(newVals: {number})
        local off = 0
        for _, p in ipairs(ps) do
            local pv = table.create(p.numel)
            for i = 1, p.numel do pv[i] = newVals[off + i] end
            p:copy_(C.fromFlat(p.shape, pv, p.dtype))
            off += p.numel
        end
    end

    self = {
        _params = ps,
        step = function(_: Optimizer, closure: ClosureFn)
            assert(type(closure) == "function", "LBFGS step needs a closure that returns the loss")
            local origLoss = closure()
            assert(origLoss ~= nil, "LBFGS closure must return a loss")
            if C.isTensor(origLoss) then origLoss = origLoss:item() end
            local g, sq = flatGrads()
            local gradNorm = math.sqrt(sq)
            if gradNorm <= tolGrad then return origLoss end
            local prevParams = {}
            for _, p in ipairs(ps) do prevParams[#prevParams + 1] = C.flatTable(p) end
            local prevG = table.clone(g)
            local total = #g
            for _ = 1, maxIter do
                -- two-loop recursion on flat arrays via dot products
                local q = table.clone(g)
                local alphas = {}
                local rhos = {}
                local function flattenVec(list)
                    local out = {}
                    for _, t in ipairs(list) do
                        local tv = C.flatTable(t)
                        for i = 1, #tv do out[#out + 1] = tv[i] end
                    end
                    return out
                end
                for idx = #history, 1, -1 do
                    local h = history[idx]
                    local sv = flattenVec(h.s)
                    local yv = flattenVec(h.y)
                    local d = 0
                    for i = 1, total do d += sv[i] * q[i] end
                    local a = h.rho * d
                    alphas[idx] = a
                    for i = 1, total do q[i] -= a * yv[i] end
                end
                local gamma = 1
                if #history > 0 then
                    local h = history[#history]
                    local sFlat, yFlat = {}, {}
                    for _, t in ipairs(h.s) do
                        local tv = C.flatTable(t)
                        for i = 1, #tv do sFlat[#sFlat + 1] = tv[i] end
                    end
                    for _, t in ipairs(h.y) do
                        local tv = C.flatTable(t)
                        for i = 1, #tv do yFlat[#yFlat + 1] = tv[i] end
                    end
                    local sy, yy = 0, 0
                    for i = 1, total do sy += sFlat[i] * yFlat[i]; yy += yFlat[i] * yFlat[i] end
                    if yy > 1e-30 then gamma = sy / yy end
                end
                local r = {}
                for i = 1, total do r[i] = q[i] * gamma end
                for idx = 1, #history do
                    local h = history[idx]
                    local sFlat, yFlat = {}, {}
                    for _, t in ipairs(h.s) do
                        local tv = C.flatTable(t)
                        for i = 1, #tv do sFlat[#sFlat + 1] = tv[i] end
                    end
                    for _, t in ipairs(h.y) do
                        local tv = C.flatTable(t)
                        for i = 1, #tv do yFlat[#yFlat + 1] = tv[i] end
                    end
                    local yr = 0
                    for i = 1, total do yr += yFlat[i] * r[i] end
                    local b = h.rho * yr
                    local diff = alphas[idx] - b
                    for i = 1, total do r[i] += sFlat[i] * diff end
                end
                -- search direction d = -r
                local dir = table.create(total)
                for i = 1, total do dir[i] = -r[i] end
                -- backtracking line search
                local step = lr
                local accepted = false
                local newLoss = origLoss
                local newG = g
                for _ = 1, maxEval do
                    local cur = {}
                    local off = 0
                    for pi, p in ipairs(ps) do
                        local pv = prevParams[pi]
                        for i = 1, p.numel do cur[off + i] = pv[i] + step * dir[off + i] end
                        off += p.numel
                    end
                    setFlat(cur)
                    local trialLoss = closure()
                    if C.isTensor(trialLoss) then trialLoss = trialLoss:item() end
                    local trialG, trialSq = flatGrads()
                    local slope = 0
                    for i = 1, total do slope += g[i] * dir[i] end
                    if trialLoss == trialLoss and trialLoss <= origLoss + 1e-4 * step * slope then
                        accepted = true
                        newLoss = trialLoss
                        newG = trialG
                        break
                    end
                    step *= 0.5
                end
                if not accepted then
                    -- restore previous parameters
                    setFlat(prevParams[1] ~= nil and (function()
                        local all = {}
                        for _, pv in ipairs(prevParams) do for i = 1, #pv do all[#all + 1] = pv[i] end end
                        return all
                    end)() or {})
                    break
                end
                -- compute s and y vectors as per-parameter tensors
                local sList, yList = {}, {}
                local off = 0
                local sy, yy, change = 0, 0, 0
                local curFlat = {}
                for pi, p in ipairs(ps) do
                    local pv = C.flatTable(p)
                    for i = 1, p.numel do curFlat[off + i] = pv[i] end
                    off += p.numel
                end
                for pi, p in ipairs(ps) do
                    local svals, yvals = {}, {}
                    local base = 0
                    for q = 1, pi - 1 do base += ps[q].numel end
                    for i = 1, p.numel do
                        svals[i] = curFlat[base + i] - prevParams[pi][i]
                        yvals[i] = newG[base + i] - prevG[base + i]
                        sy += svals[i] * yvals[i]
                        yy += yvals[i] * yvals[i]
                        change = math.max(change, math.abs(svals[i]))
                    end
                    sList[pi] = C.fromFlat(p.shape, svals, p.dtype)
                    yList[pi] = C.fromFlat(p.shape, yvals, p.dtype)
                end
                if sy > 1e-10 then
                    history[#history + 1] = { s = sList, y = yList, rho = 1 / sy }
                    if #history > historySize then table.remove(history, 1) end
                end
                local newGradNorm = 0
                for i = 1, total do newGradNorm += newG[i] * newG[i] end
                newGradNorm = math.sqrt(newGradNorm)
                origLoss = newLoss
                g = newG
                prevG = g
                prevParams = {}
                for _, p in ipairs(ps) do prevParams[#prevParams + 1] = C.flatTable(p) end
                if newGradNorm <= tolGrad or change <= tolChange then break end
            end
            return C.scalar(origLoss, C.Enums.DType.Float32)
        end,
        zero_grad = function(_: Optimizer, set_to_none: boolean?) resetGrads(ps, set_to_none) end,
        get_lr = function() return lr end,
        set_lr = function(_, v: number) assert(type(v) == "number" and v >= 0); lr = v end,
        state_dict = function() return { states = {}, count = 0, lr = lr, kind = "LBFGS", format = 1 } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            assert(type(incoming) == "table", "LBFGS load_state_dict needs a table")
            if incoming.kind ~= nil then assert(incoming.kind == "LBFGS", "LBFGS state kind mismatch") end
            if incoming.lr ~= nil then lr = incoming.lr end
            return self
        end,
    }
    return self
end

-- Rprop ------------------------------------------------------------------

function Optimizers.Rprop(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "Rprop", 1e-2, opts, {
        validateOpts = function(o)
            checkOptTwoPositive("Rprop", "etas", o.etas)
            checkOptTwoPositive("Rprop", "step_sizes", o.step_sizes)
            if o.step_sizes ~= nil and o.step_sizes[1] > o.step_sizes[2] then
                error("Rprop step_sizes[1] must be <= step_sizes[2], got " .. tostring(o.step_sizes[1]) .. " > " .. tostring(o.step_sizes[2]), 2)
            end
        end,
        makeState = function(p)
            local stepSizes = zerosLike(p)
            stepSizes:fill_(1e-2)
            return { stepSizes = stepSizes, prev = zerosLike(p), prevStep = zerosLike(p) }
        end,
        step = function(p, g, st, lr, _, o)
            local etas = o.etas or { 0.5, 1.2 }
            local stepSizes = o.step_sizes or { 1e-6, 50 }
            local etaMinus, etaPlus = etas[1], etas[2]
            local minStep, maxStep = stepSizes[1], stepSizes[2]
            st.prevStep:copy_(st.stepSizes)
            local pv, gv, prevv = C.flatTable(p), C.flatTable(g), C.flatTable(st.prev)
            local ss = C.flatTable(st.stepSizes)
            for i = 1, #gv do
                local sign = 0
                if gv[i] > 0 then sign = 1 elseif gv[i] < 0 then sign = -1 end
                local psign = 0
                if prevv[i] > 0 then psign = 1 elseif prevv[i] < 0 then psign = -1 end
                if sign * psign > 0 then
                    ss[i] = math.min(ss[i] * etaPlus, maxStep)
                elseif sign * psign < 0 then
                    ss[i] = math.max(ss[i] * etaMinus, minStep)
                    gv[i] = 0
                end
                pv[i] -= ss[i] * sign
                prevv[i] = gv[i]
            end
            st.stepSizes:copy_(C.fromFlat(p.shape, ss, p.dtype))
            st.prev:copy_(C.fromFlat(p.shape, prevv, p.dtype))
            p:copy_(C.fromFlat(p.shape, pv, p.dtype))
        end,
    })
end

-- NAdam ------------------------------------------------------------------

function Optimizers.NAdam(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "NAdam", 2e-3, opts, {
        validateOpts = function(o)
            checkOptBetas("NAdam", o)
            checkOptRange("NAdam", "eps", o.eps, 0, nil, true)
            checkOptRange("NAdam", "weight_decay", o.weight_decay, 0)
            checkOptRange("NAdam", "momentum_decay", o.momentum_decay, 0)
        end,
        makeState = function(p)
            return { m = zerosLike(p), v = zerosLike(p), t = 0 }
        end,
        step = function(p, g, st, lr, _, o)
            local betas = o.betas or { 0.9, 0.999 }
            local b1, b2 = betas[1], betas[2]
            local eps = o.eps or 1e-8
            local wd = o.weight_decay or 0
            local md = o.momentum_decay or 0.004
            local grad = if wd > 0 then g:add(p:mul(wd)) else g
            st.t += 1
            local t = st.t
            st.m:copy_(st.m:mul(b1):add(grad:mul(1 - b1)))
            st.v:copy_(st.v:mul(b2):add(grad:mul(grad):mul(1 - b2)))
            local bc1 = 1 - b1 ^ t
            local bc2 = 1 - b2 ^ t
            local muNext = b1 * (1 - 0.5 * 0.96 ^ ((t + 1) * md))
            local muCur = b1 * (1 - 0.5 * 0.96 ^ (t * md))
            local mNesterov = st.m:mul(muNext / bc1):add(grad:mul(1 - muCur):div(bc1))
            local vHat = st.v:div(bc2)
            p:copy_(p:sub(mNesterov:div(vHat:sqrt():add(eps)):mul(lr)))
        end,
    })
end

-- RAdam ------------------------------------------------------------------

function Optimizers.RAdam(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "RAdam", 1e-3, opts, {
        validateOpts = function(o)
            checkOptBetas("RAdam", o)
            checkOptRange("RAdam", "eps", o.eps, 0, nil, true)
            checkOptRange("RAdam", "weight_decay", o.weight_decay, 0)
        end,
        makeState = function(p)
            return { m = zerosLike(p), v = zerosLike(p), t = 0 }
        end,
        step = function(p, g, st, lr, _, o)
            local betas = o.betas or { 0.9, 0.999 }
            local b1, b2 = betas[1], betas[2]
            local eps = o.eps or 1e-8
            local wd = o.weight_decay or 0
            local grad = if wd > 0 then g:add(p:mul(wd)) else g
            st.t += 1
            local t = st.t
            st.m:copy_(st.m:mul(b1):add(grad:mul(1 - b1)))
            st.v:copy_(st.v:mul(b2):add(grad:mul(grad):mul(1 - b2)))
            local bc1 = 1 - b1 ^ t
            local bc2 = 1 - b2 ^ t
            local rhoInf = 2 / (1 - b2) - 1
            local rhoT = rhoInf - 2 * t * (b2 ^ t) / (1 - b2 ^ t)
            local mHat = st.m:div(bc1)
            local update
            if rhoT > 4 and rhoInf > 4 then
                local rT = math.sqrt(((rhoT - 4) * (rhoT - 2) * rhoInf) / ((rhoInf - 4) * (rhoInf - 2) * rhoT))
                update = mHat:mul(rT):div(st.v:div(bc2):sqrt():add(eps))
            else
                update = mHat
            end
            p:copy_(p:sub(update:mul(lr)))
        end,
    })
end

-- SparseAdam -------------------------------------------------------------

function Optimizers.SparseAdam(params: ParamSource, opts: OptimizerOptions?): Optimizer
    return makeOptimizer(params, "SparseAdam", 1e-3, opts, {
        validateOpts = function(o)
            checkOptBetas("SparseAdam", o)
            checkOptRange("SparseAdam", "eps", o.eps, 0, nil, true)
        end,
        makeState = function(p)
            return { m = zerosLike(p), v = zerosLike(p), t = 0 }
        end,
        step = function(p, g, st, lr, _, o)
            local betas = o.betas or { 0.9, 0.999 }
            local b1, b2 = betas[1], betas[2]
            local eps = o.eps or 1e-8
            st.t += 1
            local t = st.t
            local bc1 = 1 - b1 ^ t
            local bc2 = 1 - b2 ^ t
            local pv, gv = C.flatTable(p), C.flatTable(g)
            local mv, vv = C.flatTable(st.m), C.flatTable(st.v)
            for i = 1, #pv do
                local gi = gv[i]
                if gi ~= 0 then
                    mv[i] = b1 * mv[i] + (1 - b1) * gi
                    vv[i] = b2 * vv[i] + (1 - b2) * gi * gi
                    pv[i] -= lr * (mv[i] / bc1) / (math.sqrt(vv[i] / bc2) + eps)
                end
            end
            st.m:copy_(C.fromFlat(p.shape, mv, p.dtype))
            st.v:copy_(C.fromFlat(p.shape, vv, p.dtype))
            p:copy_(C.fromFlat(p.shape, pv, p.dtype))
        end,
    })
end

-- Scheduler helpers ------------------------------------------------------

local function checkSchedState(name: string, incoming: StateDict)
    assert(type(incoming) == "table", name .. " load_state_dict needs a table")
    if incoming.format ~= nil then
        assert(incoming.format == SCHED_FORMAT, name .. " unsupported scheduler state format")
    end
    if incoming.last ~= nil then
        assert(type(incoming.last) == "number" and incoming.last >= 0 and incoming.last % 1 == 0,
            name .. " load_state_dict needs a whole, non-negative .last")
    end
end

local function applySchedLr(name: string, opt: Optimizer, incoming: StateDict)
    if incoming.lr ~= nil then opt:set_lr(incoming.lr :: number) end
end

-- MultiStepLR ------------------------------------------------------------

function Optimizers.MultiStepLR(opt: Optimizer, opts: OptimizerOptions?): Scheduler
    requireSchedOptimizer("MultiStepLR", opt)
    local o: OptimizerOptions = optsOf(opts, "MultiStepLR")
    local milestones = o.milestones or { 30, 60, 90 }
    assert(type(milestones) == "table" and #milestones > 0, "MultiStepLR needs a non-empty milestones table")
    for i, m in ipairs(milestones) do
        assert(type(m) == "number" and m >= 1 and m == math.floor(m), "MultiStepLR milestones[" .. i .. "] must be a positive integer, got " .. tostring(m))
    end
    local gamma = o.gamma or 0.1
    assert(finiteNumber(gamma) and gamma > 0, "MultiStepLR needs a finite gamma > 0, got " .. tostring(gamma))
    local milestoneSet = {}
    for _, m in ipairs(milestones) do milestoneSet[m] = true end
    local base = opt:get_lr()
    local last = 0
    local self: Scheduler
    self = {
        step = function(_: Scheduler, _metric: number?)
            last += 1
            if milestoneSet[last] then opt:set_lr(opt:get_lr() * gamma) end
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function() return { last = last, base = base, milestones = table.clone(milestones), gamma = gamma, lr = opt:get_lr(), format = SCHED_FORMAT } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("MultiStepLR", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if incoming.base ~= nil then base = incoming.base end
            applySchedLr("MultiStepLR", opt, incoming)
            return self
        end,
    }
    return self
end

-- OneCycleLR -------------------------------------------------------------

function Optimizers.OneCycleLR(opt: Optimizer, opts: OptimizerOptions?): Scheduler
    requireSchedOptimizer("OneCycleLR", opt)
    local o: OptimizerOptions = optsOf(opts, "OneCycleLR")
    local maxLr = o.max_lr or opt:get_lr()
    local totalSteps = o.total_steps or 100
    assert(finiteNumber(maxLr) and maxLr > 0, "OneCycleLR needs max_lr > 0 (a finite number), got " .. tostring(maxLr))
    assert(finiteNumber(totalSteps) and totalSteps >= 1 and totalSteps == math.floor(totalSteps), "OneCycleLR needs total_steps >= 1 (a whole number), got " .. tostring(totalSteps))
    local pctStart = o.pct_start or 0.3
    local divFactor = o.div_factor or 25
    local finalDiv = o.final_div_factor or 1e4
    assert(finiteNumber(pctStart) and pctStart >= 0 and pctStart <= 1, "OneCycleLR needs 0 <= pct_start <= 1, got " .. tostring(pctStart))
    assert(finiteNumber(divFactor) and divFactor > 0, "OneCycleLR needs div_factor > 0 (a finite number), got " .. tostring(divFactor))
    assert(finiteNumber(finalDiv) and finalDiv > 0, "OneCycleLR needs final_div_factor > 0 (a finite number), got " .. tostring(finalDiv))
    if o.anneal_strategy ~= nil then
        assert(o.anneal_strategy == "cos" or o.anneal_strategy == "linear", "OneCycleLR anneal_strategy must be 'cos' or 'linear', got " .. tostring(o.anneal_strategy))
    end
    local base = opt:get_lr()
    local last = 0
    local function lrAt(step: number): number
        local t = math.clamp(step, 0, totalSteps)
        local upSteps = pctStart * totalSteps
        local initialLr = maxLr / divFactor
        local minLr = initialLr / finalDiv
        if t <= upSteps and upSteps > 0 then
            return initialLr + (maxLr - initialLr) * (t / upSteps)
        end
        local downSteps = totalSteps - upSteps
        if downSteps <= 0 then return minLr end
        local p = math.clamp((t - upSteps) / downSteps, 0, 1)
        if (o.anneal_strategy or "cos") == "cos" then
            return minLr + (maxLr - minLr) * (1 + math.cos(math.pi * p)) / 2
        end
        return maxLr + (minLr - maxLr) * p
    end
    local self: Scheduler
    self = {
        step = function(_: Scheduler, metric: number?)
            if metric ~= nil then
                assert(type(metric) == "number" and metric == metric and metric ~= math.huge and metric ~= -math.huge,
                    "OneCycleLR step metric must be a finite number, got " .. tostring(metric))
            end
            local stepNum = if metric ~= nil then metric else last + 1
            last = stepNum
            opt:set_lr(lrAt(last))
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function() return { last = last, base = base, max_lr = maxLr, total_steps = totalSteps, pct_start = pctStart, div_factor = divFactor, final_div_factor = finalDiv, lr = opt:get_lr(), format = SCHED_FORMAT } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("OneCycleLR", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if incoming.base ~= nil then base = incoming.base end
            applySchedLr("OneCycleLR", opt, incoming)
            return self
        end,
    }
    return self
end

-- CosineAnnealingWarmRestarts --------------------------------------------

function Optimizers.CosineAnnealingWarmRestarts(opt: Optimizer, opts: OptimizerOptions?): Scheduler
    requireSchedOptimizer("CosineAnnealingWarmRestarts", opt)
    local o: OptimizerOptions = optsOf(opts, "CosineAnnealingWarmRestarts")
    local t0 = o.T_0 or 10
    local tMult = o.T_mult or 1
    local etaMin = o.eta_min or 0
    assert(finiteNumber(t0) and t0 >= 1 and t0 == math.floor(t0), "CosineAnnealingWarmRestarts needs T_0 >= 1 (a whole number), got " .. tostring(t0))
    assert(finiteNumber(tMult) and tMult >= 1 and tMult == math.floor(tMult), "CosineAnnealingWarmRestarts needs T_mult >= 1 (a whole number), got " .. tostring(tMult))
    assert(finiteNumber(etaMin) and etaMin >= 0, "CosineAnnealingWarmRestarts needs eta_min >= 0 (a finite number), got " .. tostring(etaMin))
    local base = opt:get_lr()
    local tI = t0
    local last = 0
    local self: Scheduler
    self = {
        step = function(_: Scheduler, _metric: number?)
            last += 1
            local tCur = last % tI
            opt:set_lr(etaMin + (base - etaMin) * (1 + math.cos(math.pi * tCur / tI)) / 2)
            if tCur == 0 then
                tI = tI * tMult
            end
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function() return { last = last, base = base, T_0 = t0, T_mult = tMult, T_i = tI, eta_min = etaMin, lr = opt:get_lr(), format = SCHED_FORMAT } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("CosineAnnealingWarmRestarts", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if incoming.base ~= nil then base = incoming.base end
            if incoming.T_i ~= nil then
                assert(finiteNumber(incoming.T_i) and incoming.T_i >= 1, "CosineAnnealingWarmRestarts state T_i must be >= 1, got " .. tostring(incoming.T_i))
                tI = incoming.T_i
            end
            applySchedLr("CosineAnnealingWarmRestarts", opt, incoming)
            return self
        end,
    }
    return self
end

-- LambdaLR / MultiplicativeLR --------------------------------------------

local function common_lr_lambda_validate(lr_lambda: LrLambda, name: string)
    if type(lr_lambda) == "function" then return end
    if type(lr_lambda) ~= "table" then
        error(name .. " needs lr_lambda to be a function or table of functions, got " .. type(lr_lambda), 3)
    end
    for k, v in pairs(lr_lambda) do
        if type(k) ~= "number" or type(v) ~= "function" then
            error(name .. " lr_lambda entry '" .. tostring(k) .. "' must be a function, got " .. type(v), 3)
        end
    end
    if lr_lambda[1] == nil then
        error(name .. " lr_lambda table needs a function at index 1", 3)
    end
end

function Optimizers.LambdaLR(opt: Optimizer, lr_lambda: LrLambda): Scheduler
    requireSchedOptimizer("LambdaLR", opt)
    assert(type(lr_lambda) == "function" or type(lr_lambda) == "table", "LambdaLR needs lr_lambda to be a function or table of functions, got " .. type(lr_lambda))
    common_lr_lambda_validate(lr_lambda, "LambdaLR")
    local base = opt:get_lr()
    local last = 0
    local self: Scheduler
    self = {
        step = function(_: Scheduler, _metric: number?)
            last += 1
            local factor
            if type(lr_lambda) == "table" then
                local fns = lr_lambda :: { [number]: (epoch: number) -> number }
                factor = fns[1](last)
            else
                local fn = lr_lambda :: (epoch: number) -> number
                factor = fn(last)
            end
            opt:set_lr(base * factor)
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function() return { last = last, base = base, lr = opt:get_lr(), format = SCHED_FORMAT } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("LambdaLR", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if incoming.base ~= nil then base = incoming.base end
            applySchedLr("LambdaLR", opt, incoming)
            return self
        end,
    }
    return self
end

function Optimizers.MultiplicativeLR(opt: Optimizer, lr_lambda: LrLambda): Scheduler
    requireSchedOptimizer("MultiplicativeLR", opt)
    assert(type(lr_lambda) == "function" or type(lr_lambda) == "table", "MultiplicativeLR needs lr_lambda to be a function or table of functions, got " .. type(lr_lambda))
    common_lr_lambda_validate(lr_lambda, "MultiplicativeLR")
    local base = opt:get_lr()
    local last = 0
    local self: Scheduler
    self = {
        step = function(_: Scheduler, _metric: number?)
            last += 1
            local factor
            if type(lr_lambda) == "table" then
                local fns = lr_lambda :: { [number]: (epoch: number) -> number }
                factor = fns[1](last)
            else
                local fn = lr_lambda :: (epoch: number) -> number
                factor = fn(last)
            end
            opt:set_lr(opt:get_lr() * factor)
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function() return { last = last, base = base, lr = opt:get_lr(), format = SCHED_FORMAT } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("MultiplicativeLR", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if incoming.base ~= nil then base = incoming.base end
            applySchedLr("MultiplicativeLR", opt, incoming)
            return self
        end,
    }
    return self
end

-- ConstantLR / LinearLR --------------------------------------------------

function Optimizers.ConstantLR(opt: Optimizer, opts: OptimizerOptions?): Scheduler
    requireSchedOptimizer("ConstantLR", opt)
    local o: OptimizerOptions = optsOf(opts, "ConstantLR")
    local factor = o.factor or 1 / 3
    local totalIters = o.total_iters or 5
    assert(finiteNumber(factor) and factor >= 0, "ConstantLR needs factor >= 0 (a finite number), got " .. tostring(factor))
    assert(finiteNumber(totalIters) and totalIters >= 1 and totalIters == math.floor(totalIters), "ConstantLR needs total_iters >= 1 (a whole number), got " .. tostring(totalIters))
    local base = opt:get_lr()
    local last = 0
    local self: Scheduler
    self = {
        step = function(_: Scheduler, _metric: number?)
            last += 1
            if last <= totalIters then opt:set_lr(base * factor) else opt:set_lr(base) end
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function() return { last = last, base = base, factor = factor, total_iters = totalIters, lr = opt:get_lr(), format = SCHED_FORMAT } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("ConstantLR", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if incoming.base ~= nil then base = incoming.base end
            applySchedLr("ConstantLR", opt, incoming)
            return self
        end,
    }
    return self
end

function Optimizers.LinearLR(opt: Optimizer, opts: OptimizerOptions?): Scheduler
    requireSchedOptimizer("LinearLR", opt)
    local o: OptimizerOptions = optsOf(opts, "LinearLR")
    local startFactor = o.start_factor or 1 / 3
    local endFactor = o.end_factor or 1
    local totalIters = o.total_iters or 5
    assert(finiteNumber(startFactor) and startFactor >= 0, "LinearLR needs start_factor >= 0 (a finite number), got " .. tostring(startFactor))
    assert(finiteNumber(endFactor) and endFactor >= 0, "LinearLR needs end_factor >= 0 (a finite number), got " .. tostring(endFactor))
    assert(finiteNumber(totalIters) and totalIters >= 1 and totalIters == math.floor(totalIters), "LinearLR needs total_iters >= 1 (a whole number), got " .. tostring(totalIters))
    local base = opt:get_lr()
    local last = 0
    local self: Scheduler
    self = {
        step = function(_: Scheduler, _metric: number?)
            last += 1
            local f
            if last <= totalIters then
                f = startFactor + (endFactor - startFactor) * (last / totalIters)
            else
                f = endFactor
            end
            opt:set_lr(base * f)
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function() return { last = last, base = base, start_factor = startFactor, end_factor = endFactor, total_iters = totalIters, lr = opt:get_lr(), format = SCHED_FORMAT } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("LinearLR", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if incoming.base ~= nil then base = incoming.base end
            applySchedLr("LinearLR", opt, incoming)
            return self
        end,
    }
    return self
end

-- SequentialLR / ChainedScheduler ---------------------------------------

function Optimizers.SequentialLR(opt: Optimizer, schedulers: {Scheduler}, milestones: {number}): Scheduler
    requireSchedOptimizer("SequentialLR", opt)
    assert(type(schedulers) == "table" and type(milestones) == "table", "SequentialLR needs schedulers and milestones tables")
    assert(#schedulers == #milestones + 1, "SequentialLR needs #schedulers == #milestones + 1")
    for i, s in ipairs(schedulers) do
        assert(type(s) == "table" and type(s.step) == "function", "SequentialLR schedulers[" .. i .. "] must be a Scheduler, got " .. type(s))
    end
    for i, m in ipairs(milestones) do
        assert(type(m) == "number" and m >= 1 and m == math.floor(m), "SequentialLR milestones[" .. i .. "] must be a positive integer, got " .. tostring(m))
    end
    local base = opt:get_lr()
    local last = 0
    local self: Scheduler
    self = {
        step = function(_: Scheduler, metric: number?)
            last += 1
            local idx = 1
            for i = #milestones, 1, -1 do
                if last >= milestones[i] then idx = i + 1; break end
            end
            schedulers[idx]:step(metric)
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function()
            local child = {}
            for i = 1, #schedulers do child[i] = schedulers[i]:state_dict() end
            return { last = last, base = base, milestones = table.clone(milestones), child = child, lr = opt:get_lr(), format = SCHED_FORMAT }
        end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("SequentialLR", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if type(incoming.child) == "table" then
                for i = 1, math.min(#schedulers, #incoming.child) do
                    schedulers[i]:load_state_dict(incoming.child[i])
                end
            end
            applySchedLr("SequentialLR", opt, incoming)
            return self
        end,
    }
    return self
end

function Optimizers.ChainedScheduler(schedulers: {Scheduler}): Scheduler
    assert(type(schedulers) == "table" and #schedulers > 0, "ChainedScheduler needs at least one scheduler")
    for i, s in ipairs(schedulers) do
        assert(type(s) == "table" and type(s.step) == "function" and type(s.state_dict) == "function" and type(s.load_state_dict) == "function",
            "ChainedScheduler schedulers[" .. i .. "] must be a Scheduler, got " .. type(s))
    end
    local last = 0
    local self: Scheduler
    self = {
        step = function(_: Scheduler, metric: number?)
            last += 1
            for _, s in ipairs(schedulers) do s:step(metric) end
        end,
        get_lr = function() return schedulers[#schedulers]:get_lr() end,
        state_dict = function()
            local child = {}
            for i = 1, #schedulers do child[i] = schedulers[i]:state_dict() end
            return { last = last, child = child, lr = self:get_lr(), format = SCHED_FORMAT }
        end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("ChainedScheduler", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if type(incoming.child) == "table" then
                for i = 1, math.min(#schedulers, #incoming.child) do
                    schedulers[i]:load_state_dict(incoming.child[i])
                end
            end
            return self
        end,
    }
    return self
end

-- CyclicLR ---------------------------------------------------------------

function Optimizers.CyclicLR(opt: Optimizer, opts: OptimizerOptions?): Scheduler
    requireSchedOptimizer("CyclicLR", opt)
    local o: OptimizerOptions = optsOf(opts, "CyclicLR")
    local baseLr = o.base_lr or opt:get_lr()
    local maxLr = o.max_lr or baseLr * 10
    local stepUp = o.step_size_up or 2000
    local stepDown = o.step_size_down or stepUp
    local mode = o.mode or "triangular"
    local gamma = o.gamma or 1.0
    assert(finiteNumber(baseLr) and baseLr >= 0, "CyclicLR needs base_lr >= 0 (a finite number), got " .. tostring(baseLr))
    assert(finiteNumber(maxLr) and maxLr >= baseLr, "CyclicLR needs max_lr >= base_lr, got " .. tostring(maxLr))
    assert(finiteNumber(stepUp) and stepUp >= 1 and stepUp == math.floor(stepUp), "CyclicLR needs step_size_up >= 1 (a whole number), got " .. tostring(stepUp))
    assert(finiteNumber(stepDown) and stepDown >= 1 and stepDown == math.floor(stepDown), "CyclicLR needs step_size_down >= 1 (a whole number), got " .. tostring(stepDown))
    assert(mode == "triangular" or mode == "triangular2" or mode == "exp_range", "CyclicLR mode must be 'triangular', 'triangular2' or 'exp_range', got " .. tostring(mode))
    assert(finiteNumber(gamma) and gamma > 0, "CyclicLR needs gamma > 0 (a finite number), got " .. tostring(gamma))
    local last = 0
    local function scaleAt(step: number): number
        local cycle = stepUp + stepDown
        local pos = step % cycle
        local x = if pos <= stepUp then pos / stepUp else 1 - (pos - stepUp) / stepDown
        if mode == "triangular" then return x
        elseif mode == "triangular2" then
            local cycleNum = math.floor(step / cycle)
            return x / (2 ^ cycleNum)
        elseif mode == "exp_range" then
            local cycleNum = math.floor(step / cycle)
            return x * (gamma ^ (step))
        end
        error("CyclicLR: unknown mode " .. tostring(mode))
    end
    local self: Scheduler
    self = {
        step = function(_: Scheduler, _metric: number?)
            last += 1
            opt:set_lr(baseLr + (maxLr - baseLr) * scaleAt(last))
        end,
        get_lr = function() return opt:get_lr() end,
        state_dict = function() return { last = last, base_lr = baseLr, max_lr = maxLr, lr = opt:get_lr(), format = SCHED_FORMAT } end,
        load_state_dict = function(_: Scheduler, incoming: StateDict)
            checkSchedState("CyclicLR", incoming)
            if incoming.last ~= nil then last = incoming.last end
            if incoming.base_lr ~= nil then
                assert(finiteNumber(incoming.base_lr) and incoming.base_lr >= 0, "CyclicLR state base_lr must be a finite number >= 0, got " .. tostring(incoming.base_lr))
                baseLr = incoming.base_lr
            end
            if incoming.max_lr ~= nil then
                assert(finiteNumber(incoming.max_lr) and incoming.max_lr >= baseLr, "CyclicLR state max_lr must be a finite number >= base_lr, got " .. tostring(incoming.max_lr))
                maxLr = incoming.max_lr
            end
            applySchedLr("CyclicLR", opt, incoming)
            return self
        end,
    }
    return self
end

-- LRScheduler (base name) -------------------------------------------------

function Optimizers.LRScheduler(opt: Optimizer, lastEpoch: number?): Scheduler
    assert(type(opt) == "table" and type(opt.get_lr) == "function" and type(opt.set_lr) == "function",
        "LRScheduler needs an optimizer with get_lr and set_lr")
    local last = lastEpoch or 0
    assert(type(last) == "number" and last >= 0 and last % 1 == 0, "LRScheduler last_epoch must be a whole number >= 0")
    local base = opt:get_lr()
    local self: Scheduler
    self = {
        optimizer = opt,
        base_lrs = { base },
        last_epoch = last,
        step = function(me: Scheduler, _metric: number?)
            last += 1
            me.last_epoch = last
            opt:set_lr(me:get_lr())
        end,
        get_lr = function(_: Scheduler) return opt:get_lr() end,
        get_last_lr = function(_: Scheduler) return { opt:get_lr() } end,
        state_dict = function(_: Scheduler)
            return { last = last, base = base, lr = opt:get_lr(), format = SCHED_FORMAT }
        end,
        load_state_dict = function(me: Scheduler, incoming: StateDict)
            checkSchedState("LRScheduler", incoming)
            if incoming.last ~= nil then last = incoming.last; me.last_epoch = last end
            if incoming.base ~= nil then base = incoming.base; me.base_lrs = { base } end
            applySchedLr("LRScheduler", opt, incoming)
            return me
        end,
    }
    return self
end

-- PolynomialLR -----------------------------------------------------------

function Optimizers.PolynomialLR(opt: Optimizer, totalIters: number | PolynomialLROptions, power: number?, lastEpoch: number?): Scheduler
    local totalItersV, powerV, lastV
    if type(totalIters) == "table" then
        local o = totalIters :: PolynomialLROptions
        totalItersV = o.total_iters
        powerV = o.power or 1.0
        lastV = o.last_epoch or -1
    else
        totalItersV = totalIters
        powerV = power or 1.0
        lastV = lastEpoch or -1
    end
    assert(type(opt) == "table" and type(opt.get_lr) == "function" and type(opt.set_lr) == "function",
        "PolynomialLR needs an optimizer with get_lr and set_lr")
    assert(type(totalItersV) == "number" and totalItersV >= 1 and totalItersV % 1 == 0,
        "PolynomialLR needs total_iters >= 1 (a whole number), got " .. tostring(totalItersV))
    assert(type(powerV) == "number" and powerV >= 0,
        "PolynomialLR needs power >= 0, got " .. tostring(powerV))
    assert(type(lastV) == "number" and lastV >= -1 and lastV % 1 == 0,
        "PolynomialLR needs last_epoch >= -1, got " .. tostring(lastV))
    local base = opt:get_lr()
    local last = lastV
    local self: Scheduler
    local function lrAt(epoch: number): number
        local t = math.min(math.max(epoch, 0), totalItersV) / totalItersV
        return base * ((1 - t) ^ powerV)
    end
    self = {
        optimizer = opt,
        step = function(_: Scheduler, _metric: number?)
            last += 1
            opt:set_lr(lrAt(last))
        end,
        get_lr = function(_: Scheduler) return opt:get_lr() end,
        get_last_lr = function(_: Scheduler) return { opt:get_lr() } end,
        state_dict = function(_: Scheduler)
            return { last = last, base = base, total_iters = totalItersV, power = powerV, lr = opt:get_lr(), format = SCHED_FORMAT }
        end,
        load_state_dict = function(me: Scheduler, incoming: StateDict)
            assert(type(incoming) == "table", "PolynomialLR load_state_dict needs a table")
            if incoming.format ~= nil then
                assert(incoming.format == SCHED_FORMAT, "PolynomialLR unsupported scheduler state format")
            end
            if incoming.last ~= nil then
                assert(type(incoming.last) == "number" and incoming.last >= -1 and incoming.last % 1 == 0,
                    "PolynomialLR load_state_dict needs .last >= -1 (a whole number)")
                last = incoming.last
            end
            if incoming.base ~= nil then base = incoming.base end
            applySchedLr("PolynomialLR", opt, incoming)
            return me
        end,
    }
    if lastV >= 0 then opt:set_lr(lrAt(last)) end
    return self
end

return Optimizers
