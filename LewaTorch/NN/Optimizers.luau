--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.Optimizers  SGD / Adam / AdamW over Tensor parameters
--
-- Stateful torch-style optimizers. Params are plain Tensors (Module:
-- parameters() plugs straight in); FlowTensor params are out of scope.
-- Steps run grad-disabled via Config (no update junk in the graph) and
-- write through copy_ (in-place ops reject requires_grad tensors).
-- Params without grad are skipped, matching torch behavior.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ConfigMod = require(script.Parent.Parent.Core.Config.Config)
local ModuleBase = require(script.Parent.Parent.Modules.Module)
type Module = ModuleBase.Module
local Optimizers = {}
export type Scheduler = {
    step: (self: Scheduler, metric: number?) -> (),
    get_lr: (self: Scheduler) -> number,
    state_dict: (self: Scheduler) -> Types.SchedulerState,
    load_state_dict: (self: Scheduler, incoming: Types.SchedulerStateInput) -> Scheduler,
}
export type Optimizer = {
    step: (self: Optimizer) -> (),
    zero_grad: (self: Optimizer, set_to_none: boolean?) -> (),
    get_lr: (self: Optimizer) -> number,
    set_lr: (self: Optimizer, v: number) -> (),
    state_dict: (self: Optimizer) -> Types.OptimizerState,
    load_state_dict: (self: Optimizer, incoming: Types.OptimizerStateInput) -> Optimizer,
}
export type ParameterSource = {Tensor} | Module
local function resetGrads(ps: {Tensor}, setToNone: boolean?)
    -- Default matches set_to_none=True: detach only, keeping caller-held grad aliases valid.
    local drop = setToNone ~= false
    for _, p in ipairs(ps) do
        if drop then
            p:zero_grad()
        elseif p.grad ~= nil then
            p.grad:zero_()
        end
    end
end
type RoleTensor = Tensor & { _lewaTorchRole: string? }
local function sameShape(a: Tensor?, b: Tensor?): boolean
    if a == nil or b == nil or type(a) ~= 'table' or type(b) ~= 'table' then return false end
    if a.ndim ~= b.ndim then return false end
    for i = 1, a.ndim do
        if a.shape[i] ~= b.shape[i] then return false end
    end
    return true
end
local function shapeText(t: Tensor): string
    local parts = table.create(t.ndim)
    for i = 1, t.ndim do parts[i] = tostring(t.shape[i]) end
    return '[' .. table.concat(parts, ',') .. ']'
end
local function checkMoment(name: string, value: Tensor?, p: Tensor, i: number)
    local t = value :: Tensor
    assert(type(t) == 'table' and t.shape ~= nil and t.dtype ~= nil,
        string.format('optimizer state entry %d field %s must be a Tensor, got %s', i, name, type(t)))
    assert(sameShape(t, p),
        string.format('moment shape mismatch for parameter %d: field %s has shape %s, parameter has shape %s', i, name, shapeText(t), shapeText(p)))
    assert(t.dtype == p.dtype,
        string.format('moment dtype mismatch for parameter %d: field %s has dtype %s, parameter has dtype %s', i, name, tostring(t.dtype), tostring(p.dtype)))
    assert(not t.requires_grad,
        string.format('moment field %s for parameter %d must not require grad', name, i))
end

local function normalizeParams(target: ParameterSource): {Tensor}
    -- Task 469: registration marks roles, so a buffer handed to an optimizer is named instead of
    -- silently stepped (it used to move a running statistic 1.0 -> 0.9 without a word).
    local source: {Tensor} | Module = target
    if typeof(source) == 'table' then
        local candidates = source :: {Tensor}
        for i = 1, #candidates do
            local candidate = candidates[i]
            if typeof(candidate) == 'table' then
                local role = (candidate :: RoleTensor)._lewaTorchRole
                assert(
                    role ~= 'buffer',
                    string.format('optimizer received a buffer at position %d; buffers are state, not parameters', i)
                )
            end
        end
    end
    local container = source :: Module
    local out: {Tensor} = {}
    if typeof(source) == "table" and typeof(container.parameters) == "function" then
        out = container:parameters()
    else
        -- Task 420: a caller can pass the same tensor twice (tied weights, a hand-built list).
        -- Counting that gradient twice inflates the norm (2 -> 2.828) and clips too hard.
        local seen: {[Tensor]: boolean} = {}
        for _, p in ipairs(target :: {Tensor}) do
            if not seen[p] then
                seen[p] = true
                table.insert(out, p)
            end
        end
    end
    -- Non-floating parameters fail deep inside elementwise kernels ("div: dtype Int64 is
    -- not floating point"). Name the parameter and the fix at the optimizer boundary.
    local D = Types.Enums.DType
    for i, p in ipairs(out) do
        assert(typeof(p) == "table" and p.shape ~= nil,
            string.format("optimizer parameter %d must be a Tensor, got %s", i, typeof(p)))
        local dt = p.dtype
        assert(dt == D.Float32 or dt == D.Float64 or dt == D.Float16 or dt == D.BFloat16,
            string.format("optimizer parameter %d has dtype %s, which is not floating point; cast it to Float32 or Float64 first", i, tostring(dt)))
    end
    return out
end
local function noGradStep(body: () -> ())
    ConfigMod.DoWithGrad(false, body)
end
local function checkGradDType(name: string, i: number, g: Tensor)
    local D = Types.Enums.DType
    local dt = g.dtype
    if not (dt == D.Float32 or dt == D.Float64 or dt == D.Float16 or dt == D.BFloat16) then
        error(name .. ": gradient for parameter " .. i .. " has dtype " .. tostring(dt) .. ", which is not floating point; cast it to a floating dtype first", 2)
    end
end
-- SGD: v = mu*v + (g + wd*p); p -= lr*v. State: velocities per param.
function Optimizers.SGD(params: ParameterSource, opts: {lr: number?, momentum: number?, weight_decay: number?, nesterov: boolean?}?): Optimizer
    local ps = normalizeParams(params)
    if opts ~= nil and type(opts) ~= "table" then error("SGD: opts must be a table, got " .. type(opts), 2) end
    local o: {lr: number?, momentum: number?, weight_decay: number?, nesterov: boolean?} = opts or {}
    local lr = o.lr or 0.01
    local mu = o.momentum or 0
    local wd = o.weight_decay or 0
    local nesterov = o.nesterov or false
    -- Task 174ba: values the update cannot honour were used as-is (negative momentum, string lr).
    assert(type(lr) == "number" and lr > 0, "SGD needs lr > 0 (a number), got " .. tostring(lr))
    assert(type(mu) == "number" and mu >= 0 and mu < 1, "SGD momentum must be a number in [0, 1), got " .. tostring(mu))
    assert(type(wd) == "number" and wd >= 0 and wd == wd, "SGD weight_decay must be a number >= 0, got " .. tostring(wd))
    assert(type(nesterov) == "boolean", "SGD nesterov must be a boolean, got " .. tostring(nesterov))
    assert(not nesterov or mu > 0, "SGD nesterov needs momentum > 0")
    local velocities: {[Tensor]: Tensor} = {}
    local self: Optimizer
    self = {
        _params = ps,
        step = function(_: Optimizer)
            noGradStep(function()
                for i, p in ipairs(ps) do
                    local g = p.grad
                    if g ~= nil then
                        if typeof(g) ~= "table" or g.shape == nil or not sameShape(g, p) then
                            error(string.format("SGD: gradient shape mismatch for parameter %d: grad has shape %s, parameter has shape %s", i, if typeof(g) == "table" and g.shape ~= nil then shapeText(g) else typeof(g), shapeText(p)), 2)
                        end
                        checkGradDType("SGD", i, g)
                        local d: Tensor = g
                        if wd > 0 then d = d:add(p:mul(wd)) end
                        if mu > 0 then
                            local v = velocities[p]
                            -- Task 174aq: a parameter whose dtype changed must not keep an old-dtype velocity.
                            if v ~= nil and v.dtype ~= p.dtype then
                                v:set_config({ dtype = p.dtype })
                            end
                            v = if v ~= nil then (v :: Tensor):mul(mu):add(d) else d:clone()
                            velocities[p] = v
                            -- Task 183: torch nesterov looks ahead with (grad + momentum * buf).
                            d = if nesterov then d:add((v :: Tensor):mul(mu)) else v
                        end
                        p:copy_(p:sub(d:mul(lr)))
                    end
                end
            end)
        end,
        zero_grad = function(_: Optimizer, set_to_none: boolean?)
            resetGrads(ps, set_to_none)
        end,
        get_lr = function(_: Optimizer) return lr end,
        -- Task 488: momentum lives in `velocities`, so a momentum run is not resumable without it.
        state_dict = function(_: Optimizer): Types.OptimizerState
            local saved: {[number]: Types.OptimizerStateEntry} = {}
            local count = 0
            for i, p in ipairs(ps) do
                local v = velocities[p]
                if v ~= nil then
                    saved[i] = v:clone()
                    count += 1
                end
            end
            return { states = saved, count = count, lr = lr, momentum = mu, weight_decay = wd, nesterov = nesterov, kind = 'SGD' }
        end,
        load_state_dict = function(_: Optimizer, incoming: Types.OptimizerStateInput): Optimizer
            assert(type(incoming) == 'table' and type(incoming.states) == 'table', 'load_state_dict needs a table with .states')
            if incoming.strict == true then
                -- Task 498: a truncated state left later parameters with fresh moments, silently.
                assert(incoming.count == #ps, string.format(
                    'optimizer state covers %s of %d parameters (strict)', tostring(incoming.count), #ps))
            end
            local kind: string? = incoming.kind :: string?
            if kind ~= nil then
                -- Task 510: an Adam state loaded into SGD used to fail only on shape, and an SGD state loaded
                -- into Adam loaded silently. Name the mismatch instead.
                assert(kind == 'SGD', string.format(
                    'optimizer state belongs to %s, but this optimizer is SGD', tostring(kind)))
            end
            for i, entry in pairs(incoming.states) do
                local p = ps[i]
                assert(p ~= nil, string.format('optimizer state refers to parameter %d, but the optimizer has %d', i, #ps))
                assert(type(entry) == 'table', string.format('SGD velocity for parameter %d must be a tensor', i))
                local velocity = entry :: Tensor
                assert(sameShape(velocity, p), string.format(
                    'SGD velocity shape mismatch for parameter %d: field velocity has shape %s, parameter has shape %s',
                    i, shapeText(velocity), shapeText(p)))
                velocities[p] = velocity:clone()
            end
            local savedLr: number? = incoming.lr :: number?
            if savedLr ~= nil then
                assert(type(savedLr) == 'number' and savedLr >= 0 and savedLr == savedLr,
                    'optimizer state lr must be a non-negative number, got ' .. tostring(savedLr))
                lr = savedLr
            end
            -- Task 183: restore saved hyperparameters too, so loading into a default optimizer resumes the same run.
            local savedMomentum = incoming.momentum :: number?
            if savedMomentum ~= nil then
                assert(type(savedMomentum) == 'number' and savedMomentum >= 0 and savedMomentum < 1,
                    'SGD state momentum must be in [0, 1), got ' .. tostring(savedMomentum))
                mu = savedMomentum
            end
            local savedWd = incoming.weight_decay :: number?
            if savedWd ~= nil then
                assert(type(savedWd) == 'number' and savedWd >= 0,
                    'SGD state weight_decay must be >= 0, got ' .. tostring(savedWd))
                wd = savedWd
            end
            local savedNest = incoming.nesterov :: boolean?
            if savedNest ~= nil then
                assert(type(savedNest) == 'boolean', 'SGD state nesterov must be a boolean, got ' .. tostring(savedNest))
                nesterov = savedNest
            end
            assert(not nesterov or mu > 0, 'SGD state nesterov needs momentum > 0')
            return self
        end,
        set_lr = function(_: Optimizer, v: number) assert(type(v) == "number" and v >= 0, "lr must be a non-negative number, got " .. tostring(v)) lr = v end,
    }
    return self
end
-- Shared Adam core (decoupled selects Adam vs AdamW update).
local function adamWith(decoupled: boolean, params: ParameterSource, opts: {lr: number?, betas: {number}?, eps: number?, weight_decay: number?, amsgrad: boolean?}?): Optimizer
    local ps = normalizeParams(params)
    if opts ~= nil and type(opts) ~= "table" then error("Adam: opts must be a table, got " .. type(opts), 2) end
    local o: {lr: number?, betas: {number}?, eps: number?, weight_decay: number?, amsgrad: boolean?} = opts or {}
    local lr = o.lr or 1e-3
    local betas = o.betas or {0.9, 0.999}
    local eps = o.eps or 1e-8
    local wd = o.weight_decay or 0
    -- Task 174ba: betas {1, 0.999} and {-0.1, 0.9} stepped without error and produced wrong moments
    -- (1 - b1 = 0 divides by zero); a one-element pair died inside Arithmetic.
    assert(type(lr) == "number" and lr > 0, "Adam needs lr > 0 (a number), got " .. tostring(lr))
    assert(type(betas) == "table" and #betas == 2, "Adam betas must be a pair {beta1, beta2}, got " .. tostring(betas))
    local b1, b2 = betas[1], betas[2]
    assert(type(b1) == "number" and b1 >= 0 and b1 < 1, "Adam betas[1] must be a number in [0, 1), got " .. tostring(b1))
    assert(type(b2) == "number" and b2 >= 0 and b2 < 1, "Adam betas[2] must be a number in [0, 1), got " .. tostring(b2))
    assert(type(eps) == "number" and eps >= 0 and eps == eps, "Adam eps must be a number >= 0, got " .. tostring(eps))
    assert(type(wd) == "number" and wd >= 0 and wd == wd, "Adam weight_decay must be a number >= 0, got " .. tostring(wd))
    assert(o.amsgrad == nil or type(o.amsgrad) == "boolean", "Adam amsgrad must be a boolean, got " .. tostring(o.amsgrad))
    local amsgrad = o.amsgrad == true
    local states: {[Tensor]: {m: Tensor, v: Tensor, max_v: Tensor?, t: number}} = {}
    local self: Optimizer
    self = {
        _params = ps,
        step = function(_: Optimizer)
            noGradStep(function()
                for i, p in ipairs(ps) do
                    local g = p.grad
                    if g ~= nil then
                        if typeof(g) ~= "table" or g.shape == nil or not sameShape(g, p) then
                            error(string.format("Adam: gradient shape mismatch for parameter %d: grad has shape %s, parameter has shape %s", i, if typeof(g) == "table" and g.shape ~= nil then shapeText(g) else typeof(g), shapeText(p)), 2)
                        end
                        checkGradDType("Adam", i, g)
                        local st = states[p]
                        if st == nil then
                            local z = p:clone()
                            z:zero_()
                            z:requires_grad_(false)
                            st = {m = z:clone(), v = z, t = 0, max_v = if amsgrad then z:clone() else nil}
                            states[p] = st
                        end
                        assert(st ~= nil, "unreachable")
                        -- Task 174aq: the moments follow the parameter's dtype when it changes, so a float64
                        -- parameter does not keep its accumulator in float32.
                        if st.m.dtype ~= p.dtype then
                            st.m:set_config({ dtype = p.dtype })
                            st.v:set_config({ dtype = p.dtype })
                            if st.max_v ~= nil then st.max_v:set_config({ dtype = p.dtype }) end
                        end
                        local gg: Tensor = g
                        if wd > 0 and not decoupled then gg = gg:add(p:mul(wd)) end
                        st.m:copy_(st.m:mul(b1):add(gg:mul(1 - b1)))
                        st.v:copy_(st.v:mul(b2):add(gg:mul(gg):mul(1 - b2)))
                        if amsgrad then
                            local maxV = st.max_v
                            if maxV == nil then
                                maxV = p:clone()
                                maxV:zero_()
                                maxV:requires_grad_(false)
                                st.max_v = maxV
                            end
                            maxV:copy_(maxV:maximum(st.v))
                        end
                        st.t += 1
                        local bc1 = 1 - b1 ^ st.t
                        local bc2 = 1 - b2 ^ st.t
                        local denom = (if amsgrad then st.max_v :: Tensor else st.v):div(bc2):sqrt():add(eps)
                        local update = st.m:div(bc1):div(denom):mul(lr)
                        local newval = p:sub(update)
                        if wd > 0 and decoupled then newval = newval:sub(p:mul(lr * wd)) end
                        p:copy_(newval)
                    end
                end
            end)
        end,
        zero_grad = function(_: Optimizer, set_to_none: boolean?)
            resetGrads(ps, set_to_none)
        end,
        get_lr = function(_: Optimizer) return lr end,
        -- Task 483: a long run cannot be resumed without the moments, so expose them per parameter.
        -- Keyed by position in the (deduplicated) parameter list; values are cloned tensors.
        state_dict = function(_: Optimizer): Types.OptimizerState
            local saved: {[number]: Types.OptimizerStateEntry} = {}
            local count = 0
            for i, p in ipairs(ps) do
                local st = states[p]
                if st ~= nil then
                    saved[i] = {
                        m = st.m:clone(),
                        v = st.v:clone(),
                        t = st.t,
                        max_v = if amsgrad and st.max_v ~= nil then (st.max_v :: Tensor):clone() else nil,
                    }
                    count += 1
                end
            end
            return { states = saved, count = count, lr = lr, betas = { b1, b2 }, eps = eps, weight_decay = wd, decoupled = decoupled, amsgrad = amsgrad, kind = decoupled and 'AdamW' or 'Adam' }
        end,
        load_state_dict = function(_: Optimizer, incoming: Types.OptimizerStateInput): Optimizer
            assert(type(incoming) == 'table' and type(incoming.states) == 'table', 'load_state_dict needs a table with .states')
            if incoming.strict == true then
                -- Task 498: a truncated state left later parameters with fresh moments, silently.
                assert(incoming.count == #ps, string.format(
                    'optimizer state covers %s of %d parameters (strict)', tostring(incoming.count), #ps))
            end
            local selfKind = decoupled and 'AdamW' or 'Adam'
            local kind: string? = incoming.kind :: string?
            if kind ~= nil then
                -- Task 510: measured - an Adam state loaded into AdamW silently flipped it to coupled decay, and an
                -- SGD state loaded into Adam loaded with no complaint at all.
                assert(kind == selfKind, string.format(
                    'optimizer state belongs to %s, but this optimizer is %s', tostring(kind), selfKind))
            end
            local savedAmsgrad: boolean? = incoming.amsgrad :: boolean?
            if savedAmsgrad ~= nil then
                assert(type(savedAmsgrad) == 'boolean', 'Adam state amsgrad must be a boolean, got ' .. tostring(savedAmsgrad))
                amsgrad = savedAmsgrad
            end
            for i, entry in pairs(incoming.states) do
                local p = ps[i]
                assert(p ~= nil, string.format('optimizer state refers to parameter %d, but the optimizer has %d', i, #ps))
                -- Task 174be: an entry with no step count loaded and left st.t nil; the next step then died in
                -- arithmetic instead of naming the checkpoint field.
                local moments: {m: Tensor?, v: Tensor?, max_v: Tensor?, t: number?}? = if type(entry) == 'table'
                    then (entry :: {m: Tensor?, v: Tensor?, max_v: Tensor?, t: number?})
                    else nil
                assert(moments ~= nil and moments.m ~= nil and moments.v ~= nil,
                    string.format('optimizer state entry %d needs .m and .v moments', i))
                local newM = moments.m :: Tensor
                local newV = moments.v :: Tensor
                local newMaxV: Tensor? = moments.max_v
                if amsgrad then
                    assert(newMaxV ~= nil,
                        string.format('optimizer state entry %d needs .max_v for amsgrad', i))
                elseif newMaxV ~= nil then
                    assert(false,
                        string.format('optimizer state entry %d has .max_v but amsgrad is false', i))
                end
                assert(type(moments.t) == 'number' and moments.t >= 0 and moments.t == moments.t,
                    string.format('optimizer state entry %d needs .t a non-negative number, got %s', i, tostring(moments.t)))
                local newT = moments.t :: number
                local st = states[p]
                if st == nil then
                    local z = p:clone()
                    z:zero_()
                    z:requires_grad_(false)
                    st = { m = z:clone(), v = z, t = 0, max_v = if amsgrad then z:clone() else nil }
                    states[p] = st
                end
                -- Task 490: name a wrong-shaped moment instead of letting copy_ decide.
                checkMoment('m', moments.m, p, i)
                checkMoment('v', moments.v, p, i)
                local mv: Tensor? = nil
                if amsgrad then
                    checkMoment('max_v', newMaxV, p, i)
                    mv = newMaxV :: Tensor
                end
                st.m:copy_(newM)
                st.v:copy_(newV)
                if amsgrad then
                    local dstMax = st.max_v
                    if dstMax == nil then
                        dstMax = p:clone()
                        dstMax:zero_()
                        dstMax:requires_grad_(false)
                        st.max_v = dstMax
                    end
                    (dstMax :: Tensor):copy_(mv :: Tensor)
                else
                    st.max_v = nil
                end
                st.t = newT
            end
            local savedLr: number? = incoming.lr :: number?
            if savedLr ~= nil then
                assert(type(savedLr) == 'number' and savedLr >= 0 and savedLr == savedLr,
                    'optimizer state lr must be a non-negative number, got ' .. tostring(savedLr))
                lr = savedLr
            end
            -- Task 183: restore beta1/beta2, eps and weight_decay from the saved state on resume.
            local savedBetas = incoming.betas :: {number}?
            if savedBetas ~= nil then
                assert(type(savedBetas) == 'table' and #savedBetas == 2,
                    'Adam state betas must be a pair {beta1, beta2}, got ' .. tostring(savedBetas))
                local sb1, sb2 = savedBetas[1], savedBetas[2]
                assert(type(sb1) == 'number' and sb1 >= 0 and sb1 < 1, 'Adam state betas[1] must be in [0, 1)')
                assert(type(sb2) == 'number' and sb2 >= 0 and sb2 < 1, 'Adam state betas[2] must be in [0, 1)')
                b1, b2 = sb1, sb2
            end
            local savedEps = incoming.eps :: number?
            if savedEps ~= nil then
                assert(type(savedEps) == 'number' and savedEps >= 0 and savedEps == savedEps,
                    'Adam state eps must be >= 0, got ' .. tostring(savedEps))
                eps = savedEps
            end
            local savedWdA = incoming.weight_decay :: number?
            if savedWdA ~= nil then
                assert(type(savedWdA) == 'number' and savedWdA >= 0,
                    'Adam state weight_decay must be >= 0, got ' .. tostring(savedWdA))
                wd = savedWdA
            end
            return self
        end,
        set_lr = function(_: Optimizer, v: number) assert(type(v) == "number" and v >= 0, "lr must be a non-negative number, got " .. tostring(v)) lr = v end,
    }
    return self
end
function Optimizers.Adam(params: ParameterSource, opts: {lr: number?, betas: {number}?, eps: number?, weight_decay: number?, amsgrad: boolean?}?): Optimizer
    return adamWith(false, params, opts)
end
function Optimizers.AdamW(params: ParameterSource, opts: {lr: number?, betas: {number}?, eps: number?, weight_decay: number?, amsgrad: boolean?}?): Optimizer
    return adamWith(true, params, opts)
end
-- Schedulers scale an optimizer's lr over time. They read the starting lr
-- from the optimizer, so they compose with any construction lr.
-- Task 506: scheduler checkpoint bodies used to be hand-copied per class, which is exactly how task 501 got a loader
-- demanding a field its own state_dict never wrote. One validator and one lr hand-off now serve every scheduler.
-- Task 514: scheduler states carry their own format tag. They can be restored standalone (503 pins do exactly
-- that), so the enclosing checkpoint's version is not always available to validate them.
local SCHED_FORMAT = 1

local function requireSchedulerOptimizer(name: string, opt: Types.RuntimeValue)
    if type(opt) ~= "table" or type((opt :: Optimizer).get_lr) ~= "function" or type((opt :: Optimizer).set_lr) ~= "function" then
        error(name .. " needs an optimizer with get_lr and set_lr, got " .. type(opt), 2)
    end
end
local function finiteSched(v: Types.RuntimeValue): boolean
    return type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge
end

local function checkSchedulerState(name: string, incoming: Types.SchedulerStateInput, required: { [string]: string })
    assert(type(incoming) == 'table', name .. ' load_state_dict needs a table')
    if incoming.format ~= nil then
        assert(incoming.format == SCHED_FORMAT, string.format(
            '%s state format %s is not supported (expected %d)', name, tostring(incoming.format), SCHED_FORMAT))
    end
    local fields = incoming :: {[string]: number | boolean?}
    for field, kind in pairs(required) do
        local v = fields[field]
        assert(type(v) == kind, string.format('%s load_state_dict needs .%s (%s)', name, field, kind))
        if field == 'last' then
            -- Task 504: a negative counter raised the lr instead of lowering it (cos is symmetric about zero).
            -- Task 513: measured - a fractional counter (2.5) loaded and stepped to 0.0072699525, a point no
            -- real run can occupy. NaN is already rejected by the same test.
            local lastValue = v :: number
            assert(
                lastValue >= 0 and lastValue % 1 == 0,
                string.format('%s load_state_dict needs a whole, non-negative .last, got %s', name, tostring(v))
            )
        end
    end
end

-- Task 505: the optimizer owns `lr`; a scheduler's checkpointed lr is only a snapshot for seeding a fresh optimizer.
-- Restoring the optimizer state *after* the scheduler state silently overwrites it (measured: lr 0.005000 while the
-- scheduler believed 0.001250), so strict mode refuses the disagreement instead of running at the wrong rate.
local function applySchedulerLr(name: string, opt: Optimizer, incoming: Types.SchedulerStateInput)
    local savedLr = incoming.lr :: number?
    if savedLr == nil then return end
    if incoming.strict == true then
        local current = opt:get_lr()
        assert(
            math.abs(current - savedLr) <= 1e-12,
            string.format(
                '%s load_state_dict: optimizer lr %.10f disagrees with checkpointed lr %.10f; load the optimizer state before the scheduler state',
                name,
                current,
                savedLr
            )
        )
    end
    opt:set_lr(savedLr)
end

function Optimizers.StepLR(opt: Optimizer, opts: {step_size: number?, gamma: number?}?): Scheduler
    requireSchedulerOptimizer("StepLR", opt)
    if opts ~= nil and type(opts) ~= "table" then error("StepLR: opts must be a table, got " .. type(opts), 2) end
    local o: {step_size: number?, gamma: number?} = opts or {}
    local stepSize = o.step_size or 30
    local gamma = o.gamma or 0.1
    assert(finiteSched(stepSize) and stepSize >= 1 and stepSize == math.floor(stepSize), "StepLR needs step_size >= 1 (a whole number), got " .. tostring(stepSize))
    assert(finiteSched(gamma) and gamma > 0, "StepLR needs gamma > 0 (a finite number), got " .. tostring(gamma))
    local last = 0
    local self: Scheduler
    self = {
        step = function(_self: Scheduler, _metric: number?)
            last += 1
            if last % stepSize == 0 then
                opt:set_lr(opt:get_lr() * gamma)
            end
        end,
        get_lr = function(_self: Scheduler) return opt:get_lr() end,
        -- Task 489: a resumed run must not restart the schedule, so expose the counter.
        state_dict = function(_self: Scheduler): Types.SchedulerState
            return { last = last, step_size = stepSize, gamma = gamma, lr = opt:get_lr(), format = SCHED_FORMAT }
        end,
        load_state_dict = function(_self: Scheduler, incoming: Types.SchedulerStateInput): Scheduler
            checkSchedulerState('StepLR', incoming, { last = 'number' })
            last = incoming.last :: number
            applySchedulerLr('StepLR', opt, incoming)
            return self
        end,
    }
    return self
end
function Optimizers.ExponentialLR(opt: Optimizer, opts: {gamma: number?}?): Scheduler
    requireSchedulerOptimizer("ExponentialLR", opt)
    if opts ~= nil and type(opts) ~= "table" then error("ExponentialLR: opts must be a table, got " .. type(opts), 2) end
    local o: {gamma: number?} = opts or {}
    local gamma = o.gamma or 0.9
    assert(finiteSched(gamma) and gamma > 0, "ExponentialLR needs gamma > 0 (a finite number), got " .. tostring(gamma))
    local self: Scheduler
    self = {
        step = function(_self: Scheduler, _metric: number?)
            opt:set_lr(opt:get_lr() * gamma)
        end,
        get_lr = function(_self: Scheduler) return opt:get_lr() end,
        -- Task 501: ExponentialLR has no step counter (each step is a pure gamma multiply), so the
        -- only state it carries is the current lr. Task 489 copied StepLR's `last` in here, which was
        -- nil in the saved table and made this loader unloadable.
        state_dict = function(_self: Scheduler): Types.SchedulerState
            return { gamma = gamma, lr = opt:get_lr(), format = SCHED_FORMAT }
        end,
        load_state_dict = function(_self: Scheduler, incoming: Types.SchedulerStateInput): Scheduler
            checkSchedulerState('ExponentialLR', incoming, { lr = 'number' })
            applySchedulerLr('ExponentialLR', opt, incoming)
            return self
        end,
    }
    return self
end
function Optimizers.CosineAnnealingLR(opt: Optimizer, opts: {T_max: number?, eta_min: number?}?): Scheduler
    requireSchedulerOptimizer("CosineAnnealingLR", opt)
    if opts ~= nil and type(opts) ~= "table" then error("CosineAnnealingLR: opts must be a table, got " .. type(opts), 2) end
    local o: {T_max: number?, eta_min: number?} = opts or {}
    local tmax = o.T_max or 100
    local etaMin = o.eta_min or 0
    assert(finiteSched(tmax) and tmax >= 1 and tmax == math.floor(tmax), "CosineAnnealingLR needs T_max >= 1 (a whole number), got " .. tostring(tmax))
    assert(finiteSched(etaMin) and etaMin >= 0, "CosineAnnealingLR needs eta_min >= 0 (a finite number), got " .. tostring(etaMin))
    local base = opt:get_lr()
    local last = 0
    local self: Scheduler
    self = {
        step = function(_self: Scheduler, _metric: number?)
            last += 1
            local t = math.min(last, tmax)
            opt:set_lr(etaMin + (base - etaMin) * (1 + math.cos(math.pi * t / tmax)) / 2)
        end,
        get_lr = function(_self: Scheduler) return opt:get_lr() end,
        -- Task 489: a resumed run must not restart the schedule, so expose the counter.
        state_dict = function(_self: Scheduler): Types.SchedulerState
            return { last = last, base = base, T_max = tmax, eta_min = etaMin, lr = opt:get_lr(), format = SCHED_FORMAT }
        end,
        load_state_dict = function(_self: Scheduler, incoming: Types.SchedulerStateInput): Scheduler
            checkSchedulerState('CosineAnnealingLR', incoming, { last = 'number' })
            last = incoming.last :: number
            -- Task 489: base is captured at construction, so it is part of the state; otherwise a
            -- resumed run climbs from the resumed lr instead of the original one (measured 0.0052 vs 0.0040).
            local savedBase = incoming.base :: number?
            if savedBase ~= nil then base = savedBase end
            applySchedulerLr('CosineAnnealingLR', opt, incoming)
            return self
        end,
    }
    return self
end
function Optimizers.ReduceLROnPlateau(opt: Optimizer, opts: {factor: number?, patience: number?, min_lr: number?, mode: string?, min_delta: number?}?): Scheduler
    requireSchedulerOptimizer("ReduceLROnPlateau", opt)
    if opts ~= nil and type(opts) ~= "table" then error("ReduceLROnPlateau: opts must be a table, got " .. type(opts), 2) end
    local o: {factor: number?, patience: number?, min_lr: number?, mode: string?, min_delta: number?} = opts or {}
    local factor = o.factor or 0.1
    local patience = o.patience or 10
    local minLR = o.min_lr or 0
    local mode = o.mode or "min"
    local minDelta = o.min_delta or 0
    assert(finiteSched(factor) and factor > 0 and factor < 1, "ReduceLROnPlateau needs 0 < factor < 1 (a finite number), got " .. tostring(factor))
    assert(finiteSched(patience) and patience >= 0 and patience == math.floor(patience), "ReduceLROnPlateau needs patience >= 0 (a whole number), got " .. tostring(patience))
    assert(mode == "min" or mode == "max", "ReduceLROnPlateau mode must be min or max")
    assert(finiteSched(minLR) and minLR >= 0, "ReduceLROnPlateau needs min_lr >= 0 (a finite number), got " .. tostring(minLR))
    assert(finiteSched(minDelta) and minDelta >= 0, "ReduceLROnPlateau needs min_delta >= 0 (a finite number), got " .. tostring(minDelta))
    local best: number? = nil
    local bad = 0
    local self: Scheduler
    self = {
        step = function(_self: Scheduler, metric: number?)
            assert(metric ~= nil, "ReduceLROnPlateau.step needs a metric")
            assert(type(metric) == "number" and metric == metric, "ReduceLROnPlateau.step needs a numeric metric, got " .. type(metric))
            local m = metric :: number
            local improved = false
            if best == nil then
                improved = true
            elseif mode == "min" then
                improved = m < (best :: number) - minDelta
            else
                improved = m > (best :: number) + minDelta
            end
            if improved then
                best = m
                bad = 0
            else
                bad += 1
                if bad > patience then
                    opt:set_lr(math.max(minLR, opt:get_lr() * factor))
                    bad = 0
                end
            end
        end,
        get_lr = function(_self: Scheduler) return opt:get_lr() end,
        -- Task 492: the plateau scheduler is driven by best/bad counters, so a resumed run must
        -- carry them or it needs `patience` fresh steps before the next reduction.
        state_dict = function(_self: Scheduler): Types.SchedulerState
            return { best = best, bad = bad, lr = opt:get_lr(), patience = patience, factor = factor, format = SCHED_FORMAT }
        end,
        load_state_dict = function(_self: Scheduler, incoming: Types.SchedulerStateInput): Scheduler
            checkSchedulerState('ReduceLROnPlateau', incoming, { bad = 'number' })
            local savedBad = incoming.bad :: number
            assert(finiteSched(savedBad) and savedBad >= 0 and savedBad == math.floor(savedBad),
                'ReduceLROnPlateau load_state_dict needs .bad a whole number >= 0, got ' .. tostring(savedBad))
            bad = savedBad
            local savedBest = incoming.best
            if savedBest ~= nil then
                assert(finiteSched(savedBest), 'ReduceLROnPlateau load_state_dict needs .best a finite number, got ' .. tostring(savedBest))
            end
            best = savedBest :: number?
            applySchedulerLr('ReduceLROnPlateau', opt, incoming)
            return self
        end,
    }
    return self
end
-- Task 149: pure functions of step, so a resumed run reproduces the schedule from
-- the step counter alone (no hidden state to checkpoint).
function Optimizers.warmupCosineLR(step: number, baseLR: number, warmup: number, total: number, minLR: number?): number
	assert(step >= 0, "warmupCosineLR needs step >= 0")
	assert(baseLR >= 0, "warmupCosineLR needs baseLR >= 0")
	assert(warmup >= 0, "warmupCosineLR needs warmup >= 0")
	assert(total >= 1 and total >= warmup, "warmupCosineLR needs total >= max(1, warmup)")
	local lo = minLR or 0
	assert(lo >= 0, "warmupCosineLR needs minLR >= 0")
	if warmup > 0 and step < warmup then
		return baseLR * step / warmup
	end
	local span = total - warmup
	if span <= 0 then
		return lo
	end
	local t = math.min(step - warmup, span)
	return lo + (baseLR - lo) * (1 + math.cos(math.pi * t / span)) / 2
end
function Optimizers.stepDecayLR(step: number, baseLR: number, stepSize: number, gamma: number, minLR: number?): number
	assert(step >= 0, "stepDecayLR needs step >= 0")
	assert(baseLR >= 0, "stepDecayLR needs baseLR >= 0")
	assert(stepSize >= 1, "stepDecayLR needs stepSize >= 1")
	assert(gamma > 0, "stepDecayLR needs gamma > 0")
	local lo = minLR or 0
	local v = baseLR * gamma ^ math.floor(step / stepSize)
	return math.max(lo, v)
end
-- Task 149: linear warmup then cosine decay. The base lr is read at construction so
-- this composes with whatever lr the optimizer was built with.
function Optimizers.WarmupCosineLR(opt: Optimizer, opts: {warmup_steps: number?, total_steps: number?, eta_min: number?}?): Scheduler
	requireSchedulerOptimizer("WarmupCosineLR", opt)
	if opts ~= nil and type(opts) ~= "table" then error("WarmupCosineLR: opts must be a table, got " .. type(opts), 2) end
	local o: {warmup_steps: number?, total_steps: number?, eta_min: number?} = opts or {}
	local warmup = o.warmup_steps or 0
	local total = o.total_steps or 100
	local etaMin = o.eta_min or 0
	assert(finiteSched(warmup) and warmup >= 0, "WarmupCosineLR needs warmup_steps >= 0 (a finite number), got " .. tostring(warmup))
	assert(finiteSched(total) and total >= 1 and total >= warmup, "WarmupCosineLR needs total_steps >= max(1, warmup_steps), got " .. tostring(total))
	assert(finiteSched(etaMin) and etaMin >= 0, "WarmupCosineLR needs eta_min >= 0 (a finite number), got " .. tostring(etaMin))
	local base = opt:get_lr()
	local last = 0
	local self: Scheduler
	self = {
		step = function(_self: Scheduler, _metric: number?)
			last += 1
			-- Task 181a/audit: one owner of the schedule (the pure function), so the stateful
			-- edge total_steps == warmup_steps returns eta_min on the final step, not the peak.
			opt:set_lr(Optimizers.warmupCosineLR(last, base, warmup, total, etaMin))
		end,
		get_lr = function(_self: Scheduler) return opt:get_lr() end,
		-- Task 503: this scheduler counts steps and captures its base lr at construction, so both are
		-- part of its state; without them a resumed run silently restarts the warmup from zero.
		state_dict = function(_self: Scheduler): Types.SchedulerState
			return { last = last, warmup_steps = warmup, base = base, lr = opt:get_lr(), format = SCHED_FORMAT }
		end,
		load_state_dict = function(_self: Scheduler, incoming: Types.SchedulerStateInput): Scheduler
			checkSchedulerState('WarmupCosineLR', incoming, { last = 'number' })
			last = incoming.last :: number
			local savedBase = incoming.base :: number?
			if savedBase ~= nil then base = savedBase end
			applySchedulerLr('WarmupCosineLR', opt, incoming)
			return self
		end,
	}
	return self
end
-- Pure linear warmup that holds the base lr once it is reached.
function Optimizers.LinearWarmup(opt: Optimizer, opts: {warmup_steps: number?}?): Scheduler
	requireSchedulerOptimizer("LinearWarmup", opt)
	if opts ~= nil and type(opts) ~= "table" then error("LinearWarmup: opts must be a table, got " .. type(opts), 2) end
	local o: {warmup_steps: number?} = opts or {}
	local warmup = o.warmup_steps or 10
	assert(finiteSched(warmup) and warmup >= 1, "LinearWarmup needs warmup_steps >= 1 (a finite number), got " .. tostring(warmup))
	local base = opt:get_lr()
	local last = 0
	local self: Scheduler
	self = {
		step = function(_self: Scheduler, _metric: number?)
			last += 1
			opt:set_lr(base * math.min(last, warmup) / warmup)
		end,
		get_lr = function(_self: Scheduler) return opt:get_lr() end,
		-- Task 503: this scheduler counts steps and captures its base lr at construction, so both are
		-- part of its state; without them a resumed run silently restarts the warmup from zero.
		state_dict = function(_self: Scheduler): Types.SchedulerState
			return { last = last, warmup_steps = warmup, base = base, lr = opt:get_lr(), format = SCHED_FORMAT }
		end,
		load_state_dict = function(_self: Scheduler, incoming: Types.SchedulerStateInput): Scheduler
			checkSchedulerState('LinearWarmup', incoming, { last = 'number' })
			last = incoming.last :: number
			local savedBase = incoming.base :: number?
			if savedBase ~= nil then base = savedBase end
			applySchedulerLr('LinearWarmup', opt, incoming)
			return self
		end,
	}
	return self
end
-- Gradient clipping (torch.nn.utils parity). Operates out-of-place under
-- disabled grad so clipped grads stay detached, like freshly computed ones.
function Optimizers.clip_grad_norm_(params: ParameterSource, maxNorm: number, normType: number?): number
    assert(type(maxNorm) == "number" and maxNorm > 0 and maxNorm == maxNorm and maxNorm ~= math.huge, "clip_grad_norm_ needs maxNorm > 0 (a finite number), got " .. tostring(maxNorm))
    local p = normType or 2
    assert(type(p) == "number" and (p == math.huge or (p > 0 and p == p)), "clip_grad_norm_: normType must be a positive number or math.huge, got " .. tostring(p))
    local ps = normalizeParams(params)
    local pairs: {{p: Tensor, g: Tensor}} = {}
    for _, t in ipairs(ps) do
        if t.grad ~= nil then table.insert(pairs, {p = t, g = t.grad}) end
    end
    assert(#pairs > 0, "clip_grad_norm_: no grads to clip")
    local total: number
    if p == math.huge then
        total = 0
        for _, pr in ipairs(pairs) do
            local m = pr.g:abs():max():item()
            if m > total then total = m end
        end
    else
        local s = 0
        for _, pr in ipairs(pairs) do
            s += pr.g:abs():pow(p):sum():item()
        end
        total = s ^ (1 / p)
    end
    if total > maxNorm then
        local scale = maxNorm / total
        noGradStep(function()
            for _, pr in ipairs(pairs) do
                -- Task 152: scale the grad tensor itself, so anything holding a
                -- reference to param.grad (a second clip, logging, a debugger) sees
                -- the clip. Backward leaves requires_grad set on grads, and
                -- MulInplace refuses those, so drop the flag first: a gradient is
                -- data, not a graph node. Fall back to rebinding if that is refused.
                local g = pr.g
                pcall(function() g.requires_grad = false end)
                local okScale = pcall(function() g:mul_(scale) end)
                if not okScale then pr.p.grad = g:mul(scale) end
            end
        end)
    end
    return total
end
function Optimizers.clip_grad_value_(params: ParameterSource, clipValue: number)
    assert(clipValue > 0, "clip_grad_value_ needs clipValue > 0")
    local ps = normalizeParams(params)
    local found = false
    noGradStep(function()
        for _, t in ipairs(ps) do
            local g = t.grad
            if g ~= nil then
                found = true
                pcall(function() g.requires_grad = false end)
                local okClamp = pcall(function() g:copy_(g:clamp(-clipValue, clipValue)) end)
                if not okClamp then t.grad = g:clamp(-clipValue, clipValue) end
            end
        end
    end)
    assert(found, "clip_grad_value_: no grads to clip")
end
return Optimizers