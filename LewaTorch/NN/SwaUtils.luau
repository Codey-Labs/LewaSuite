--!optimize 2
--////////////////////////////////////////////////////////////////////
-- NN.SwaUtils  torch.optim.swa_utils-compatible helpers
--
-- AveragedModel (stochastic weight averaging), SWALR (learning-rate
-- anneal toward swa_lr) and update_bn (recompute batch-norm running
-- statistics over a loader). Self-contained: requires only ExtraCommon
-- and the Config module.
--////////////////////////////////////////////////////////////////////
local C = require(script.Parent.Parent.ExtraCommon)
local ConfigMod = C.Config
local Types = C.Types
type Tensor = Types.Tensor
type RuntimeValue = Types.RuntimeValue
type StateDict = {[string]: RuntimeValue}
type DataBatch = Types.DataBatch
type DeviceSpec = Types.DeviceSpec

export type NamedParameterModule = {
    named_parameters: (self: NamedParameterModule) -> {[string]: Tensor},
    forward: (self: NamedParameterModule, ...RuntimeValue) -> RuntimeValue,
    train: ((self: NamedParameterModule, mode: boolean?) -> ())?,
    is_training: ((self: NamedParameterModule) -> boolean)?,
}
export type AvgFn = (avg: Tensor, p: Tensor, n: number) -> Tensor
export type AveragedModelOptions = {
    avg_fn: AvgFn?,
    use_buffers: boolean?,
}
export type AveragedModelInstance = {
    module: NamedParameterModule,
    _averaged: {[string]: Tensor},
    _count: {[string]: number},
    _avgFn: AvgFn?,
    _useBuffers: boolean,
    n_averaged: number,
    update_parameters: (self: AveragedModelInstance, model: NamedParameterModule) -> AveragedModelInstance,
    forward: (self: AveragedModelInstance, ...RuntimeValue) -> RuntimeValue,
    state_dict: (self: AveragedModelInstance) -> {[string]: Tensor},
    load_state_dict: (self: AveragedModelInstance, state: StateDict) -> AveragedModelInstance,
}
export type OptimizerLike = {
    get_lr: (self: OptimizerLike) -> number,
    set_lr: (self: OptimizerLike, lr: number) -> (),
}
export type SwaSchedulerOptions = {
    swa_lr: number,
    anneal_epochs: number?,
    anneal_strategy: string?,
    last_epoch: number?,
}
export type SchedulerLike = {
    optimizer: OptimizerLike,
    swa_lr: number,
    anneal_epochs: number,
    anneal_strategy: string,
    base_lr: number,
    last_epoch: number,
    step: (self: SchedulerLike, metric: number?) -> number,
    get_lr: (self: SchedulerLike) -> number,
    get_last_lr: (self: SchedulerLike) -> {number},
    state_dict: (self: SchedulerLike) -> StateDict,
    load_state_dict: (self: SchedulerLike, incoming: StateDict) -> SchedulerLike,
}
export type BatchIterator = () -> DataBatch?
export type LoaderLike = (() -> BatchIterator) | {batches: (self: LoaderLike) -> BatchIterator}

local M = {}

local function tensorValues(t: Tensor): {number}
    return C.flatTable(t)
end

local function copyValuesInPlace(dst: Tensor, values: {number})
    local dt = dst.dtype
    ConfigMod.DoWithGrad(false, function()
        local src = C.fromFlat(dst.shape, values, dt)
        local ok = pcall(function() dst:copy_(src) end)
        if not ok then
            local st = C.stridesOf(dst.shape)
            for i = 1, #values do
                dst:set_(C.coordOf(i - 1, dst.shape, st), values[i])
            end
        end
    end)
end

local function cloneDetached(t: Tensor): Tensor
    local c = C.fromFlat(t.shape, tensorValues(t), t.dtype)
    c.requires_grad = false
    return c
end

-- AveragedModel ----------------------------------------------------------

local AveragedModel = {}
AveragedModel.__index = AveragedModel

function AveragedModel.new(model: NamedParameterModule, opts: AveragedModelOptions?): AveragedModelInstance
    assert(type(model) == "table" and type(model.named_parameters) == "function",
        "AveragedModel.new: expected a Module with named_parameters")
    local o: AveragedModelOptions = opts or {}
    if o.avg_fn ~= nil then
        assert(type(o.avg_fn) == "function", "AveragedModel: avg_fn must be a function")
    end
    return setmetatable({
        module = model,
        _averaged = {},
        _count = {},
        _avgFn = o.avg_fn,
        _useBuffers = o.use_buffers == true,
        n_averaged = 0,
    }, AveragedModel) :: AveragedModelInstance
end
setmetatable(AveragedModel, { __call = function(_: typeof(AveragedModel), model: NamedParameterModule, opts: AveragedModelOptions?): AveragedModelInstance return AveragedModel.new(model, opts) end })

function AveragedModel:update_parameters(model: NamedParameterModule): AveragedModelInstance
    assert(type(model) == "table" and type(model.named_parameters) == "function",
        "AveragedModel:update_parameters: expected a Module")
    self.n_averaged += 1
    local params = model:named_parameters()
    for name, p in pairs(params) do
        local avg = self._averaged[name]
        if avg == nil then
            avg = cloneDetached(p)
            self._averaged[name] = avg
            self._count[name] = 1
        else
            local n = (self._count[name] or 1) + 1
            self._count[name] = n
            local nextAvg
            if self._avgFn ~= nil then
                nextAvg = self._avgFn(avg, p, n)
                assert(C.isTensor(nextAvg), "AveragedModel: avg_fn must return a Tensor")
                avg = nextAvg
            else
                avg = avg:add(p:sub(avg):div(n))
            end
            avg.requires_grad = false
            self._averaged[name] = avg
        end
    end
    return self
end

function AveragedModel:forward(...: RuntimeValue): RuntimeValue
    local params = self.module:named_parameters()
    local saved = {}
    local swapped = {}
    local didSwap = false
    for name, avg in pairs(self._averaged) do
        local p = params[name]
        if p ~= nil and p.shape ~= nil then
            saved[name] = tensorValues(p)
            copyValuesInPlace(p, tensorValues(avg))
            swapped[#swapped + 1] = name
            didSwap = true
        end
    end
    local packed = table.pack(pcall(function(...) return self.module:forward(...) end, ...))
    if didSwap then
        for _, name in ipairs(swapped) do
            local p = params[name]
            if p ~= nil then
                copyValuesInPlace(p, saved[name])
            end
        end
    end
    if not packed[1] then
        error(packed[2], 0)
    end
    return table.unpack(packed, 2, packed.n)
end

AveragedModel.__call = function(self: AveragedModelInstance, ...: RuntimeValue): RuntimeValue
    return self:forward(...)
end

function AveragedModel:state_dict(): {[string]: Tensor}
    local out = {}
    for name, t in pairs(self._averaged) do
        out[name] = cloneDetached(t)
    end
    return out
end

function AveragedModel:load_state_dict(state: StateDict): AveragedModelInstance
    assert(type(state) == "table", "AveragedModel:load_state_dict needs a table")
    self._averaged = {}
    self._count = {}
    for name, t in pairs(state) do
        if C.isTensor(t) then
            self._averaged[name] = cloneDetached(t)
        end
    end
    self.n_averaged = 0
    return self
end

M.AveragedModel = AveragedModel

-- SWALR ------------------------------------------------------------------

function M.SWALR(optimizer: OptimizerLike, swa_lr: number | SwaSchedulerOptions, anneal_epochs: number?, anneal_strategy: string?, last_epoch: number?): SchedulerLike
    local opts: SwaSchedulerOptions
    if type(swa_lr) == "table" then
        opts = swa_lr :: SwaSchedulerOptions
    else
        opts = { swa_lr = swa_lr, anneal_epochs = anneal_epochs, anneal_strategy = anneal_strategy, last_epoch = last_epoch }
    end
    assert(type(optimizer) == "table" and type(optimizer.get_lr) == "function" and type(optimizer.set_lr) == "function",
        "SWALR: expected an optimizer with get_lr and set_lr")
    local target = opts.swa_lr
    assert(type(target) == "number" and target > 0, "SWALR: swa_lr must be > 0, got " .. tostring(target))
    local epochs = opts.anneal_epochs or 10
    assert(type(epochs) == "number" and epochs >= 1 and epochs % 1 == 0,
        "SWALR: anneal_epochs must be an integer >= 1, got " .. tostring(epochs))
    local strategy = opts.anneal_strategy or "cos"
    assert(strategy == "cos" or strategy == "linear", "SWALR: anneal_strategy must be 'cos' or 'linear', got " .. tostring(strategy))
    local baseLr = optimizer:get_lr()
    local last = opts.last_epoch or -1
    assert(type(last) == "number" and last >= -1 and last % 1 == 0, "SWALR: last_epoch must be an integer >= -1")

    local function lrAt(epoch: number): number
        if epoch >= epochs then return target end
        local t = math.max(epoch, 0) / epochs
        if strategy == "cos" then
            return target + (baseLr - target) * (1 + math.cos(math.pi * t)) / 2
        end
        return baseLr + (target - baseLr) * t
    end

    local self: SchedulerLike
    self = {
        optimizer = optimizer,
        swa_lr = target,
        anneal_epochs = epochs,
        anneal_strategy = strategy,
        base_lr = baseLr,
        last_epoch = last,
        step = function(_: SchedulerLike, _metric: number?): number
            last += 1
            self.last_epoch = last
            local lr = lrAt(last)
            optimizer:set_lr(lr)
            return lr
        end,
        get_lr = function(_: SchedulerLike): number
            return optimizer:get_lr()
        end,
        get_last_lr = function(_: SchedulerLike): {number}
            return { optimizer:get_lr() }
        end,
        state_dict = function(_: SchedulerLike): StateDict
            return {
                last = last, base_lr = baseLr, swa_lr = target, anneal_epochs = epochs,
                anneal_strategy = strategy, lr = optimizer:get_lr(), format = 1,
            }
        end,
        load_state_dict = function(_: SchedulerLike, incoming: StateDict): SchedulerLike
            assert(type(incoming) == "table", "SWALR load_state_dict needs a table")
            if incoming.format ~= nil then
                assert(incoming.format == 1, "SWALR unsupported scheduler state format")
            end
            if incoming.last ~= nil then
                assert(type(incoming.last) == "number" and incoming.last >= -1, "SWALR state .last must be >= -1")
                last = incoming.last
                self.last_epoch = last
            end
            if incoming.base_lr ~= nil then baseLr = incoming.base_lr :: number end
            if incoming.swa_lr ~= nil then target = incoming.swa_lr :: number; self.swa_lr = target end
            if incoming.lr ~= nil then optimizer:set_lr(incoming.lr :: number) end
            return self
        end,
    }
    -- Apply the epoch-0 learning rate immediately, matching the other schedulers.
    if last < 0 then
        optimizer:set_lr(lrAt(0))
    end
    return self
end

-- update_bn --------------------------------------------------------------

function M.update_bn(loader: LoaderLike, model: NamedParameterModule, device: DeviceSpec?, foreach: boolean?): NamedParameterModule
    assert(type(model) == "table" and type(model.forward) == "function" and type(model.train) == "function",
        "update_bn: expected a Module")
    local nextBatch: () -> BatchIterator
    if type(loader) == "function" then
        nextBatch = loader :: () -> BatchIterator
    elseif type(loader) == "table" and type((loader :: {batches: (self: LoaderLike) -> BatchIterator}).batches) == "function" then
        local loaderObj = loader :: {batches: (self: LoaderLike) -> BatchIterator}
        nextBatch = function() return loaderObj:batches() end
    else
        error("update_bn: loader must be a function or a DataLoader with batches()", 2)
    end
    local isTraining = model.is_training
    local wasTraining = type(isTraining) == "function" and (isTraining :: (self: NamedParameterModule) -> boolean)(model) or false
    model:train(true)
    ConfigMod.DoWithGrad(false, function()
        local iter = nextBatch()
        while true do
            local batch = iter()
            if batch == nil then break end
            local inputs = batch.inputs
            if inputs ~= nil then
                model:forward(inputs)
            end
        end
    end)
    model:train(wasTraining)
    return model
end

return M
