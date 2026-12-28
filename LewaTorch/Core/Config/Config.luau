--!strict
--////////////////////////////////////////////////////////////////////
-- Config  global + per-tensor inheritance
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type TensorConfig = Types.TensorConfig
type GlobalConfig = Types.GlobalConfig
type ParallelConfig = Types.ParallelConfig
type Tensor = Types.Tensor
type TensorPrivate = Types.TensorPrivate

local Config = {}

-- 683: resolving the no-override config rebuilt the same table for every tensor (404 B/op).
-- Build it once, freeze it so a caller that mutates the shared default fails loudly.
local _cachedDefault: TensorConfig? = nil
-- 696: the override path still built a result table plus its Parallel table per call (496.6 B/op).
-- Tensor.new only ever overrides dtype/device, and everything else in the result comes from the global,
-- so that case is memoized on (dtype, device) and the frozen result is shared. SetGlobal clears it.
local _memoScalar: { [Types.DType]: { [Types.Device]: TensorConfig } } = {}
local _freeze = table.freeze

local _anomalyEnabled = false
local _global: GlobalConfig = {
    Parallel = { Workers = 0 },
    DefaultDType = Types.Enums.DType.Float32,
    DefaultDevice = Types.Enums.Device.CPU,
    DefaultChunkSize = 65536,
    operationYieldCount = nil,
}

function Config.GetGlobal(): GlobalConfig
    -- return shallow copy to avoid mutation
    return {
        Parallel = if _global.Parallel then { Workers = _global.Parallel.Workers } else nil,
        DefaultDType = _global.DefaultDType,
        DefaultDevice = _global.DefaultDevice,
        DefaultChunkSize = _global.DefaultChunkSize,
        operationYieldCount = _global.operationYieldCount,
    }
end

function Config.SetGlobal(cfg: GlobalConfig)
    _cachedDefault = nil
    _memoScalar = {}
    if cfg.Parallel ~= nil then
        if cfg.Parallel == nil then
            _global.Parallel = nil
        else
            _global.Parallel = {}
            if cfg.Parallel.Workers ~= nil then
                _global.Parallel.Workers = cfg.Parallel.Workers
            else
                _global.Parallel.Workers = nil
            end
            -- if empty table, keep as {Workers=nil} meaning inherit? but global should default to 0 if nil?
            -- Keep as is
        end
    end
    if cfg.DefaultDType ~= nil then _global.DefaultDType = cfg.DefaultDType end
    if cfg.DefaultDevice ~= nil then _global.DefaultDevice = cfg.DefaultDevice end
    if cfg.DefaultChunkSize ~= nil then _global.DefaultChunkSize = cfg.DefaultChunkSize end
    if cfg.operationYieldCount ~= nil then _global.operationYieldCount = cfg.operationYieldCount end
    if cfg.anomaly ~= nil then _anomalyEnabled = cfg.anomaly end
end

-- Merge: operation override -> tensor override -> global -> default
function Config.Resolve(tensorConfig: TensorConfig?, operationConfig: TensorConfig?): TensorConfig
    local g = _global
    local cacheable = (tensorConfig == nil and operationConfig == nil)
    if cacheable and _cachedDefault ~= nil then
        return _cachedDefault :: TensorConfig
    end
    -- 696: the common override is a dtype or a device and nothing else. Everything else in the result is
    -- a function of the global, which SetGlobal invalidates this memo for, so the entry can be shared.
    if not cacheable and operationConfig == nil
        and tensorConfig.Parallel == nil and tensorConfig.requires_grad == nil
        and tensorConfig.ChunkSize == nil and tensorConfig.operationYieldCount == nil then
        local dt = tensorConfig.dtype or g.DefaultDType or Types.Enums.DType.Float32
        local dv = tensorConfig.device or g.DefaultDevice or Types.Enums.Device.CPU
        local seen = _memoScalar[dt]
        if seen == nil then
            seen = {}
            _memoScalar[dt] = seen
        end
        local hit = seen[dv]
        if hit ~= nil then
            return hit :: TensorConfig
        end
        local workers = if g.Parallel and g.Parallel.Workers ~= nil then g.Parallel.Workers else 0
        local par: ParallelConfig = { Workers = workers }
        local built: TensorConfig = {
            dtype = dt,
            device = dv,
            Parallel = par,
            operationYieldCount = g.operationYieldCount,
        }
        if _freeze then
            _freeze(par)
            _freeze(built)
        end
        seen[dv] = built
        return built :: TensorConfig
    end
    local result: TensorConfig = {}
    -- start with defaults
    local defaultDType = g.DefaultDType or Types.Enums.DType.Float32
    local defaultDevice = g.DefaultDevice or Types.Enums.Device.CPU
    local defaultWorkers = if g.Parallel and g.Parallel.Workers ~= nil then g.Parallel.Workers else 0

    -- Actually we need to distinguish: tensorConfig not provided vs Parallel=nil vs Workers=nil
    -- The spec says:
    -- Parallel = nil => remove override inherit
    -- Parallel = {Workers=nil} => remove Workers override inherit
    -- Workers=0 => explicit sequential
    -- Our Resolve caller will pass tensorConfig as table where absence means no override.
    -- But Lua cannot distinguish absent vs nil? We use explicit check for key existence via rawget?
    -- We'll assume that if tensorConfig.Parallel == nil and tensorConfig provided, we treat as no override
    -- However for explicit removal, caller will set Parallel = nil via set_config which clears override.
    -- Simpler: handle via merger that checks if tensorConfig has Parallel field set to nil explicitly => we can't detect.
    -- Workaround: Tensor.set_config will manage override storage separately and Resolve will just compose.
    -- For now, simple inheritance:

    result.dtype = defaultDType
    result.device = defaultDevice
    result.Parallel = { Workers = defaultWorkers }
    result.operationYieldCount = g.operationYieldCount

    -- apply tensor override
    if tensorConfig then
        if tensorConfig.dtype ~= nil then result.dtype = tensorConfig.dtype end
        if tensorConfig.device ~= nil then result.device = tensorConfig.device end
        if tensorConfig.Parallel ~= nil then
            -- tensorConfig.Parallel could be table with Workers maybe nil
            if tensorConfig.Parallel.Workers ~= nil then
                result.Parallel = { Workers = tensorConfig.Parallel.Workers }
            else
                -- Workers nil means inherit from global: keep defaultWorkers
                -- unless Parallel itself is meant to be removed? But we already have default
                if next(tensorConfig.Parallel) == nil then
                    -- empty table? treat as inherit
                else
                    -- Workers == nil inside non-empty table => inherit
                end
            end
        end
        -- For case where caller explicitly wants to remove Parallel override, they would set tensorConfig.Parallel = nil
        -- which we treat as no override (inherit). So fine.
        if tensorConfig.requires_grad ~= nil then result.requires_grad = tensorConfig.requires_grad end
        if tensorConfig.ChunkSize ~= nil then result.ChunkSize = tensorConfig.ChunkSize end
        if tensorConfig.operationYieldCount ~= nil then result.operationYieldCount = tensorConfig.operationYieldCount end
    end

    if operationConfig then
        if operationConfig.dtype ~= nil then result.dtype = operationConfig.dtype end
        if operationConfig.device ~= nil then result.device = operationConfig.device end
        if operationConfig.Parallel and operationConfig.Parallel.Workers ~= nil then
            result.Parallel = { Workers = operationConfig.Parallel.Workers }
        end
        if operationConfig.operationYieldCount ~= nil then result.operationYieldCount = operationConfig.operationYieldCount end
    end

    if cacheable then
        if _freeze and result.Parallel ~= nil then _freeze(result.Parallel) end
        if _freeze then _freeze(result) end
        _cachedDefault = result
    end
    return result
end

function Config.ResolveWorkers(tensorConfig: TensorConfig?): number
    local r = Config.Resolve(tensorConfig, nil)
    if r.Parallel and r.Parallel.Workers ~= nil then
        return r.Parallel.Workers
    else
        return 0
    end
end

-- Autograd global switch (canonical owner; init mirrors it on LewaTorch._gradEnabled
-- for external readers). Leaf module so Tensor/Execution can consult it
-- without requiring the LewaTorch root.
local _gradEnabled = true
function Config.IsGradEnabled(): boolean
    return _gradEnabled
end
function Config.SetGradEnabled(flag: boolean)
    _gradEnabled = flag and true or false
end
function Config.IsAnomalyEnabled(): boolean
    return _anomalyEnabled
end
function Config.SetAnomalyEnabled(flag: boolean)
    _anomalyEnabled = flag and true or false
end
-- Scoped grad flag: runs fn with the flag set, always restores (even on
-- error), and returns fn's exact results. Single source behind
-- LewaTorch.with_no_grad/with_grad and Optimizers' no-grad steps.
function Config.DoWithGrad<T...>(flag: boolean, fn: () -> T...): T...
    local prev = _gradEnabled
    _gradEnabled = flag and true or false
    -- any-packed locally; the declared T... signature is the contract.
    local packed = table.pack(pcall(fn))
    _gradEnabled = prev
    if not packed[1] then error(packed[2], 0) end
    return table.unpack(packed, 2, packed.n)
end

--////////////////////////////////////////////////////////////////////
-- Cooperative yield accounting (operationYieldCount, global + per-tensor)
--////////////////////////////////////////////////////////////////////
local _globalOps = 0
local _tensorOps: { [Tensor]: number } = setmetatable({}, {__mode = "k"})
function Config.ResolveYieldCount(tensorOverride: TensorConfig?): number?
    if tensorOverride ~= nil and tensorOverride.operationYieldCount ~= nil then
        return tensorOverride.operationYieldCount
    end
    return _global.operationYieldCount
end
function Config.NoteOp(inputs: {Tensor}?)
    _globalOps += 1
    local gThresh = _global.operationYieldCount
    local gFire = gThresh ~= nil and (gThresh :: number) > 0 and _globalOps >= (gThresh :: number)
    local tFire = false
    if inputs ~= nil then
        for _, inp in ipairs(inputs) do
            if typeof(inp) == "table" then
                local ov = (inp :: TensorPrivate)._configOverride
                if ov ~= nil and ov.operationYieldCount ~= nil and (ov.operationYieldCount :: number) > 0 then
                    local th: number = ov.operationYieldCount
                    local c = ((_tensorOps[inp] or 0) :: number) + 1
                    if c >= th then
                        tFire = true
                        _tensorOps[inp] = 0
                    else
                        _tensorOps[inp] = c
                    end
                end
            end
        end
    end
    if gFire then _globalOps = 0 end
    if (gFire or tFire) and coroutine.isyieldable() then task.wait() end
end

--////////////////////////////////////////////////////////////////////
-- In-place capture target stack (Tensor.in_place redirect)
--////////////////////////////////////////////////////////////////////
local _inPlace: {Tensor} = {}
function Config.PushInPlace(t: Tensor)
    table.insert(_inPlace, t)
end
function Config.PopInPlace()
    assert(#_inPlace > 0, "Config: in_place stack underflow")
    table.remove(_inPlace)
end
function Config.PeekInPlace(): Tensor?
    if #_inPlace == 0 then return nil end
    return _inPlace[#_inPlace]
end

return Config
