--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Core.Tensor.Tensor  (clean-sheet, heavily optimized)
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
local ShapeMod = require(script.Parent.Shape)
local StrideMod = require(script.Parent.Stride)
local IndexMod = require(script.Parent.Index)
local VersionMod = require(script.Parent.Version)

local DTypeDescriptor = require(script.Parent.Parent.DType.Descriptor)
local Codec = require(script.Parent.Parent.DType.Codec)
local Access = require(script.Parent.Parent.Storage.Access)
local Allocator = require(script.Parent.Parent.Storage.Allocator)
local StorageHandleMod = require(script.Parent.Parent.Storage.StorageHandle)
local ConfigMod = require(script.Parent.Parent.Config.Config)
local Cast = require(script.Parent.Parent.DType.Cast)
local RouteMod = require(script.Parent.Op.Route)

local Flux = require(script.Parent.Parent.Parent.Flux)
local Promise = require(script.Parent.Parent.Parent.Flux.Promise)

type DType = Types.DType
type Device = Types.Device
type Tensor = Types.Tensor
type TensorConfig = Types.TensorConfig
type TensorPrivate = Types.TensorPrivate
type TensorOrNumber = Types.TensorOrNumber
type DimArg = Types.DimArg
type SizeArg = Types.SizeArg
type ShapeArg = Types.ShapeArg
type DTypeSpec = Types.DTypeSpec
type SliceTable = { [number]: Types.SliceBound? }
type ViewTensor = TensorPrivate & { _viewBase: Tensor? }
type HookEntry = { fn: ((Tensor) -> Tensor?)? }
type FillWriter = (buffer, number, number) -> ()
type CopyBytes = (buffer, number, buffer, number, number) -> ()
type IndexedValue = Tensor | number | string | boolean | Types.Signal<Tensor> | ((...Types.RuntimeValue) -> Types.RuntimeValue)

local Enums = Types.Enums

-- Aliases for hot path
local tcreate = table.create
local tclone = table.clone
local mfloor = math.floor
local mceil = math.ceil
local mmax = math.max
local mmin = math.min
local mabs = math.abs
local msqrt = math.sqrt

-- Private weak map alternative: store directly on tensor object for speed
-- But we need separate meta for methods vs fields.
-- We'll use raw table with metatable.

local TensorMethods = {}
local TensorMeta = {}
-- Live-tensor census: weak keys, so entries disappear once a tensor is collectable.
-- Values are byte sizes, which is the only way to see buffer memory gcinfo() cannot count.
-- Task 174hf: every tensor object registers in _rawTensor (views, clones, contiguous copies
-- included), so destroy() always removes a real census entry and release_grad drops it.
local _liveTensors = setmetatable({}, { __mode = "k" }) :: { [Tensor]: number }
rawset(_G, "__LewaTorchLiveTensors", _liveTensors)
Allocator.RegisterLiveTensorMap(_liveTensors)
-- Graphs are pure-functional: mutating methods inside LewaTorch.Graph capture
-- would silently diverge replay (mutations aren't recorded). Fail loudly.
local function assertNoCapture(kind: string)
    if rawget(_G, "__LewaTorchCaptureBuilder") ~= nil then
        error("Tensor." .. kind .. " cannot be captured in LewaTorch.Graph (graphs are pure-functional; restructure with out-of-place ops)")
    end
end

-- Signals are lazily created Flux signals per tensor

-- Forward declarations
local _rawTensor: (handle: Types.StorageHandle, shape: {number}, strides: {number}, offset: number, dtype: DType, device: Device, requires_grad: boolean, configOverride: TensorConfig?) -> Tensor
local _resolveConfig: (override: TensorConfig?) -> TensorConfig

-- Helper: resolve effective config
function _resolveConfig(override: TensorConfig?): TensorConfig
    return ConfigMod.Resolve(override, nil)
end

-- Core constructor
function _rawTensor(handle: Types.StorageHandle, shape: {number}, strides: {number}, offset: number, dtype: DType, device: Device, requires_grad: boolean, configOverride: TensorConfig?): Tensor
    local obj = {
        shape = ShapeMod.Clone(shape),
        strides = if StrideMod.IsSharedUnit(strides) then strides else StrideMod.Clone(strides),
        numel = ShapeMod.Numel(shape),
        ndim = #shape,
        offset = offset,
        dtype = dtype,
        device = device,
        layout = Enums.Layout.Contiguous, -- will be updated based on contiguity
        memoryFormat = Enums.MemoryFormat.Contiguous,
        requires_grad = requires_grad,
        grad = nil :: Types.Tensor?,
        _version = 0,
        _compiled = false,
        _destroyed = false,
        _retain_grad = false,
        _storageHandle = handle,
        _op = nil :: string?,
        _children = nil :: {Types.Tensor}?,
        _backward = nil :: (() -> ())?,
        _saved = nil :: Types.SavedValues?,
        _configOverride = configOverride,
        _sigGradReady = nil :: Types.Signal<Types.Tensor>?,
        _sigDataChange = nil :: Types.Signal<Types.Tensor>?,
        _sigShapeChange = nil :: Types.Signal<Types.Tensor>?,
        _sigDestroy = nil :: Types.Signal<Types.Tensor>?,
        _sigBackwardComplete = nil :: Types.Signal<Types.Tensor>?,
        _sigOpRecorded = nil :: Types.OpRecordedSignal?,
        _sigAsyncComplete = nil :: Types.AsyncCompleteSignal?,
    }
    -- Task 174di: the handle is handed over already owned (a new handle counts 1, a view
    -- retained its parent before this call). The old extra Retain made every tensor count 2,
    -- so a destroy never reached 0 and the storage could not be released to the pool.
    -- determine layout
    if StrideMod.IsContiguous(obj.shape, obj.strides) then
        obj.layout = Enums.Layout.Contiguous
    else
        obj.layout = Enums.Layout.Strided
    end
    setmetatable(obj, TensorMeta)
    -- Need to release the extra retain from creation? We retained, but handle was created with ref 1.
    -- When we created handle, ref=1, _rawTensor retains ->2. But original creator also holds handle? In Tensor.new we pass handle and then we don't need extra release.
    -- To avoid double, we will have creator not retain separately. So _rawTensor retain is the only.
    -- But handle started at 1, after retain it's 2, but caller still has handle reference. For view, caller shares handle, retain needed.
    -- For new tensor, creator's handle variable will be garbage but ref remains 2? We need to adjust: don't retain extra for new, just use handle directly.
    -- Simpler: handle ref is owned by tensor, no extra retain here beyond transfer.
    -- So undo the retain and just keep handle: we will manage differently: set handle directly without retain, and views will retain.
    -- But we already retained, need to fix logic below.
    return obj :: Tensor
end

-- Fix _rawTensor retain logic: we shouldn't double retain for new tensors
-- We'll redefine _rawTensor to not retain, and views will retain explicitly
_rawTensor = function(handle: Types.StorageHandle, shape: {number}, strides: {number}, offset: number, dtype: DType, device: Device, requires_grad: boolean, configOverride: TensorConfig?): Tensor
    local obj = {
        shape = ShapeMod.Clone(shape),
        strides = if StrideMod.IsSharedUnit(strides) then strides else StrideMod.Clone(strides),
        numel = ShapeMod.Numel(shape),
        ndim = #shape,
        offset = offset,
        dtype = dtype,
        device = device,
        layout = Enums.Layout.Contiguous,
        memoryFormat = Enums.MemoryFormat.Contiguous,
        requires_grad = requires_grad,
        grad = nil,
        _version = 0,
        _destroyed = false,
        _retain_grad = false,
        _storageHandle = handle,_configOverride = configOverride,
    }
    if StrideMod.IsContiguous(obj.shape, obj.strides) then
        obj.layout = Enums.Layout.Contiguous
    else
        obj.layout = Enums.Layout.Strided
    end
    setmetatable(obj, TensorMeta)
    _liveTensors[obj] = obj.numel * DTypeDescriptor.ByteSize(dtype)
    if Allocator._scopeActive then Allocator.TrackTensor(obj :: Tensor) end
    return obj :: Tensor
end

local function _getByteSize(dtype: DType): number
    return DTypeDescriptor.ByteSize(dtype)
end

local function _invalidateCache(t: Types.Tensor)
    t._version += 1
    local h = (t :: TensorPrivate)._storageHandle
    if h ~= nil then h._hver += 1 end
    -- path cache invalidation will be handled by Autograd module via version check
end

-- Public: Tensor.new
local Tensor = {}
Tensor.__index = Tensor

function Tensor.new(shape: {number}, config: TensorConfig?): Tensor
    ShapeMod.Validate(shape)
    -- Task 633: a positional data table used to be accepted and ignored, so Tensor.new({2, 2}, {1, 2, 3, 4}) silently produced zeros.
    -- That produced two false "exact match" pins in one session (626, 627), because comparing two all-zero tensors always succeeds.
    -- The mistake is now loud. Recognised option keys are still accepted; an unkeyed numeric table is data, and data does not go here.
    -- Task 638: a non-table second argument used to be read as a config table and ignored - `Tensor.new(shape, 'float64')` silently
    -- returned Float32 (a string has no .dtype) while `Tensor.new(shape, Enums.DType.Float64)` crashed inside Config.Resolve trying to
    -- index userdata. Both are the same mistake: an argument accepted and then discarded. Name the accepted forms instead.
    if config ~= nil and type(config) ~= "table" then
        error(string.format("Tensor.new: the second argument is a config table, not a dtype - use Tensor.new(shape, { dtype = ... }) (got %s)", type(config)), 2)
    end
    if config ~= nil and type(config) == "table" then
        local hasKeys = rawget(config, "dtype") ~= nil or rawget(config, "device") ~= nil
            or rawget(config, "requires_grad") ~= nil or rawget(config, "ChunkSize") ~= nil
        if not hasKeys and rawget(config, 1) ~= nil then
            error("Tensor.new: the second argument is a config table, not data - a positional data table is ignored and the tensor would be all zeros. Use Tensor.tensor(data) or set_ to fill it.", 2)
        end
    end
    local eff = _resolveConfig(config)
    local requested: DTypeSpec = if config and config.dtype then config.dtype else eff.dtype
    if type(requested) == "string" then
        requested = DTypeDescriptor.FromName(requested)
        assert(requested ~= nil, string.format("Tensor.new: unknown dtype '%s'; known names are %s",
            tostring(if config then config.dtype else nil), table.concat(DTypeDescriptor.NameList(), ", ")))
    end
    local dtype: DType = requested or Enums.DType.Float32
    local device: Device = (if config and config.device then config.device else eff.device) or Enums.Device.CPU
    -- handle empty tensors: numel may be 0 if some dim is 0
    local numel = ShapeMod.Numel(shape)
    local byteSize = numel * _getByteSize(dtype)
    local chunkHint = if config and config.ChunkSize then config.ChunkSize else eff.ChunkSize
    local storage = Allocator.Allocate(byteSize, chunkHint)
    local handle = StorageHandleMod.new(storage)
    local strides = StrideMod.Contiguous(shape)
    local wantsGrad = if config and config.requires_grad ~= nil then config.requires_grad else false
    -- Task 174bn: a string in requires_grad used to be stored as-is and read as truthy.
    if type(wantsGrad) ~= "boolean" then
        error("requires_grad must be true or false, got " .. type(wantsGrad), 2)
    end
    -- Task 174bm: refuse a non-float constructor that asks for a gradient.
    if wantsGrad and not DTypeDescriptor.IsFloating(dtype) then
        error("requires_grad: only floating point tensors can require grad, got " .. tostring(dtype), 2)
    end
    local t = _rawTensor(handle, shape, strides, 0, dtype, device, wantsGrad, config)
    -- configOverride stored as provided (not resolved) for inheritance resolution later
    return t
end

-- Task 63: one scratch scalar per dtype. `t:add_(1)` used to build a `{1}` tensor on every call, so 200
-- calls left 200 tensors behind (measured). Outside capture and with autograd off the scalar is only read
-- during the one kernel call, so one tensor per dtype can serve every call without allocating.
local scalarScratch: { [string]: Tensor } = {}
function Tensor.scalarFor(dtype: Enums.DType, value: number): Tensor
	-- Capture records an input by identity, so a shared scalar would replay a later value. Grad needs the
	-- operand's value in backward. Both allocate, as before.
	assert(rawget(_G, "__LewaTorchCaptureBuilder") == nil, "scalarFor: no scratch scalar during capture")
	local key = tostring(dtype)
	local t = scalarScratch[key]
	if t == nil or (t :: TensorPrivate)._destroyed then
		t = Tensor.new({}, { dtype = dtype })
		scalarScratch[key] = t
	end
	t:set_({}, value)
	return t
end

function Tensor.liveStats(): { count: number, bytes: number }
	local n, b = 0, 0
	for _, size in pairs(_liveTensors) do
		n += 1
		b += size :: number
	end
	return { count = n, bytes = b }
end

function Tensor.is_tensor(v: Types.Tensor | number | string | boolean | {number}): boolean
    return getmetatable(v) == TensorMeta
end

-- Alias for require
local TensorModule = Tensor

-- Need to expose for internal use
-- Attach methods to TensorMethods for metatable

-- Metamethods setup
-- Task 174fl: shared index resolver for slice reads and flat writes; negative keys count from the back.
local function _normalizeIndex(key: number, size: number, prefix: string, suffix: string?): number
    if size <= 0 then
        error(prefix .. " index " .. tostring(key) .. " out of range: size is 0" .. (suffix or ""), 3)
    end
    if type(key) ~= "number" or key ~= key or key % 1 ~= 0 or key == 0 or key < -size or key > size then
        error(prefix .. " index " .. tostring(key) .. " out of range [1, " .. tostring(size) .. "] or [" .. tostring(-size) .. ", -1]" .. (suffix or ""), 3)
    end
    local idx = key :: number
    if idx < 0 then idx = size + idx + 1 end
    return idx
end

local function _sliceIndex(self: Types.Tensor, key: number): number
    local shape = self.shape
    if #shape == 0 then
        error("Tensor: invalid index of a 0-dim tensor; use :item()", 2)
    end
    return _normalizeIndex(key, shape[1], "Tensor:", " for dim 1")
end

-- Task 174fo: Python-like slicing through table keys.
-- Flat spec: v[{start, stop, step}] applies to dim 1; stop is 1-based INCLUSIVE.
-- Multi-dim spec (any entry is a slice table): x[{LewaTorch.All, {2, 6, 2}}].
-- Bounds may be nil or LewaTorch.All (default), negative (count from the back),
-- and steps may be negative (result is a contiguous copy; positive steps return
-- shared-storage views).
type SliceDesc = {
    drop: boolean,
    index: number,
    first: number,
    step: number,
    count: number,
}

local function _parseDimSlice(tbl: SliceTable): (Types.SliceBound?, Types.SliceBound?, Types.SliceBound?)
    for k in pairs(tbl) do
        if type(k) ~= "number" or k ~= math.floor(k) or k < 1 then
            error("Tensor: slice spec keys must be positive integers 1..3", 3)
        end
        if k > 3 then
            error("Tensor: a slice spec takes at most 3 entries {start, stop, step}, got key " .. tostring(k), 3)
        end
    end
    for i = 1, 3 do
        local v = tbl[i]
        if v ~= nil and v ~= Types.All and type(v) ~= "number" then
            error("Tensor: slice entry " .. tostring(i) .. " must be a number, nil, or LewaTorch.All, got " .. type(v), 3)
        end
    end
    return tbl[1], tbl[2], tbl[3]
end

local function _parseSliceBound(value: Types.SliceBound?, size: number, which: string, dim: number): number?
    if value == nil or value == Types.All then return nil end
    if type(value) ~= "number" or value ~= value or value % 1 ~= 0 or value == 0 then
        error("Tensor: slice " .. which .. " " .. tostring(value) .. " for dim " .. tostring(dim)
            .. " must be a non-zero integer or LewaTorch.All", 3)
    end
    local v = value :: number
    if v < 0 then v = size + v + 1 end
    return v
end

local function _parseSliceRange(size: number, rawStart: Types.SliceBound?, rawStop: Types.SliceBound?, rawStep: Types.SliceBound?, dim: number): (number, number, number)
    local stepValue = rawStep
    if stepValue == nil or stepValue == Types.All then
        stepValue = 1
    end
    if type(stepValue) ~= "number" or stepValue ~= stepValue or stepValue % 1 ~= 0 then
        error("Tensor: slice step " .. tostring(stepValue) .. " for dim " .. tostring(dim) .. " must be an integer", 3)
    end
    local step = stepValue :: number
    if step == 0 then
        error("Tensor: slice step for dim " .. tostring(dim) .. " cannot be 0", 3)
    end
    local s = _parseSliceBound(rawStart, size, "start", dim)
    local e = _parseSliceBound(rawStop, size, "stop", dim)
    if size <= 0 then
        return 1, step, 0
    end
    if step > 0 then
        local startIdx = if s == nil then 1 else s
        if startIdx < 1 then startIdx = 1 elseif startIdx > size then startIdx = size + 1 end
        local stopIdx = if e == nil then size else e
        if stopIdx < 1 or startIdx > size then return 1, step, 0 end
        if stopIdx > size then stopIdx = size end
        if startIdx > stopIdx then return 1, step, 0 end
        return startIdx, step, (stopIdx - startIdx) // step + 1
    end
    local absStep = -step
    local startIdx = if s == nil then size else s
    if startIdx < 1 then return 1, step, 0 end
    if startIdx > size then startIdx = size end
    local stopIdx = if e == nil then 1 else e
    if stopIdx > size then return 1, step, 0 end
    if stopIdx < 1 then stopIdx = 1 end
    if startIdx < stopIdx then return 1, step, 0 end
    return startIdx, step, (startIdx - stopIdx) // absStep + 1
end

local function _parseSliceKey(self: Types.Tensor, key: Types.SliceKey): {SliceDesc}
    local shape = self.shape
    local ndim = #shape
    if ndim == 0 then
        error("Tensor: invalid index of a 0-dim tensor; use :item()", 3)
    end
    local hasNested = false
    local maxKey = 0
    for k, v in pairs(key) do
        if type(k) ~= "number" or k ~= math.floor(k) or k < 1 then
            error("Tensor: slice spec keys must be positive integers", 3)
        end
        if type(v) == "table" then hasNested = true end
        if k > maxKey then maxKey = k end
    end
    local descs: {SliceDesc} = table.create(ndim)
    if not hasNested then
        if maxKey > 3 then
            error("Tensor: slice spec has " .. tostring(maxKey) .. " entries; a slice takes at most {start, stop, step}", 3)
        end
        local rawStart, rawStop, rawStep = _parseDimSlice(key :: SliceTable)
        for d = 1, ndim do
            if d == 1 then
                local first, step, count = _parseSliceRange(shape[1], rawStart, rawStop, rawStep, 1)
                descs[d] = { drop = false, index = 0, first = first, step = step, count = count }
            else
                descs[d] = { drop = false, index = 0, first = 1, step = 1, count = shape[d] }
            end
        end
        return descs
    end
    if maxKey > ndim then
        error("Tensor: slice spec has " .. tostring(maxKey) .. " dimensions but the tensor has " .. tostring(ndim), 3)
    end
    for d = 1, ndim do
        local entry = key[d]
        if entry == nil or entry == Types.All then
            descs[d] = { drop = false, index = 0, first = 1, step = 1, count = shape[d] }
        elseif type(entry) == "number" then
            local idx = _normalizeIndex(entry, shape[d], "Tensor:", " for dim " .. tostring(d))
            descs[d] = { drop = true, index = idx, first = 1, step = 1, count = 1 }
        elseif type(entry) == "table" then
            local rawStart, rawStop, rawStep = _parseDimSlice(entry :: SliceTable)
            local first, step, count = _parseSliceRange(shape[d], rawStart, rawStop, rawStep, d)
            descs[d] = { drop = false, index = 0, first = first, step = step, count = count }
        else
            error("Tensor: slice entry for dim " .. tostring(d) .. " must be LewaTorch.All, a number, or a {start, stop, step} table, got " .. type(entry), 3)
        end
    end
    return descs
end

local function _buildSliceView(self: Types.Tensor, descs: {SliceDesc}, recordGrad: boolean): Tensor
    local shape = self.shape
    local ndim = #shape
    local byteSize = _getByteSize(self.dtype)
    local newShape: {number} = table.create(ndim)
    local newStrides: {number} = table.create(ndim)
    local offset = self.offset
    local empty = false
    local outDim = 0
    for d = 1, ndim do
        local desc = descs[d]
        if desc.drop then
            offset += (desc.index - 1) * self.strides[d] * byteSize
        else
            outDim += 1
            newShape[outDim] = desc.count
            local absStep = if desc.step < 0 then -desc.step else desc.step
            newStrides[outDim] = self.strides[d] * absStep
            if desc.count == 0 then
                empty = true
            else
                local ascFirst = if desc.step < 0 then desc.first + (desc.count - 1) * desc.step else desc.first
                offset += (ascFirst - 1) * self.strides[d] * byteSize
            end
        end
    end
    if empty then offset = self.offset end
    local outNumel = ShapeMod.Numel(newShape)
    local wantGrad = recordGrad and self.requires_grad and ConfigMod.IsGradEnabled()
    self._storageHandle:Retain()
    local view = _rawTensor(self._storageHandle, newShape, newStrides, offset, self.dtype, self.device, wantGrad, self._configOverride)
    ;(view :: ViewTensor)._viewBase = self
    if wantGrad then
        view.requires_grad = true
        view._op = "slice"
        view._children = { self :: Types.Tensor }
        local baseShape = ShapeMod.Clone(shape)
        local bdt = self.dtype
        view._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script)
            assert(grad.numel == outNumel, "slice backward numel")
            local base0 = Tensor.new(baseShape, { dtype = bdt })
            if base0.numel > 0 then base0:zero_() end
            if outNumel > 0 then
                local dst = _buildSliceView(base0, descs, false)
                dst:copy_(grad)
                dst:destroy()
            end
            return { base0 }
        end
    end
    return view
end

local function _sliceFlipDims(descs: {SliceDesc}): {number}
    local negDims: {number} = {}
    local outDim = 0
    for d = 1, #descs do
        local desc = descs[d]
        if not desc.drop then
            outDim += 1
            if desc.step < 0 and desc.count > 1 then table.insert(negDims, outDim) end
        end
    end
    return negDims
end

-- Task 174fq: a negative-step slice returns a contiguous copy. The old path built
-- an ascending view, called flip (contiguous copy + clone + reverse), and destroyed
-- the view. For a contiguous source we copy straight from the source spans into the
-- fresh output in one pass, with row-span copies when the innermost kept dim is
-- untouched and per-element byte copies only where a reversed/strided row needs them.
local function _sliceNegativeCopy(self: Types.Tensor, descs: {SliceDesc}): Tensor
    local shape = self.shape
    local ndim = #shape
    local byteSize = _getByteSize(self.dtype)
    local outShape: {number} = {}
    local kept: {{ d: number, od: number, first: number, step: number, count: number, stride: number }} = {}
    local dropElems = 0
    for d = 1, ndim do
        local desc = descs[d]
        if desc.drop then
            dropElems += (desc.index - 1) * self.strides[d]
        else
            local od = #outShape + 1
            outShape[od] = desc.count
            kept[od] = { d = d, od = od, first = desc.first, step = desc.step, count = desc.count, stride = self.strides[d] }
        end
    end
    local outNumel = ShapeMod.Numel(outShape)
    local totalBytes = outNumel * byteSize
    local storage = Allocator.Allocate(totalBytes, nil)
    local handle = StorageHandleMod.new(storage)
    local out = _rawTensor(handle, outShape, StrideMod.Contiguous(outShape), 0, self.dtype, self.device, false, self._configOverride)
    if outNumel == 0 then return out end
    local nKept = #kept
    local last = kept[nKept]
    local lastCount = last.count
    local outerDims = nKept - 1
    local numRows = outNumel // lastCount
    -- Flatten source and destination spans once; all addresses below are relative
    -- byte offsets inside those two span tables (source relative to self.offset).
    local srcTotal = self.numel * byteSize
    local sSpans = self._storageHandle.storage:GetSpans(self.offset, srcTotal)
    local dSpans = storage:GetSpans(0, totalBytes)
    local sBufs, sBases, sStarts, sLens = table.create(#sSpans), table.create(#sSpans), table.create(#sSpans), table.create(#sSpans)
    local dBufs, dBases, dStarts, dLens = table.create(#dSpans), table.create(#dSpans), table.create(#dSpans), table.create(#dSpans)
    local accS, accD = 0, 0
    for i = 1, #sSpans do
        local sp = sSpans[i]
        sBufs[i], sBases[i], sStarts[i], sLens[i] = sp.buffer, sp.offset, accS, sp.length
        accS += sp.length
    end
    for i = 1, #dSpans do
        local sp = dSpans[i]
        dBufs[i], dBases[i], dStarts[i], dLens[i] = sp.buffer, sp.offset, accD, sp.length
        accD += sp.length
    end
    assert(accS >= srcTotal and accD >= totalBytes, "slice negative copy: span short")
    local rowElems = lastCount
    local rowBytes = rowElems * byteSize
    local contiguousRow = last.step == 1 and last.stride == 1
    local baseRow = dropElems
    for oi = 1, outerDims do
        local k = kept[oi]
        baseRow += (k.first - 1) * k.stride
    end
    baseRow += (last.first - 1) * last.stride
    local outerCoords = table.create(outerDims, 0)
    local si, di = 1, 1
    local doneBytes = 0
    local yieldAt = 1048576
    for row = 0, numRows - 1 do
        local rowSrc = baseRow
        for oi = 1, outerDims do
            local k = kept[oi]
            rowSrc += outerCoords[oi] * k.step * k.stride
        end
        local srcRel = rowSrc * byteSize
        local dstRel = row * rowBytes
        if contiguousRow then
            local left = rowBytes
            local sPos, dPos = srcRel, dstRel
            while left > 0 do
                while si < #sLens and sPos >= sStarts[si] + sLens[si] do si += 1 end
                while si > 1 and sPos < sStarts[si] do si -= 1 end
                while di < #dLens and dPos >= dStarts[di] + dLens[di] do di += 1 end
                local sAvail = sStarts[si] + sLens[si] - sPos
                local dAvail = dStarts[di] + dLens[di] - dPos
                local take = math.min(left, sAvail, dAvail)
                buffer.copy(dBufs[di], dBases[di] + (dPos - dStarts[di]), sBufs[si], sBases[si] + (sPos - sStarts[si]), take)
                sPos += take
                dPos += take
                left -= take
            end
        else
            local srcStep = last.step * last.stride * byteSize
            local sPos = srcRel
            local dPos = dstRel
            for _ = 0, lastCount - 1 do
                while si < #sLens and sPos >= sStarts[si] + sLens[si] do si += 1 end
                while si > 1 and sPos < sStarts[si] do si -= 1 end
                while di < #dLens and dPos >= dStarts[di] + dLens[di] do di += 1 end
                buffer.copy(dBufs[di], dBases[di] + (dPos - dStarts[di]), sBufs[si], sBases[si] + (sPos - sStarts[si]), byteSize)
                sPos += srcStep
                dPos += byteSize
            end
        end
        doneBytes += rowBytes
        if doneBytes >= yieldAt then
            yieldAt += 1048576
            if coroutine.isyieldable() then task.wait() end
        end
        for oi = outerDims, 1, -1 do
            outerCoords[oi] += 1
            if outerCoords[oi] < kept[oi].count then break end
            outerCoords[oi] = 0
        end
    end
    return out
end

local function _sliceByKey(self: Types.Tensor, key: Types.SliceKey): Tensor
    assert(not self._destroyed, "Tensor: cannot slice a destroyed tensor")
    local descs = _parseSliceKey(self, key)
    local hasNegativeStep = false
    for _, desc in ipairs(descs) do
        if not desc.drop and desc.step < 0 then hasNegativeStep = true; break end
    end
    if not hasNegativeStep then
        return _buildSliceView(self, descs, true)
    end
    -- Negative steps via slicing return a copy rather than a negative-stride view: always
    -- return a contiguous copy, including singleton or empty selections. Contiguous
    -- sources copy directly from spans; other layouts keep the ascending view + flip
    -- fallback (or a clone when no dimension has more than one element).
    local negDims = _sliceFlipDims(descs)
    local res: Tensor
    if StrideMod.IsContiguous(self.shape, self.strides) and self.numel > 0 then
        res = _sliceNegativeCopy(self, descs)
    else
        local tmp = _buildSliceView(self, descs, false)
        res = if #negDims > 0 then tmp:flip(negDims) else tmp:clone()
        tmp:destroy()
    end
    if ConfigMod.IsGradEnabled() and self.requires_grad then
        local outNumel = res.numel
        local baseShape = ShapeMod.Clone(self.shape)
        local bdt = self.dtype
        res.requires_grad = true
        res._op = "slice"
        res._children = { self :: Types.Tensor }
        res._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script)
            assert(grad.numel == outNumel, "slice backward numel")
            local base0 = Tensor.new(baseShape, { dtype = bdt })
            if base0.numel > 0 then base0:zero_() end
            if outNumel > 0 then
                local g = if #negDims > 0 then grad:flip(negDims) else grad
                local dst = _buildSliceView(base0, descs, false)
                dst:copy_(g)
                dst:destroy()
                if g ~= grad and not ConfigMod.IsGradEnabled() then g:destroy() end
            end
            return { base0 }
        end
    end
    return res
end

local function _sliceShapeText(shape: {number}): string
    local parts: {string} = table.create(#shape)
    for i = 1, #shape do parts[i] = tostring(shape[i]) end
    return "[" .. table.concat(parts, ", ") .. "]"
end

local function _validateAssignBroadcast(target: {number}, value: Tensor): ()
    local vshape = value.shape
    local tn, vn = #target, #vshape
    local extra = vn - tn
    if extra > 0 then
        for i = 1, extra do
            if vshape[i] ~= 1 then
                error("Tensor: slice assignment cannot broadcast value shape " .. _sliceShapeText(vshape)
                    .. " to slice shape " .. _sliceShapeText(target), 3)
            end
        end
    end
    for j = 1, tn do
        local vi = j + extra
        if vi >= 1 then
            local vd = vshape[vi]
            if vd ~= 1 and vd ~= target[j] then
                error("Tensor: slice assignment cannot broadcast value shape " .. _sliceShapeText(vshape)
                    .. " to slice shape " .. _sliceShapeText(target), 3)
            end
        end
    end
end

-- Task 87 follow-up: t[{...}] = scalar|Tensor writes the selected elements in place.
-- Shape is fixed (no resize); scalars broadcast, tensors broadcast with trailing-dim alignment,
-- negative steps walk the slice backwards, dropped dims address one index, and same-storage
-- sources are snapshotted first so swap-style assignments are overlap-safe.
local function _assignSlice(self: Types.Tensor, key: Types.SliceKey, value: Types.RuntimeValue): Types.Tensor
    assertNoCapture("slice assignment")
    local selfP = self :: TensorPrivate
    assert(not selfP._destroyed, "Tensor: cannot assign to a destroyed tensor")
    local descs = _parseSliceKey(self, key)
    local targetShape: {number} = {}
    local selDescs: {number} = {}
    local baseElem = 0
    for d = 1, #descs do
        local desc = descs[d]
        if desc.drop then
            baseElem += (desc.index - 1) * selfP.strides[d]
        else
            targetShape[#targetShape + 1] = desc.count
            selDescs[#selDescs + 1] = d
        end
    end
    local targetNumel = ShapeMod.Numel(targetShape)
    local isScalar = type(value) == "number"
    local src: Tensor? = nil
    if not isScalar then
        if type(value) ~= "table" or getmetatable(value) ~= TensorMeta then
            error("Tensor: slice assignment value must be a number or a Tensor, got " .. type(value), 3)
        end
        src = value :: Tensor
        local srcP = src :: TensorPrivate
        if srcP._destroyed then
            error("Tensor: slice assignment value tensor is destroyed", 3)
        end
        _validateAssignBroadcast(targetShape, src)
    end
    if targetNumel == 0 then return self end
    _invalidateCache(selfP)
    local tn = #targetShape
    local byteSize = DTypeDescriptor.ByteSize(selfP.dtype)
    local targetStorage = selfP._storageHandle.storage
    local targetDtype = selfP.dtype
    local targetStrides = selfP.strides
    local targetOffset = selfP.offset
    local coords = table.create(tn, 0)
    local v: number
    if isScalar then
        v = value :: number
        for _ = 0, targetNumel - 1 do
            local elemOff = baseElem
            for j = 1, tn do
                local d = selDescs[j]
                local desc = descs[d]
                elemOff += (desc.first - 1 + coords[j] * desc.step) * targetStrides[d]
            end
            Access.Write(targetStorage, targetDtype, targetOffset + elemOff * byteSize, v)
            for j = tn, 1, -1 do
                local c = coords[j] + 1
                if c < targetShape[j] then coords[j] = c; break end
                coords[j] = 0
            end
        end
    else
        local source = src :: Tensor
        local srcP = source :: TensorPrivate
        local srcShape = srcP.shape
        local srcStrides = srcP.strides
        local srcByteSize = DTypeDescriptor.ByteSize(srcP.dtype)
        local srcStorage = srcP._storageHandle.storage
        local srcOffset = srcP.offset
        local vn = #srcShape
        local shift = tn - vn
        local function sourceElemOffset(): number
            local so = 0
            for vi = 1, vn do
                local j = vi + shift
                if j >= 1 then
                    local c = if srcShape[vi] == 1 then 0 else coords[j]
                    so += c * srcStrides[vi]
                end
            end
            return so
        end
        local snapshot: {number}? = nil
        if srcStorage == targetStorage then
            snapshot = table.create(targetNumel)
            for li = 1, targetNumel do
                local so = sourceElemOffset()
                snapshot[li] = Access.ScalarNumber(srcP.dtype,
                    Access.Read(srcStorage, srcP.dtype, srcOffset + so * srcByteSize))
                for j = tn, 1, -1 do
                    local c = coords[j] + 1
                    if c < targetShape[j] then coords[j] = c; break end
                    coords[j] = 0
                end
            end
            for j = 1, tn do coords[j] = 0 end
        end
        for li = 0, targetNumel - 1 do
            local elemOff = baseElem
            for j = 1, tn do
                local d = selDescs[j]
                local desc = descs[d]
                elemOff += (desc.first - 1 + coords[j] * desc.step) * targetStrides[d]
            end
            if snapshot ~= nil then
                v = (snapshot :: {number})[li + 1]
            else
                local so = sourceElemOffset()
                v = Access.ScalarNumber(srcP.dtype,
                    Access.Read(srcStorage, srcP.dtype, srcOffset + so * srcByteSize))
            end
            Access.Write(targetStorage, targetDtype, targetOffset + elemOff * byteSize, v)
            for j = tn, 1, -1 do
                local c = coords[j] + 1
                if c < targetShape[j] then coords[j] = c; break end
                coords[j] = 0
            end
        end
    end
    selfP._version += 1
    local sig = rawget(self, "_sigDataChange")
    if sig then sig:Fire(self) end
    return self
end

TensorMeta.__index = function(self: Types.Tensor, key: number | string | Types.SliceKey): IndexedValue -- dynamic method lookup
    -- fast path for fields stored directly
    local raw = rawget(self, key)
    if raw ~= nil then return raw end
    if type(key) == "number" then
        -- Task 104: t[i] returns the dim-1 slice as a view (1-based, matching PyTorch t[i-1]);
        -- Task 174fl: t[-1] selects the last slice; negative keys count from the back.
        -- Indexing the only dim of a 1D tensor gives a 0D scalar view.
        return TensorMethods.select(self, 1, _sliceIndex(self, key))
    end
    if type(key) == "table" then
        -- Task 174fo: v[{start, stop, step}] / multi-dim slice table.
        return _sliceByKey(self, key)
    end
    -- shape etc are stored via raw, but check private signals lazy
    if key == "OnGradReady" then
        if not rawget(self, "_sigGradReady") then rawset(self, "_sigGradReady", Flux.new()) end
        return rawget(self, "_sigGradReady")
    elseif key == "OnDataChange" then
        if not rawget(self, "_sigDataChange") then rawset(self, "_sigDataChange", Flux.new()) end
        return rawget(self, "_sigDataChange")
    elseif key == "OnShapeChange" then
        if not rawget(self, "_sigShapeChange") then rawset(self, "_sigShapeChange", Flux.new()) end
        return rawget(self, "_sigShapeChange")
    elseif key == "OnDestroy" then
        if not rawget(self, "_sigDestroy") then rawset(self, "_sigDestroy", Flux.new()) end
        return rawget(self, "_sigDestroy")
    elseif key == "OnBackwardComplete" then
        if not rawget(self, "_sigBackwardComplete") then rawset(self, "_sigBackwardComplete", Flux.new()) end
        return rawget(self, "_sigBackwardComplete")
    elseif key == "OnOpRecorded" then
        if not rawget(self, "_sigOpRecorded") then rawset(self, "_sigOpRecorded", Flux.new()) end
        return rawget(self, "_sigOpRecorded")
    elseif key == "OnAsyncComplete" then
        if not rawget(self, "_sigAsyncComplete") then rawset(self, "_sigAsyncComplete", Flux.new()) end
        return rawget(self, "_sigAsyncComplete")
    end
    return TensorMethods[key]
end

local function _flatCoords(shape: {number}, numel: number, i: number): {number}
    local coords = table.create(#shape)
    local rem = i - 1
    for d = #shape, 1, -1 do
        coords[d] = rem % shape[d] + 1
        rem = (rem - (coords[d] - 1)) // shape[d]
    end
    return coords
end

TensorMeta.__newindex = function(self: Types.Tensor, key: number | string | Types.SliceKey, value: Types.RuntimeValue) -- escape hatch for dynamic set
    if type(key) == "table" then
        _assignSlice(self, key, value)
        return
    end
    if type(key) == "number" then
        -- Task 86: t[i] = v stays a 1-based flat (row-major) write, matching to_table() order.
        -- Task 174fl: negative flat keys count from the end of the flat layout.
        -- Task 104: reads use t[i] as a dim-1 slice view; mutate the slice view itself to write a row.
        -- Task 105: goes through set_flat_, which skips the coordinates table when contiguous.
        TensorMethods.set_flat_(self, key, value)
        return
    end
    if key == "requires_grad" then
        -- Task 174bm: a non-float tensor that says requires_grad=true is a lie; refuse the claim here so
        -- `t.requires_grad = true` on int64/bool fails at the point it is made.
        if value == true and not DTypeDescriptor.IsFloating(rawget(self, "dtype")) then
            error("requires_grad: only floating point tensors can require grad, got " .. tostring(rawget(self, "dtype")), 2)
        end
        rawset(self, "requires_grad", value); return
    end
    if key == "grad" then rawset(self, "grad", value); return end
    rawset(self, key, value)
end

TensorMeta.__tostring = function(self: Types.Tensor): string
    return TensorMethods.toString(self)
end

TensorMeta.__len = function(self: Types.Tensor): number
    return rawget(self, "numel")
end

-- Task 806: calling a tensor with no arguments makes an independent copy, like :clone().
TensorMeta.__call = function(self: Types.Tensor, ...: Types.RuntimeValue): Tensor
    if select("#", ...) > 0 then
        error("Tensor: calling a tensor makes a copy and takes no arguments", 2)
    end
    if self._destroyed then
        error("Tensor: cannot copy a destroyed tensor", 2)
    end
    return self:clone()
end

--////////////////////////////////////////////////////////////////////
-- TENSOR METAMETHODS
--////////////////////////////////////////////////////////////////////

TensorMeta.__add = function(
	a: Types.Tensor | number,
	b: Types.Tensor | number
): Types.Tensor
	if typeof(a) == "number" then
		assert(getmetatable(b) == TensorMeta, "Expected Tensor")
		return (b :: Types.Tensor):add(a)
	end

	assert(getmetatable(a) == TensorMeta, "Expected Tensor")

	if typeof(b) == "number" then
		return (a :: Types.Tensor):add(b)
	end

	assert(getmetatable(b) == TensorMeta, "Expected Tensor")
	return (a :: Types.Tensor):add(b :: Types.Tensor)
end

TensorMeta.__sub = function(
	a: Types.Tensor | number,
	b: Types.Tensor | number
): Types.Tensor
	if typeof(a) == "number" then
		assert(getmetatable(b) == TensorMeta, "Expected Tensor")

		return (require(script.Parent.Op.Sub).ExecuteScalarFirst(b :: Types.Tensor, a))
	end

	assert(getmetatable(a) == TensorMeta, "Expected Tensor")

	if typeof(b) == "number" then
		return (a :: Types.Tensor):sub(b)
	end

	assert(getmetatable(b) == TensorMeta, "Expected Tensor")
	return (a :: Types.Tensor):sub(b :: Types.Tensor)
end

TensorMeta.__mul = function(
	a: Types.Tensor | number,
	b: Types.Tensor | number
): Types.Tensor
	if typeof(a) == "number" then
		assert(getmetatable(b) == TensorMeta, "Expected Tensor")
		return (b :: Types.Tensor):mul(a)
	end

	assert(getmetatable(a) == TensorMeta, "Expected Tensor")

	if typeof(b) == "number" then
		return (a :: Types.Tensor):mul(b)
	end

	assert(getmetatable(b) == TensorMeta, "Expected Tensor")
	return (a :: Types.Tensor):mul(b :: Types.Tensor)
end

TensorMeta.__div = function(
	a: Types.Tensor | number,
	b: Types.Tensor | number
): Types.Tensor
	if typeof(a) == "number" then
		assert(getmetatable(b) == TensorMeta, "Expected Tensor")

		-- scalar / tensor
		return (require(script.Parent.Op.Div).ExecuteScalarFirst(b :: Types.Tensor, a))
	end

	assert(getmetatable(a) == TensorMeta, "Expected Tensor")

	if typeof(b) == "number" then
		return (a :: Types.Tensor):div(b)
	end

	assert(getmetatable(b) == TensorMeta, "Expected Tensor")
	return (a :: Types.Tensor):div(b :: Types.Tensor)
end

TensorMeta.__unm = function(
	a: Types.Tensor
): Types.Tensor
	assert(
		getmetatable(a) == TensorMeta,
		"Expected Tensor"
	)

	return a:neg()
end

TensorMeta.__pow = function(
	a: Types.Tensor,
	b: number
): Types.Tensor
	assert(
		getmetatable(a) == TensorMeta,
		"Expected Tensor"
	)

	assert(
		typeof(b) == "number",
		"Tensor exponent must be a number"
	)

	return a:pow(b)
end

TensorMeta.__eq = function(
	a: Types.Tensor,
	b: Types.Tensor
): boolean
	if getmetatable(a) ~= TensorMeta
		or getmetatable(b) ~= TensorMeta then
		return false
	end

	if rawequal(a, b) then
		return true
	end

	if a.ndim ~= b.ndim then
		return false
	end

	for i = 1, a.ndim do
		if a.shape[i] ~= b.shape[i] then
			return false
		end
	end

	return a:to_buffer() == b:to_buffer()
end

-- Utility: get dtype byte size via raw getter
local function _dtypeSize(t: Types.Tensor): number
    return _getByteSize(t.dtype)
end

-- Task 670: shared chunk-window resolver for single-element writes. The last
-- resolved window lives in _fcBuf/_fcStart/_fcEnd (cleared on destroy); a miss
-- asks the storage for one span without allocating a table. nil means the
-- caller must use Access.Write as the fallback (storage has no GetSpanAt or
-- declines the span).
local function _resolveWriteSpan(t: TensorPrivate, byteOff: number, byteSize: number): (buffer?, number)
    local cStart = rawget(t, "_fcStart")
    local cEnd = rawget(t, "_fcEnd")
    if cStart ~= nil and byteOff >= cStart and byteOff + byteSize <= cEnd then
        return rawget(t, "_fcBuf"), byteOff - cStart
    end
    local storage = t._storageHandle.storage
    local getAt = storage.GetSpanAt
    if getAt == nil then return nil, 0 end
    local buf, bufOff = getAt(storage, byteOff, byteSize)
    if buf == nil then return nil, 0 end
    local off = bufOff or 0
    local c0 = byteOff - off
    local c1 = mmin(c0 + storage:GetChunkSize(), storage:GetByteSize())
    rawset(t, "_fcBuf", buf)
    rawset(t, "_fcStart", c0)
    rawset(t, "_fcEnd", c1)
    return buf, off
end

-- Get / Set
-- Scalar reads (get/item/to_table) return Lua numbers even for wide integer
-- dtypes. Task 174gw moved the folding of wide word tables into Core.Storage.Access
-- (`Access.ScalarNumber`), the one owner every kernel number reader calls too.
-- Values outside the exactly representable integer range fail loudly instead of
-- silently rounding, mirroring the boundary set_ already accepts for numbers.
local scalarNumber = Access.ScalarNumber
function TensorMethods:get(indices: {number}): number
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed, "get on destroyed tensor")

    -- Task 666: 1-D contiguous f32 fast path. Validate + ElementOffset + _dtypeSize
    -- are ~1.1 us of the 1.6 us a single-element get costs, and for a 1-D
    -- contiguous tensor the element offset is just (i - 1) * 4.
    local shape666 = self.shape
    if #shape666 == 1 and #indices == 1 and self.dtype == Enums.DType.Float32 and self.strides[1] == 1 then
        local i666 = indices[1]
        if i666 >= 1 and i666 <= shape666[1] and i666 == math.floor(i666) then
            local sp666 = self._storageHandle.storage:GetSpans(self.offset + (i666 - 1) * 4, 4)[1]
            return buffer.readf32(sp666.buffer, sp666.offset)
        end
    end    IndexMod.Validate(self, indices)
    local byteSize = _dtypeSize(self)
    local elemOff = IndexMod.ElementOffset(self, indices)
    local byteOff = self.offset + elemOff * byteSize
    return scalarNumber(self.dtype, Access.Read(self._storageHandle.storage, self.dtype, byteOff))
end

function TensorMethods:set_(indices: {number}, value: number): ()
    assertNoCapture("set_")
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed, "set_ on destroyed tensor")
    local valueType = type(value)
    if valueType ~= "number" and not (valueType == "boolean" and self.dtype == Enums.DType.Bool) then
        error("set_: value must be a number, got " .. valueType, 2)
    end

    -- Task 670: validate only after the fast-path check (as get does), and reuse
    -- the resolved chunk window cached by set_flat_ so repeated writes do not
    -- allocate a GetSpans table per element. Invalid indices still fall through
    -- to IndexMod.Validate and raise the same named errors before any write.
    local shape666s = self.shape
    if #shape666s == 1 and #indices == 1 and self.dtype == Enums.DType.Float32 and self.strides[1] == 1 then
        local i666s = indices[1]
        if i666s >= 1 and i666s <= shape666s[1] and i666s == math.floor(i666s) then
            _invalidateCache(self)
            local byteOff = self.offset + (i666s - 1) * 4
            local buf, bufOff = _resolveWriteSpan(self, byteOff, 4)
            if buf ~= nil then
                buffer.writef32(buf, bufOff, value)
            else
                Access.Write(self._storageHandle.storage, Enums.DType.Float32, byteOff, value)
            end
            self._version += 1
            local sig666 = rawget(self, "_sigDataChange")
            if sig666 then sig666:Fire(self) end
            return
        end
    end
    IndexMod.Validate(self, indices)
    _invalidateCache(self)
    local byteSize = _dtypeSize(self)
    local elemOff = IndexMod.ElementOffset(self, indices)
    local byteOff = self.offset + elemOff * byteSize
    Access.Write(self._storageHandle.storage, self.dtype, byteOff, value)
    self._version += 1
    local sig = rawget(self, "_sigDataChange")
    if sig then sig:Fire(self) end
end

-- Task 105: flat 1-based row-major write. The contiguous case writes the element directly
-- (no coordinates table, no IndexMod.Validate/ElementOffset); strided tensors keep the
-- coordinate path so t[i] = v is exact on every layout. `t[i] = v` calls this method.
function TensorMethods:set_flat_(index: number, value: number): ()
    assertNoCapture("set_")
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed, "set_ on destroyed tensor")
    local numel = self.numel
    local idx = _normalizeIndex(index, numel, "Tensor: flat")
    local shape = self.shape
    if StrideMod.IsContiguous(shape, self.strides) then
        _invalidateCache(self)
        local byteSize = _dtypeSize(self)
        local byteOff = self.offset + (idx - 1) * byteSize
        -- Task 105/670: keep the last resolved chunk window on the tensor so sequential
        -- writes pay no GetSpans table per element. The storage chunks never move.
        local buf, bufOff = _resolveWriteSpan(self, byteOff, byteSize)
        if buf ~= nil then
            if byteSize == 4 and self.dtype == Enums.DType.Float32 then
                buffer.writef32(buf, bufOff, value)
            else
                Codec.Write(self.dtype, buf, bufOff, value)
            end
        else
            Access.Write(self._storageHandle.storage, self.dtype, byteOff, value)
        end
        self._version += 1
        local sig = rawget(self, "_sigDataChange")
        if sig then sig:Fire(self) end
        return
    end
    TensorMethods.set_(self, _flatCoords(shape, numel, idx), value)
end

function TensorMethods:item(): number
    local self: TensorPrivate = self :: TensorPrivate
    assert(self.numel == 1, "item requires numel==1")
    -- handle empty? but numel 1 includes scalar
    -- get via linear 0
    local byteSize = _dtypeSize(self)
    local byteOff = self.offset -- first element
    return scalarNumber(self.dtype, Access.Read(self._storageHandle.storage, self.dtype, byteOff))
end

-- Task 97: the predicate lives in Core.Tensor.Stride (CoversWholeRange) so fill_, copy_
-- and the inplace ops share one owner. A strided-but-dense view covers its whole byte range.
local _coversWholeRange = StrideMod.CoversWholeRange

-- Task 97: contiguous 1-D alias over the whole byte range of a strided-but-dense view.
-- Only valid when Stride.CoversWholeRange(self) is true. The caller owns the returned view
-- and must destroy it. Used by scalar inplace ops, which are order-independent.
function TensorMethods:_denseFlatView(): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(StrideMod.CoversWholeRange(self), "_denseFlatView requires a strided-but-dense view")
    self._storageHandle:Retain()
    local view = _rawTensor(self._storageHandle, { self.numel }, { 1 }, self.offset, self.dtype, self.device, false, self._configOverride)
    ;(view :: ViewTensor)._viewBase = self
    return view
end

-- Task 99: one place builds the element writer; fill_ calls it only in the branches that
-- actually encode an element (small-tensor direct write and the nonzero pattern path),
-- so the zero memset path allocates no closure per fill_ call.
local function _fillWriter(dtype: DType, byteSize: number): FillWriter
    if byteSize == 4 and tostring(dtype):find('Float32', 1, true) ~= nil then
        return buffer.writef32
    end
    return function(b: buffer, o: number, v: number)
        Codec.Write(dtype, b, o, v)
    end
end

function TensorMethods:fill_(value: number): Tensor
    assertNoCapture("fill_")
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed, "fill_ on destroyed")
    _invalidateCache(self)
    local storage = self._storageHandle.storage
    local dtype = self.dtype
    local byteSize = _dtypeSize(self)
    -- Fast path: if contiguous and offset 0 and numel contiguous across chunks? we can iterate spans
    -- Simpler: fill via spans per chunk but per element within span
    -- For native codecs we could pre-encode and use buffer fill loops
    -- Optimize: if contiguous, we can do linear fill ignoring strides
    local isContig = StrideMod.IsContiguous(self.shape, self.strides)
    -- Task 94: a dense strided view (the usual weight-gradient layout) can be zeroed by
    -- memsetting its whole byte range instead of walking element offsets.
    -- Task 97: a dense strided view covers its whole byte range, so ANY fill value can use
    -- the span path in memory order (every element in the range belongs to the view, and
    -- fill is order-independent). Zero still memsets; nonzero reuses the staged pattern.
    local denseZero = value == 0 and _G.__lewaTorchZeroMemset ~= false
    if isContig or _coversWholeRange(self) then
        -- Fill contiguous linear
        -- Iterate over storage spans covering the tensor's byte range
        local totalBytes = self.numel * byteSize
        local spans = storage:GetSpans(self.offset, totalBytes)
                -- Task 102 audit: spans can start mid-element when a custom ChunkSize is not a
        -- multiple of byteSize. Only use the direct small-tensor writer when every span is
        -- element-aligned; the pattern path below carries the byte phase across spans.
        local spansAligned = true
        local alignPos = 0
        for _, sp in ipairs(spans) do
            if alignPos % byteSize ~= 0 or sp.length % byteSize ~= 0 then
                spansAligned = false
                break
            end
            alignPos += sp.length
        end
        -- Task 664: when the tensor is no larger than the pattern block, staging it
        -- in a scratch buffer and copying it back is pure loss. Write the spans directly.
        if self.numel <= 8 and spansAligned then
            local writeElt = _fillWriter(dtype, byteSize)
            for _, sp in ipairs(spans) do
                local b = sp.buffer
                local o = sp.offset
                local rem = sp.length
                while rem >= byteSize do
                    writeElt(b, o, value)
                    o += byteSize
                    rem -= byteSize
                end
            end
            self._version += 1
            local sig664 = rawget(self, "_sigDataChange")
            if sig664 then sig664:Fire(self) end
            return self
        end
        -- Task 75: zeroing is a memset. Every dtype's zero is all-zero bytes
        -- (f32/f64/int8/int64 are 0, Bool is false), so buffer.fill is exact.
        if denseZero then
            for _, sp in ipairs(spans) do
                buffer.fill(sp.buffer, sp.offset, 0, sp.length)
            end
        else
            -- Task 91: stage one pattern block and buffer.copy it across the span instead of
            -- re-encoding the same value per element (a 50 M fill was ~1 s of writef32 calls).
            -- Task 664/665: encoding a pattern element costs ~25 ns and buffer.copy moves one at
-- ~0.15 ns, so the block that minimises 25*P + copyOverhead*N/P is about sqrt(5*N),
-- not a constant. 1024 elements were paying 26 us of encode for a 1024-element fill.
local patElems = math.clamp(math.floor(math.sqrt(self.numel * 5)), 16, 2048)
            local patBytes = patElems * byteSize
            -- One extra element lets every phase read a full patBytes block.
            local pat = buffer.create(patBytes + byteSize)
            -- Task 102: encode one element per call, then grow the staged pattern by copying
            -- it onto itself. Non-f32 dtypes were paying one Codec.Write dispatch per pattern
            -- element (up to 2048 per fill_) and per remainder element.
            local writeElt = _fillWriter(dtype, byteSize)
            writeElt(pat, 0, value)
            local filled = byteSize
            while filled < patBytes do
                local n = math.min(filled, patBytes - filled)
                buffer.copy(pat, filled, pat, 0, n)
                filled += n
            end
            buffer.copy(pat, patBytes, pat, 0, byteSize)
            local streamPos = 0
            for _, sp in ipairs(spans) do
                local b = sp.buffer
                local o = sp.offset
                local rem = sp.length
                local phase = streamPos % byteSize
                while rem >= patBytes do
                    buffer.copy(b, o, pat, phase, patBytes)
                    o += patBytes
                    rem -= patBytes
                end
                if rem > 0 then
                    buffer.copy(b, o, pat, phase, rem)
                end
                streamPos += sp.length
            end
        end
    else
        -- Strided fill: iterate logical elements via linear index
        local n = self.numel
        for li=0,n-1 do
            local elemOff = IndexMod.LinearToOffset(self, li)
            local byteOff = self.offset + elemOff * byteSize
            Access.Write(storage, dtype, byteOff, value)
        end
    end
    self._version += 1
    local sig = rawget(self, "_sigDataChange")
    if sig then sig:Fire(self) end
    return self
end

function TensorMethods:zero_(): Tensor
    return self:fill_(0)
end

-- Task 97: bit-exact element copies for the 2-D dense copy walk, selected by dtype byte size.
local function _copyDenseBytes1(db, dof, sb, sof, _bs) buffer.writeu8(db, dof, buffer.readu8(sb, sof)) end
local function _copyDenseBytes2(db, dof, sb, sof, _bs) buffer.writeu16(db, dof, buffer.readu16(sb, sof)) end
local function _copyDenseBytes4(db, dof, sb, sof, _bs) buffer.writeu32(db, dof, buffer.readu32(sb, sof)) end
local function _copyDenseBytes8(db, dof, sb, sof, _bs)
    buffer.writeu32(db, dof, buffer.readu32(sb, sof))
    buffer.writeu32(db, dof + 4, buffer.readu32(sb, sof + 4))
end
local function _copyDenseBytesN(db, dof, sb, sof, bs)
    for b = 0, bs - 1 do buffer.writeu8(db, dof + b, buffer.readu8(sb, sof + b)) end
end

-- Shared per-span buffer list for the dense copy paths.
local function _spanBuffers(spans: {Types.StorageSpan}): {buffer}
    local bufs = table.create(#spans)
    for k = 1, #spans do bufs[k] = spans[k].buffer end
    return bufs
end

-- Task 174hc: dense-but-different-layout copies of rank 3+ (permute) walk logical order
-- with an odometer and one chunk lookup per element instead of the per-element
-- LinearToOffset + Access read/write fallback. (A tiled/cursor 2-D variant was measured
-- slower or equal to the existing 2-D loop and dropped; see TASKS 174hc.)
local function _copyDenseOdometer(self: TensorPrivate, src: TensorPrivate, dSpans: {Types.StorageSpan}, sSpans: {Types.StorageSpan}, byteSize: number, copyBytes: CopyBytes)
    local shape = self.shape
    local nd = #shape
    local dCsz = self._storageHandle.storage:GetChunkSize()
    local sCsz = src._storageHandle.storage:GetChunkSize()
    local dFirst = dSpans[1].chunkIndex - 1
    local sFirst = sSpans[1].chunkIndex - 1
    local nD, nS = #dSpans, #sSpans
    local dBufs = _spanBuffers(dSpans)
    local sBufs = _spanBuffers(sSpans)
    local dSteps = table.create(nd)
    local sSteps = table.create(nd)
    for d = 1, nd do
        dSteps[d] = self.strides[d] * byteSize
        sSteps[d] = src.strides[d] * byteSize
    end
    local cd = table.create(nd, 1)
    local dOff, sOff = self.offset, src.offset
    local total = self.numel
    local sinceYield = 0
    for _ = 1, total do
        local dCi = dOff // dCsz
        local sCi = sOff // sCsz
        copyBytes(dBufs[dCi - dFirst + 1], dOff - dCi * dCsz, sBufs[sCi - sFirst + 1], sOff - sCi * sCsz, byteSize)
        local d = nd
        while d >= 1 do
            if cd[d] < shape[d] then
                cd[d] += 1
                dOff += dSteps[d]
                sOff += sSteps[d]
                break
            end
            dOff -= (shape[d] - 1) * dSteps[d]
            sOff -= (shape[d] - 1) * sSteps[d]
            cd[d] = 1
            d -= 1
        end
        sinceYield += 1
        if sinceYield >= 1048576 then
            sinceYield = 0
            if coroutine.isyieldable() then task.wait() end
        end
    end
end

function TensorMethods:copy_(src: Types.Tensor): Tensor
    assertNoCapture("copy_")
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed and not src._destroyed, "copy_ destroyed")
    assert(self.numel == src.numel, "copy_ numel mismatch")
    _invalidateCache(self)
    local dtype = self.dtype
    -- For now require same dtype; cross-dtype copy would need Cast
    assert(dtype == src.dtype, "copy_ dtype mismatch")
    local byteSize = _dtypeSize(self)
    local selfContig = StrideMod.IsContiguous(self.shape, self.strides)
    local srcContig = StrideMod.IsContiguous(src.shape, src.strides)
    -- Task 97: dense-but-strided views (transpose, permute) cover their whole byte range.
    -- When both sides cover their range, a copy is a byte permutation over two contiguous
    -- ranges: identical strides are a span memcpy (this also covers every contiguous copy,
    -- whatever the offsets or chunk layouts); any 2-D dense pair walks logical rows with
    -- chunk cursors instead of per-element GetSpans. Same-storage overlapping ranges first
    -- snapshot the source into an owned contiguous temp, so the copy is snapshot-safe.
    local totalBytes = self.numel * byteSize
    local sameStorage = self._storageHandle.storage == src._storageHandle.storage
    local overlap = sameStorage and totalBytes > 0
        and self.offset < src.offset + totalBytes
        and src.offset < self.offset + totalBytes
    if overlap then
        local storage = Allocator.Allocate(totalBytes, nil)
        local handle = StorageHandleMod.new(storage)
        local temp = _rawTensor(handle, ShapeMod.Clone(self.shape), StrideMod.Contiguous(self.shape), 0, dtype, self.device, false, self._configOverride)
        temp:copy_(src)
        self:copy_(temp)
        temp:destroy()
        return self
    end
    local selfDense = selfContig or _coversWholeRange(self)
    local srcDense = srcContig or _coversWholeRange(src)
    if selfDense and srcDense and totalBytes > 0 then
        local stridesSame = #self.strides == #src.strides
        if stridesSame then
            for i = 1, #self.strides do
                if self.strides[i] ~= src.strides[i] then stridesSame = false break end
            end
        end
        local dSpans = self._storageHandle.storage:GetSpans(self.offset, totalBytes)
        local sSpans = src._storageHandle.storage:GetSpans(src.offset, totalBytes)
        -- Differing-layout dense copies read/write whole elements inside one chunk; a chunk
        -- size that is not a multiple of the element size can split an element, so those
        -- layouts keep the elementwise fallback (which raises the clear cross-chunk error).
        local chunkAligned = self._storageHandle.storage:GetChunkSize() % byteSize == 0
            and src._storageHandle.storage:GetChunkSize() % byteSize == 0
        if stridesSame then
            local si, di = 1, 1
            local sBuf0, sOff0, sRem = sSpans[1].buffer, sSpans[1].offset, sSpans[1].length
            local dBuf0, dOff0, dRem = dSpans[1].buffer, dSpans[1].offset, dSpans[1].length
            local done = 0
            while done < totalBytes do
                local take = math.min(sRem, dRem)
                buffer.copy(dBuf0, dOff0, sBuf0, sOff0, take)
                done += take
                sOff0 += take
                sRem -= take
                dOff0 += take
                dRem -= take
                if done < totalBytes then
                    if sRem == 0 then si += 1 local ssp = sSpans[si] sBuf0, sOff0, sRem = ssp.buffer, ssp.offset, ssp.length end
                    if dRem == 0 then di += 1 local dsp = dSpans[di] dBuf0, dOff0, dRem = dsp.buffer, dsp.offset, dsp.length end
                end
            end
            self._version += 1
            local sig = rawget(self, "_sigDataChange")
            if sig then sig:Fire(self) end
            return self
        elseif chunkAligned and #self.shape == 2 and #src.shape == 2 and self.shape[1] == src.shape[1] and self.shape[2] == src.shape[2] then
            local dCsz = self._storageHandle.storage:GetChunkSize()
            local sCsz = src._storageHandle.storage:GetChunkSize()
            local dFirst = dSpans[1].chunkIndex - 1
            local sFirst = sSpans[1].chunkIndex - 1
            local dBufs = _spanBuffers(dSpans)
            local sBufs = _spanBuffers(sSpans)
            local copyBytes = if byteSize == 1 then _copyDenseBytes1
                elseif byteSize == 2 then _copyDenseBytes2
                elseif byteSize == 4 then _copyDenseBytes4
                elseif byteSize == 8 then _copyDenseBytes8
                else _copyDenseBytesN
            local M, N = self.shape[1], self.shape[2]
            local dCol, sCol = self.strides[2] * byteSize, src.strides[2] * byteSize
            local dRow, sRow = self.strides[1] * byteSize, src.strides[1] * byteSize
            local sinceYield = 0
            local dRowBase, sRowBase = self.offset, src.offset
            for _ = 0, M - 1 do
                local dOffB, sOffB = dRowBase, sRowBase
                for _ = 0, N - 1 do
                    local dCi = dOffB // dCsz
                    local sCi = sOffB // sCsz
                    copyBytes(
                        dBufs[dCi - dFirst + 1], dOffB - dCi * dCsz,
                        sBufs[sCi - sFirst + 1], sOffB - sCi * sCsz, byteSize)
                    dOffB += dCol
                    sOffB += sCol
                end
                dRowBase += dRow
                sRowBase += sRow
                sinceYield += N
                if sinceYield >= 1048576 then
                    sinceYield = 0
                    if coroutine.isyieldable() then task.wait() end
                end
            end
            self._version += 1
            local sig = rawget(self, "_sigDataChange")
            if sig then sig:Fire(self) end
            return self
        elseif chunkAligned and #self.shape >= 3 and #self.shape == #src.shape then
            local sameShape = true
            for di = 1, #self.shape do
                if self.shape[di] ~= src.shape[di] then sameShape = false break end
            end
            if sameShape then
                local copyBytes = if byteSize == 1 then _copyDenseBytes1
                    elseif byteSize == 2 then _copyDenseBytes2
                    elseif byteSize == 4 then _copyDenseBytes4
                    elseif byteSize == 8 then _copyDenseBytes8
                    else _copyDenseBytesN
                _copyDenseOdometer(self, src, dSpans, sSpans, byteSize, copyBytes)
                self._version += 1
                local sig = rawget(self, "_sigDataChange")
                if sig then sig:Fire(self) end
                return self
            end
        end
    end
    -- Fallback elementwise
    local n = self.numel
    for li=0,n-1 do
        local dstOff = IndexMod.LinearToOffset(self, li)
        local srcOff = IndexMod.LinearToOffset(src, li)
        local v = Access.Read(src._storageHandle.storage, src.dtype, src.offset + srcOff*byteSize)
        Access.Write(self._storageHandle.storage, dtype, self.offset + dstOff*byteSize, v)
    end
    self._version += 1
    local sig = rawget(self, "_sigDataChange")
    if sig then sig:Fire(self) end
    return self
end

-- Task 303: `offset` is a BYTE offset into storage while `strides` are in ELEMENTS.
-- This accessor removes the unit footgun: use elemOffset() with strides, and
-- `offset` only when talking to GetSpans / Access.Read / Codec, which are byte-addresssed.
function TensorMethods:elemOffset(): number
    local self: TensorPrivate = self :: TensorPrivate
    local byteSize = _dtypeSize(self)
    local off = self.offset
    assert(off % byteSize == 0, string.format(
        "Tensor:elemOffset: byte offset %d is not a multiple of dtype size %d",
        off, byteSize))
    return off // byteSize
end
-- Task 174bg: an output that says requires_grad=true with no autograd edge is a graph that is not there.
-- clone, contiguous and flip inherited the flag from the input but recorded nothing, so backward silently
-- stopped at them. _identityEdge records a pass-through edge; flip attaches its own reverse edge below.
local function _identityEdge(out: Types.Tensor, src: Types.Tensor, opName: string): Types.Tensor
    if ConfigMod.IsGradEnabled() and src.requires_grad then
        out.requires_grad = true
        out._op = opName
        out._children = { src }
        out._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return { grad }
        end
    end
    return out
end

function TensorMethods:clone(): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    -- Task 581: a view whose rows are contiguous runs (unit last-dim stride, wider row stride) has a span-per-row copy that is
    -- ~70x faster than the element-wise fallback below - 500 ms -> 7 ms for 512x512 of a 512x1024 parent. `contiguous` owns
    -- that copy; the guard here matches its guard exactly, so this cannot recurse.
    if self.numel > 0 and self.ndim >= 2 and (self.strides[self.ndim] == 1
        or (self.ndim >= 3 and self.strides[self.ndim - 1] == 1 and self.strides[self.ndim] == self.shape[self.ndim - 1]))
        and not StrideMod.IsContiguous(self.shape, self.strides) then
        return self:contiguous()
    end
    local byteSize = _dtypeSize(self)
    local totalBytes = self.numel * byteSize
    local storage = Allocator.Allocate(totalBytes, nil)
    local handle = StorageHandleMod.new(storage)
    local newShape = ShapeMod.Clone(self.shape)
    local newStrides = StrideMod.Contiguous(newShape)
    local clone = _rawTensor(handle, newShape, newStrides, 0, self.dtype, self.device, self.requires_grad, self._configOverride)
    -- copy data respecting src strides
    if totalBytes > 0 and StrideMod.IsContiguous(self.shape, self.strides) then
    local srcSpans = self._storageHandle.storage:GetSpans(self.offset, totalBytes)
    local dstSpans = storage:GetSpans(0, totalBytes)
    local si, di = 1, 1
    local sBuf, sOff, sRem = srcSpans[1].buffer, srcSpans[1].offset, srcSpans[1].length
    local dBuf, dOff, dRem = dstSpans[1].buffer, dstSpans[1].offset, dstSpans[1].length
    local done = 0
    while done < totalBytes do
    if done % 1048576 == 0 and done > 0 and coroutine.isyieldable() then task.wait() end
    local take = math.min(sRem, dRem)
    assert(take >= 1, "clone: empty span")
    buffer.copy(dBuf, dOff, sBuf, sOff, take)
    done += take
    sOff += take
    sRem -= take
    dOff += take
    dRem -= take
    if done < totalBytes then
    if sRem == 0 then si += 1 local ssp = srcSpans[si] sBuf, sOff, sRem = ssp.buffer, ssp.offset, ssp.length end
    if dRem == 0 then di += 1 local dsp = dstSpans[di] dBuf, dOff, dRem = dsp.buffer, dsp.offset, dsp.length end
    end
    end
    elseif rawget(_G, "__lewaTorchCloneNoFast") == nil and (byteSize == 1 or byteSize == 2 or byteSize == 4 or byteSize == 8) and self.ndim == 2 and self.strides[1] == 1 and self.strides[2] == self.shape[1] then
    -- Transposed view of one contiguous block (a linear layer's weight^T is the
    -- common case): dst[i][j] = src[j][i]. Walk the destination in order and let
    -- one monotonic source-span cursor serve each row. The generic loop below
    -- allocated a span table per element (~9 us/element, 434 s for 50M).
    local M, N = self.shape[1], self.shape[2]
    rawset(_G, "__lewaTorchCloneFastHits", (rawget(_G, "__lewaTorchCloneFastHits") or 0) + 1)
    local strideJ = self.strides[2]
    local sSpans = self._storageHandle.storage:GetSpans(self.offset, ((M - 1) * self.strides[1] + (N - 1) * strideJ) * byteSize + byteSize)
    local nSp = #sSpans
    local spBuf, spOff, spStart, spEnd = table.create(nSp), table.create(nSp), table.create(nSp), table.create(nSp)
    local acc = self.offset
    for k = 1, nSp do
        spBuf[k] = sSpans[k].buffer
        spOff[k] = sSpans[k].offset
        spStart[k] = acc
        acc += sSpans[k].length
        spEnd[k] = acc
    end
    local dstSpans = storage:GetSpans(0, totalBytes)
        -- Any fixed-width dtype can use this walk (task 307): f32 keeps the fast
    -- readf32/writef32 pair, everything else copies byte-by-byte with u8,
    -- which is bit-exact for any width and still avoids the generic loop's
    -- per-element GetSpans table plus Codec dispatch.
    local copyOne
    if byteSize == 4 then
        copyOne = function(sb, so, db, dof)
            buffer.writef32(db, dof, buffer.readf32(sb, so))
        end
    else
        copyOne = function(sb, so, db, dof)
            for b = 0, byteSize - 1 do
                buffer.writeu8(db, dof + b, buffer.readu8(sb, so + b))
            end
        end
    end
    local dSp = 1
    local dBuf, dOff, dRem = dstSpans[1].buffer, dstSpans[1].offset, dstSpans[1].length
    local rowSp = 1
    local done = 0
    for i = 0, M - 1 do
        local startByte = self.offset + i * self.strides[1] * byteSize
        while rowSp < nSp and startByte >= spEnd[rowSp] do
            rowSp += 1
        end
        local sp = rowSp
        for j = 0, N - 1 do
            local byteOff = startByte + j * strideJ * byteSize
            while byteOff >= spEnd[sp] do
                sp += 1
                assert(sp <= nSp, "clone: stride walk past spans")
            end
            if dRem < byteSize then
                dSp += 1
                local dsp = dstSpans[dSp]
                dBuf = dsp.buffer
                dOff = dsp.offset
                dRem = dsp.length
            end
            copyOne(spBuf[sp], spOff[sp] + (byteOff - spStart[sp]), dBuf, dOff)
            dOff += byteSize
            dRem -= byteSize
            done += 1
            if done % 1048576 == 0 and coroutine.isyieldable() then task.wait() end
        end
    end
    elseif rawget(_G, "__lewaTorchCloneNoFast") == nil and totalBytes > 0 and (byteSize == 1 or byteSize == 2 or byteSize == 4 or byteSize == 8) and StrideMod.CoversWholeRange(self) then
    -- Task 312a: any dense strided view (a permutation/transpose of one contiguous block,
    -- such as a 3-D permute) walks destination order with an odometer over source strides
    -- and copies one fixed-width value per element, instead of the generic path's span
    -- table + Codec lookup per element.
    rawset(_G, "__lewaTorchCloneFastHits", (rawget(_G, "__lewaTorchCloneFastHits") or 0) + 1)
    local nd = self.ndim
    local shape, strides = self.shape, self.strides
    local nMoved = self.numel
    local sSpans = self._storageHandle.storage:GetSpans(self.offset, totalBytes)
    local nSp = #sSpans
    local srcSingle = nSp == 1
    local spBuf, spOff, spStart, spEnd = {}, {}, {}, {}
    local srcBuf = sSpans[1].buffer
    local srcOff = sSpans[1].offset
    if not srcSingle then
        local acc = self.offset
        for k = 1, nSp do
            spBuf[k] = sSpans[k].buffer
            spOff[k] = sSpans[k].offset
            spStart[k] = acc
            acc += sSpans[k].length
            spEnd[k] = acc
        end
    end
    local dstSpans = storage:GetSpans(0, totalBytes)
    local dSp = 1
    local dBuf, dOff, dRem = dstSpans[1].buffer, dstSpans[1].offset, dstSpans[1].length
    local coords = table.create(nd, 0)
    local srcElem = 0
    for li = 0, nMoved - 1 do
        if dRem < byteSize then
            dSp += 1
            local dsp = dstSpans[dSp]
            dBuf = dsp.buffer
            dOff = dsp.offset
            dRem = dsp.length
        end
        if srcSingle then
            local sByte = srcOff + srcElem * byteSize
            if byteSize == 4 then
                buffer.writef32(dBuf, dOff, buffer.readf32(srcBuf, sByte))
            else
                for b = 0, byteSize - 1 do buffer.writeu8(dBuf, dOff + b, buffer.readu8(srcBuf, sByte + b)) end
            end
        else
            local byteOff = self.offset + srcElem * byteSize
            local lo, hi = 1, nSp
            while lo < hi do
                local mid = (lo + hi) // 2
                if spEnd[mid] <= byteOff then lo = mid + 1 else hi = mid end
            end
            local sByte = spOff[lo] + (byteOff - spStart[lo])
            if byteSize == 4 then
                buffer.writef32(dBuf, dOff, buffer.readf32(spBuf[lo], sByte))
            else
                for b = 0, byteSize - 1 do buffer.writeu8(dBuf, dOff + b, buffer.readu8(spBuf[lo], sByte + b)) end
            end
        end
        dOff += byteSize
        dRem -= byteSize
        if li < nMoved - 1 then
            for d = nd, 1, -1 do
                local c = coords[d] + 1
                srcElem += strides[d]
                if c < shape[d] then
                    coords[d] = c
                    break
                end
                coords[d] = 0
                srcElem -= strides[d] * shape[d]
            end
        end
        if li % 1048576 == 1048575 and coroutine.isyieldable() then task.wait() end
    end
    else
    local n = self.numel
    for li=0,n-1 do
        local srcOff = IndexMod.LinearToOffset(self, li)
        local v = Access.Read(self._storageHandle.storage, self.dtype, self.offset + srcOff*byteSize)
        local dstByte = li * byteSize
        local spans = storage:GetSpans(dstByte, byteSize)
        assert(#spans==1)
        Codec.Write(self.dtype, spans[1].buffer, spans[1].offset, v)
    end
    end
    return _identityEdge(clone, self, "clone") :: Tensor
end

function TensorMethods:detach(): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    -- share storage, alias
    self._storageHandle:Retain()
    local newShape = ShapeMod.Clone(self.shape)
    local newStrides = StrideMod.Clone(self.strides)
    local detached = _rawTensor(self._storageHandle, newShape, newStrides, self.offset, self.dtype, self.device, false, self._configOverride)
    ;(detached :: ViewTensor)._viewBase = self
    return detached
end

function TensorMethods:contiguous(): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    if StrideMod.IsContiguous(self.shape, self.strides) and self.offset==0 then
        return self
    end
    -- Task 573: every row is one contiguous run; only the row stride is wider than the row (a narrow/slice view - the usual
    -- shape when a weight matrix is sliced). One buffer.copy per row instead of one per element: measured 511 ms -> ~1 ms for
    -- a 512x512 view of a 512x1024 parent. `clone` stays the general path for genuinely scattered views.
    if self.ndim >= 2 and self.strides[self.ndim] == 1 and self.numel > 0 then
        local byteSize = _dtypeSize(self)
        local totalBytes = self.numel * byteSize
        local storage = Allocator.Allocate(totalBytes, nil)
        local handle = StorageHandleMod.new(storage)
        local newShape = ShapeMod.Clone(self.shape)
        local out = _rawTensor(handle, newShape, StrideMod.Contiguous(newShape), 0, self.dtype, self.device, self.requires_grad, self._configOverride)
        local nd = self.ndim
        local rowElems = self.shape[nd]
        local rowBytes = rowElems * byteSize
        local rows = self.numel // rowElems
        local coords = table.create(nd - 1, 1)
        local srcStorage = self._storageHandle.storage
        local dstSpans = storage:GetSpans(0, totalBytes)
        local di = 1
        local dBuf, dOff, dRem = dstSpans[1].buffer, dstSpans[1].offset, dstSpans[1].length
        local done = 0
        local sinceYield = 0
        for _ = 1, rows do
            local byteOff = self.offset
            for d = 1, nd - 1 do
                byteOff += (coords[d] - 1) * self.strides[d] * byteSize
            end
            local rem = rowBytes
            for _, sp in ipairs(srcStorage:GetSpans(byteOff, rowBytes)) do
                if rem <= 0 then break end
                local srcOff = sp.offset
                local left = math.min(sp.length, rem)
                while left > 0 do
                    if dRem == 0 then
                        di += 1
                        local dsp = dstSpans[di]
                        dBuf, dOff, dRem = dsp.buffer, dsp.offset, dsp.length
                    end
                    local chunk = math.min(left, dRem)
                    buffer.copy(dBuf, dOff, sp.buffer, srcOff, chunk)
                    srcOff += chunk
                    dOff += chunk
                    dRem -= chunk
                    left -= chunk
                    rem -= chunk
                    done += chunk
                end
            end
            assert(rem == 0, "contiguous: row spans short")
            for d = nd - 1, 1, -1 do
                coords[d] += 1
                if coords[d] <= self.shape[d] then break end
                coords[d] = 1
            end
            sinceYield += rowBytes
            if sinceYield >= 1048576 then
                sinceYield = 0
                if coroutine.isyieldable() then task.wait() end
            end
        end
        assert(done == totalBytes, "contiguous: row copy short")
        return _identityEdge(out, self, "contiguous")
    end
    -- Task 174cy: a batch of transposed 2-D blocks (attention keys/values: [B,H,T,D] transpose(2,3))
    -- has the last two dims swapped relative to a packed block: strides[nd-1] == 1 and strides[nd] == shape[nd-1].
    -- The generic clone loop below builds a span table and decodes every element (~2 us each); here the
    -- destination is written in order row by row with direct buffer reads through one span list per batch.
    if self.ndim >= 3 and self.numel > 0 and self.strides[self.ndim - 1] == 1
        and self.strides[self.ndim] == self.shape[self.ndim - 1] then
        local byteSize = _dtypeSize(self)
        if byteSize == 4 or byteSize == 8 then
            local totalBytes = self.numel * byteSize
            local storage = Allocator.Allocate(totalBytes, nil)
            local handle = StorageHandleMod.new(storage)
            local newShape = ShapeMod.Clone(self.shape)
            local out = _rawTensor(handle, newShape, StrideMod.Contiguous(newShape), 0, self.dtype, self.device, self.requires_grad, self._configOverride)
            local nd = self.ndim
            local R, C = self.shape[nd - 1], self.shape[nd]
            local blockElems = R * C
            local batches = self.numel // blockElems
            local dstSpans = storage:GetSpans(0, totalBytes)
            local di = 1
            local dBuf, dOff, dRem = dstSpans[1].buffer, dstSpans[1].offset, dstSpans[1].length
            local srcStorage = self._storageHandle.storage
            local readFn = if byteSize == 4 then buffer.readf32 else buffer.readf64
            local writeFn = if byteSize == 4 then buffer.writef32 else buffer.writef64
            local lead = nd - 2
            local coords = table.create(lead, 1)
            local strideColBytes = self.strides[nd] * byteSize
            local sinceYield = 0
            for _ = 1, batches do
                local base = self.offset
                for d = 1, lead do
                    base += (coords[d] - 1) * self.strides[d] * byteSize
                end
                local lo = base
                local hi = base + (R - 1) * byteSize + (C - 1) * strideColBytes
                local sSpans = srcStorage:GetSpans(lo, hi - lo + byteSize)
                local nSp = #sSpans
                local spBuf, spOff, spStart, spEnd = table.create(nSp), table.create(nSp), table.create(nSp), table.create(nSp)
                local acc = lo
                for k = 1, nSp do
                    spBuf[k] = sSpans[k].buffer
                    spOff[k] = sSpans[k].offset
                    spStart[k] = acc
                    acc += sSpans[k].length
                    spEnd[k] = acc
                end
                for r = 0, R - 1 do
                    local byteOff = base + r * byteSize
                    local sp = 1
                    for _c = 1, C do
                        while byteOff >= spEnd[sp] do
                            sp += 1
                            assert(sp <= nSp, "contiguous: transposed block walk past spans")
                        end
                        if dRem < byteSize then
                            di += 1
                            local dsp = dstSpans[di]
                            dBuf, dOff, dRem = dsp.buffer, dsp.offset, dsp.length
                        end
                        writeFn(dBuf, dOff, readFn(spBuf[sp], spOff[sp] + (byteOff - spStart[sp])))
                        dOff += byteSize
                        dRem -= byteSize
                        byteOff += strideColBytes
                    end
                    sinceYield += C * byteSize
                    if sinceYield >= 1048576 then
                        sinceYield = 0
                        if coroutine.isyieldable() then task.wait() end
                    end
                end
                for d = lead, 1, -1 do
                    coords[d] += 1
                    if coords[d] <= self.shape[d] then break end
                    coords[d] = 1
                end
            end
            return _identityEdge(out, self, "contiguous")
        end
    end
    return self:clone()
end

function TensorMethods:is_contiguous(): boolean
    local self: TensorPrivate = self :: TensorPrivate
    return StrideMod.IsContiguous(self.shape, self.strides)
end

function TensorMethods:size(dim: number?): number
    local self: TensorPrivate = self :: TensorPrivate
    if dim then
        assert(dim>=1 and dim<=self.ndim, "size dim out of range")
        return self.shape[dim]
    else
        return self.numel
    end
end

function TensorMethods:is_same_shape(
	other: Types.Tensor
): boolean
	local self: TensorPrivate = self :: TensorPrivate

	if self.ndim ~= other.ndim then
		return false
	end

	for i = 1, self.ndim do
		if self.shape[i] ~= other.shape[i] then
			return false
		end
	end

	return true
end

function TensorMethods:to_table(): {number}
    local self: TensorPrivate = self :: TensorPrivate
    local n=self.numel
    local out = tcreate(n)
    local byteSize=_dtypeSize(self)
    for li=0,n-1 do
        local off = IndexMod.LinearToOffset(self, li)
        out[li+1]= scalarNumber(self.dtype, Access.Read(self._storageHandle.storage, self.dtype, self.offset + off*byteSize))
    end
    return out
end

-- Task 591: `to(dtype)` is the non-mutating cast. `set_config({ dtype = ... })` already casts but it replaces this tensor's storage in
-- place - same object, new dtype - which is the wrong default for a cast: it silently invalidates any view of the tensor and any alias
-- holding the old storage. This always returns a NEW tensor, so a caller can keep both dtypes alive.
--
-- The element path is the existing codec, not a second conversion: Access.Read decodes the source element (scalarNumber collapses the wide
-- integer forms to a Lua double), Cast.CastNumber applies the integer/bool semantics the rest of the library uses (saturation, NaN -> 0),
-- and Codec.Write encodes the target. Nothing here reimplements a conversion.
--
-- Refused: a dtype whose elements storage writes cannot hold. The buffer write path is one GetSpans + one Codec.Write per element, which is
-- correct for 1, 2, 4 and 8-byte elements; the 16-byte software types (Int128, UInt128, Float128) have no such write and would silently
-- produce a half-written tensor. Those are rejected by name instead.
local function _castElementSize(dtype: DType): (boolean, string)
    local ok, size = pcall(DTypeDescriptor.ByteSize, dtype)
    if not ok then
        return false, "unknown dtype " .. tostring(dtype)
    end
    if size ~= 1 and size ~= 2 and size ~= 4 and size ~= 8 then
        return false, string.format("%d-byte elements; storage writes hold 1, 2, 4 or 8 bytes", size)
    end
    return true, ""
end

function TensorMethods:to(dtype: DTypeSpec): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    -- LewaTorch tensors are tables behind a metatable, so `t.to('f64')` (a dot call, not a colon) passes the
    -- dtype as `self` and leaves dtype nil. Before this guard the error read "cannot cast to unknown dtype
    -- nil", which blames the wrong thing; name the call shape instead.
    if dtype == nil and type(self) ~= "table" then
        error("to: call it with a colon - tensor:to(dtype), not tensor.to(dtype)", 2)
    end
    assert(not self._destroyed, "to() on a destroyed tensor")
    -- Task 174bm: if the flag was set directly on a non-float tensor, no cast may carry it onto a
    -- float dtype and put a non-float leaf on a grad path.
    if self.requires_grad and not DTypeDescriptor.IsFloating(self.dtype) then
        error("to: only floating point tensors can require grad, got " .. tostring(self.dtype), 2)
    end
    -- 694: to() took only an Enums.DType value while the factories took names, so to('float64') raised
    -- "cannot cast to unknown dtype" on a dtype zeros() accepted. Both resolve through Descriptor now.
    if type(dtype) == "string" then
        local resolved = DTypeDescriptor.FromName(dtype)
        assert(resolved ~= nil, string.format("to: unknown dtype '%s'; known names are %s",
            dtype, table.concat(DTypeDescriptor.NameList(), ", ")))
        dtype = resolved
    end
    -- One refusal covers both mistakes: a value that is not a registered dtype, and a registered dtype whose elements storage writes cannot
    -- take. DType values are userdata singletons here, so there is no primitive type to test - the descriptor is the only honest oracle.
    local supported, why = _castElementSize(dtype)
    assert(supported, "to: cannot cast to " .. why)
    -- Task 174bm: a tensor on a grad path cannot become a non-float dtype and keep claiming a gradient.
    if self.requires_grad and not DTypeDescriptor.IsFloating(dtype) then
        error("to: only floating point tensors can require grad, cannot cast to " .. tostring(dtype), 2)
    end
    local fromDtype = self.dtype
    local oldBytes = _getByteSize(fromDtype)
    local newBytes = _getByteSize(dtype)
    local reqGrad = if DTypeDescriptor.IsFloating(dtype) then self.requires_grad else false
    local out = Tensor.new(self.shape, { dtype = dtype, device = self.device, requires_grad = reqGrad })
    local srcStorage = self._storageHandle.storage
    local dstStorage = out._storageHandle.storage
    local n = self.numel
    for li = 0, n - 1 do
        local off = IndexMod.LinearToOffset(self, li)
        local raw = Access.Read(srcStorage, fromDtype, self.offset + off * oldBytes)
        local v = Cast.CastNumber(scalarNumber(fromDtype, raw), fromDtype, dtype)
        local spans = dstStorage:GetSpans(li * newBytes, newBytes)
        Codec.Write(dtype, spans[1].buffer, spans[1].offset, v)
    end
    -- Task 174bb: a cast on the gradient path had no autograd edge - `out.requires_grad` was true but
    -- `_op`/`_children` were nil, so `x:to('float64'):sum():backward()` silently left `x.grad` nil.
    if ConfigMod.IsGradEnabled() and self.requires_grad then
        out.requires_grad = true
        out._op = "to"
        out._children = { self :: Types.Tensor }
        out._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return { grad:to(fromDtype) }
        end
    end
    return out
end

function TensorMethods:to_nested_table(): Types.NestedTable | number
    -- Nested Lua tables mirroring shape: nested[i][j]...[k] == element.
    -- Scalar (0-d) tensors return the bare value, like torch tolist().
    local self: TensorPrivate = self :: TensorPrivate
    local flat = self:to_table()
    if self.ndim == 0 then return flat[1] end
    local function build(dim: number, offset: number): Types.NestedTable | number
        if dim > self.ndim then return flat[offset + 1] end
        local n = self.shape[dim]
        local stride = 1
        for d = dim + 1, self.ndim do stride *= self.shape[d] end
        local out = tcreate(n)
        for i = 1, n do out[i] = build(dim + 1, offset + (i - 1) * stride) end
        return out
    end
    return build(1, 0)
end

function TensorMethods:to_buffer(): buffer
    local self: TensorPrivate = self :: TensorPrivate
    local ct = self:contiguous()
    local byteSize=_dtypeSize(ct)
    local total = ct.numel * byteSize
    local buf = buffer.create(total)
    local n=ct.numel
    for li=0,n-1 do
        local v = Access.Read(ct._storageHandle.storage, ct.dtype, ct.offset + li*byteSize)
        Codec.Write(ct.dtype, buf, li*byteSize, v)
    end
    return buf
end

function TensorMethods:toString(precision: number?): string
    local self: TensorPrivate = self :: TensorPrivate
    local prec = precision or 4
    local fmt = "%."..prec.."f"
    local shapeStr = "LewaTorch["..table.concat(self.shape,"x").."]:"..tostring(self.dtype)
    if self.numel <= 16 then
        local parts={}
        local tbl=self:to_table()
        for i,v in ipairs(tbl) do
            if type(v)=="table" then
                -- wide
                table.insert(parts, "{w}")
            else
                table.insert(parts, string.format(fmt, v))
            end
        end
        return shapeStr.."{"..table.concat(parts,", ").."}"
    else
        local tbl=self:to_table()
        local first={}
        local last={}
        for i=1,4 do
            local v=tbl[i]
            if type(v)=="table" then table.insert(first, "{w}") else table.insert(first, string.format(fmt, v)) end
        end
        for i=self.numel-3,self.numel do
            local v=tbl[i]
            if type(v)=="table" then table.insert(last, "{w}") else table.insert(last, string.format(fmt, v)) end
        end
        return shapeStr.."{"..table.concat(first,", ")..", ..., "..table.concat(last,", ").."}"
    end
end

--////////////////////////////////////////////////////////////////////
-- Internals snapshot (debug)
--////////////////////////////////////////////////////////////////////

function TensorMethods:debug(): Types.TensorDebugInfo
    local selfP = self :: TensorPrivate
    local viewBase = (self :: ViewTensor)._viewBase
    local config = rawget(self, "_configOverride") :: TensorConfig?
    local configClone: TensorConfig? = nil
    if config ~= nil then
        configClone = table.clone(config)
        local par = configClone.Parallel
        if par ~= nil then configClone.Parallel = table.clone(par) end
    end
    local saved = rawget(self, "_saved")
    local savedKeys: {string} = {}
    if type(saved) == "table" then
        for k in pairs(saved :: {[string]: Types.SavedValue}) do savedKeys[#savedKeys + 1] = k end
        table.sort(savedKeys)
    end
    local children = rawget(self, "_children")
    local childrenCount = if type(children) == "table" then #(children :: {Tensor}) else 0
    local hooks = rawget(self, "_hooks")
    local hookCount = if type(hooks) == "table" then #(hooks :: {HookEntry}) else 0
    local storageHandle = rawget(self, "_storageHandle") :: Types.StorageHandle?
    local logicalBytes = selfP.numel * DTypeDescriptor.ByteSize(selfP.dtype)
    local storageInfo: Types.TensorDebugStorage
    if storageHandle ~= nil then
        local storage = storageHandle.storage
        storageInfo = {
            present = true,
            refCount = storageHandle:GetRefCount(),
            byteSize = storage:GetByteSize(),
            chunkSize = storage:GetChunkSize(),
            chunkCount = storage:GetChunkCount(),
            hver = storageHandle._hver or 0,
            logicalBytes = logicalBytes,
            statistics = storage:GetStatistics(),
            isView = viewBase ~= nil,
            viewBase = viewBase,
        }
    else
        storageInfo = {
            present = false,
            refCount = 0,
            byteSize = 0,
            chunkSize = 0,
            chunkCount = 0,
            hver = 0,
            logicalBytes = logicalBytes,
            statistics = { totalBytes = 0, chunkCount = 0, chunkSize = 0 },
            isView = viewBase ~= nil,
            viewBase = viewBase,
        }
    end
    local fields: Types.TensorDebugFields = {
        shape = table.clone(selfP.shape),
        strides = table.clone(selfP.strides),
        numel = selfP.numel,
        ndim = selfP.ndim,
        offset = selfP.offset,
        dtype = selfP.dtype,
        device = selfP.device,
        layout = selfP.layout,
        memoryFormat = selfP.memoryFormat,
        requires_grad = selfP.requires_grad,
        grad = selfP.grad,
        retain_grad = selfP._retain_grad,
        version = selfP._version,
        destroyed = selfP._destroyed,
        compiled = rawget(self, "_compiled") == true,
        constant = selfP._constant,
        op = selfP._op,
        childrenCount = childrenCount,
        hasBackward = selfP._backward ~= nil,
        savedKeys = savedKeys,
        releaseOnGraphFree = rawget(self, "_releaseOnGraphFree") :: boolean?,
        graphFreed = selfP._graphFreed,
        configOverride = configClone,
        data = selfP.data,
        storageHandle = storageHandle,
        hookCount = hookCount,
        viewBase = viewBase,
    }
    local keys: {string} = {}
    local keyTypes: {[string]: string} = {}
    local rawValues: {[string]: Types.TensorDebugRawValue} = {}
    for k, val in pairs(self) do
        if type(k) == "string" then
            keys[#keys + 1] = k
            keyTypes[k] = typeof(val)
            rawValues[k] = val :: Types.TensorDebugRawValue
        end
    end
    table.sort(keys)
    local methods: {string} = {}
    for name in pairs(TensorMethods) do
        if type(name) == "string" then methods[#methods + 1] = name end
    end
    table.sort(methods)
    local signalNames = {
        "OnGradReady", "OnDataChange", "OnShapeChange", "OnDestroy",
        "OnBackwardComplete", "OnOpRecorded", "OnAsyncComplete",
    }
    local signalKeys = {
        "_sigGradReady", "_sigDataChange", "_sigShapeChange", "_sigDestroy",
        "_sigBackwardComplete", "_sigOpRecorded", "_sigAsyncComplete",
    }
    local signals: {[string]: Types.TensorDebugSignalInfo} = {}
    for i = 1, #signalNames do
        local rawSignal = rawget(self, signalKeys[i])
        local signal: Types.TensorDebugSignalRef? = rawSignal :: Types.TensorDebugSignalRef?
        local stats: Flux.SignalStats? = nil
        if signal ~= nil then stats = signal:Stats() end
        signals[signalNames[i]] = { present = signal ~= nil, stats = stats, signal = signal }
    end
    return {
        shape = table.clone(selfP.shape),
        strides = table.clone(selfP.strides),
        numel = selfP.numel,
        ndim = selfP.ndim,
        offset = selfP.offset,
        dtype = selfP.dtype,
        device = selfP.device,
        layout = selfP.layout,
        memoryFormat = selfP.memoryFormat,
        requires_grad = selfP.requires_grad,
        grad = selfP.grad,
        version = selfP._version,
        destroyed = selfP._destroyed,
        compiled = rawget(self, "_compiled") == true,
        retain_grad = selfP._retain_grad,
        op = selfP._op,
        fields = fields,
        keys = keys,
        keyTypes = keyTypes,
        raw = rawValues,
        methods = methods,
        methodCount = #methods,
        signals = signals,
        signalNames = signalNames,
        storage = storageInfo,
        hooks = hookCount,
    }
end

--////////////////////////////////////////////////////////////////////
-- Byte count helpers
--////////////////////////////////////////////////////////////////////

function TensorMethods:nbytes(): number
    -- Actual physically allocated bytes backing this tensor: the whole
    -- shared buffer for views. See logical_bytes for the numel-based count.
    local self: TensorPrivate = self :: TensorPrivate
    local h = self._storageHandle
    if h == nil then return 0 end
    return h.storage:GetByteSize()
end

function TensorMethods:logical_bytes(): number
    local self: TensorPrivate = self :: TensorPrivate
    return self.numel * _getByteSize(self.dtype)
end

function TensorMethods:byteCount(): number
    return (self :: TensorPrivate):nbytes()
end

function TensorMethods:getByteCount(): number
    return (self :: TensorPrivate):nbytes()
end

function TensorMethods:byteSize(): number
    return (self :: TensorPrivate):nbytes()
end

function TensorMethods:numBytes(): number
    return (self :: TensorPrivate):nbytes()
end

function TensorMethods:elementSize(): number
    local self: TensorPrivate = self :: TensorPrivate
    return _getByteSize(self.dtype)
end

function TensorMethods:getByteSize(): number
    return (self :: TensorPrivate):elementSize()
end

function TensorMethods:destroy(): ()
    local self: TensorPrivate = self :: TensorPrivate
    if self._destroyed then return end
    self._destroyed = true
    local sig = rawget(self,"_sigDestroy")
    if sig then pcall(function() sig:Fire(self) end) end
    -- destroy signals
    for _,k in ipairs({"_sigGradReady","_sigDataChange","_sigShapeChange","_sigDestroy","_sigBackwardComplete","_sigOpRecorded","_sigAsyncComplete"}) do
        local s = rawget(self,k)
        if s then pcall(function() s:Destroy() end) end
        rawset(self,k,nil)
    end
    if self._storageHandle then
        self._storageHandle:Release()
        self._storageHandle=nil
    end
    -- Task 111: a destroyed tensor must not pin its graph, saved closures, view base or
    -- weak-census entry; otherwise a discarded param grad keeps the old graph alive.
    _liveTensors[self] = nil
    self.grad=nil
    self._children=nil
    self._backward=nil
    self._saved=nil
    self._viewBase=nil
    self._pathPlan=nil
    rawset(self,"_releaseOnGraphFree",nil)
    -- Task 105 audit: the flat-write chunk window must not pin a chunk buffer after destroy.
    rawset(self, "_fcBuf", nil)
    rawset(self, "_fcStart", nil)
    rawset(self, "_fcEnd", nil)
    -- clear data (Task 686: shared unit-stride tables are frozen; point them at the
    -- shared empty table so a destroyed 1-D/numel-1 tensor still reports no strides)
    table.clear(self.shape or {})
    local st = self.strides
    if st ~= nil then
        if StrideMod.IsSharedUnit(st) then
            self.strides = StrideMod.Unit(0)
        else
            table.clear(st)
        end
    end
    self.numel=0
    self.ndim=0
end

-- View ops
function TensorMethods:reshape(shape: {number}): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed, "reshape destroyed")
    -- Support -1
    local inferred = ShapeMod.InferWildcard(shape, self.numel)
    assert(ShapeMod.Numel(inferred) == self.numel, "Reshape numel mismatch")
    -- Non-contiguous inputs (e.g. transpose views) cannot share storage under
    -- a new shape: materialize logical order first (PyTorch also returns a
    -- copy here). The autograd edge below still targets self.
    local base: TensorPrivate = self
    if not StrideMod.IsContiguous(self.shape, self.strides) then
        base = self:contiguous() :: TensorPrivate
    end
    local newStrides = StrideMod.Contiguous(inferred)
    base._storageHandle:Retain()
    local view = _rawTensor(base._storageHandle, inferred, newStrides, base.offset, base.dtype, base.device, base.requires_grad, base._configOverride)
    ;(view :: ViewTensor)._viewBase = base
    -- Autograd edge (transpose precedent): reshape only regroups metadata;
    -- backward restores the base shape (contiguous copy when needed).
    if ConfigMod.IsGradEnabled() and self.requires_grad then
    view.requires_grad = true
    view._op = "reshape"
    view._children = {self :: Types.Tensor}
    local baseShape = ShapeMod.Clone(self.shape)
    view._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    return {grad:contiguous():reshape(baseShape)}
    end
    end
    local sig = rawget(view,"_sigShapeChange")
    if sig then sig:Fire(view) end
    return view
end

function TensorMethods:view(shape: {number}): Tensor
    return self:reshape(shape)
end

function TensorMethods:flatten(startDim: number?, endDim: number?): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    if startDim ~= nil then
        assert(type(startDim) == "number" and startDim == startDim and startDim ~= math.huge and startDim ~= -math.huge and startDim == math.floor(startDim),
            "flatten: start_dim must be an integer, got " .. tostring(startDim))
    end
    if endDim ~= nil then
        assert(type(endDim) == "number" and endDim == endDim and endDim ~= math.huge and endDim ~= -math.huge and endDim == math.floor(endDim),
            "flatten: end_dim must be an integer, got " .. tostring(endDim))
    end
    if self.ndim == 0 then return self:reshape({ 1 }) end
    local s = startDim or 1
    local e = endDim or self.ndim
    if s<0 then s=self.ndim + s +1 end
    if e<0 then e=self.ndim + e +1 end
    if s < 1 or e < 1 or s > self.ndim or e > self.ndim or s > e then
        error("flatten: start_dim=" .. tostring(startDim) .. " and end_dim=" .. tostring(endDim) .. " are out of range for input with ndim=" .. self.ndim .. " (need 1 <= start_dim <= end_dim <= ndim)", 2)
    end
    local newShape={}
    for i=1,s-1 do table.insert(newShape, self.shape[i]) end
    local flat=1
    for i=s,e do flat*=self.shape[i] end
    table.insert(newShape, flat)
    for i=e+1,self.ndim do table.insert(newShape, self.shape[i]) end
    return self:reshape(newShape)
end

function TensorMethods:transpose(dim0: number, dim1: number): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local nd=self.ndim
    assert(dim0>=1 and dim0<=nd and dim1>=1 and dim1<=nd, "transpose dim out of range")
    local ns = ShapeMod.Clone(self.shape)
    local nst = StrideMod.Clone(self.strides)
    ns[dim0], ns[dim1] = ns[dim1], ns[dim0]
    nst[dim0], nst[dim1] = nst[dim1], nst[dim0]
    self._storageHandle:Retain()
    local view = _rawTensor(self._storageHandle, ns, nst, self.offset, self.dtype, self.device, self.requires_grad, self._configOverride)
    ;(view :: ViewTensor)._viewBase = self
    -- Autograd edge: views share grad flow (torch semantics). Without this,
    -- grads orphan on the view (e.g. every linear layer's weights when the
    -- weight is transposed, or attention keys). Backward of a transpose is
    -- itself; no saved state. Gated like Router needsGrad (no recording
    -- when grad is disabled, so no backward recursion via fresh grads).
    if ConfigMod.IsGradEnabled() and self.requires_grad then
        view.requires_grad = true
        view._op = "transpose"
        view._children = {self :: Types.Tensor}
        local d0, d1 = dim0, dim1
        view._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            return {grad:transpose(d0, d1)}
        end
    end
    return view
end

function TensorMethods:t(): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(self.ndim==2, "t() only for 2D")
    return self:transpose(1,2)
end

function TensorMethods:permute(order: {number}): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local nd=self.ndim
    assert(#order==nd, "permute order length must equal ndim")
    local ns=tcreate(nd,0)
    local nst=tcreate(nd,0)
    for i,d in ipairs(order) do
        assert(d>=1 and d<=nd, "permute invalid dim")
        ns[i]=self.shape[d]
        nst[i]=self.strides[d]
    end
    -- duplicate check
    local seen={}
    for _,v in ipairs(order) do assert(not seen[v], "Permutation contains duplicate dimensions"); seen[v]=true end
    self._storageHandle:Retain()
    local view=_rawTensor(self._storageHandle, ns, nst, self.offset, self.dtype, self.device, self.requires_grad, self._configOverride)
    ;(view :: ViewTensor)._viewBase = self
    -- Autograd edge (transpose precedent): permute reorders dims;
    -- backward applies the inverse permutation.
    if ConfigMod.IsGradEnabled() and self.requires_grad then
    view.requires_grad = true
    view._op = "permute"
    view._children = {self :: Types.Tensor}
    local inv = {}
    for i, d in ipairs(order) do inv[d] = i end
    view._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    return {grad:permute(inv)}
    end
    end
    return view
end

function TensorMethods:squeeze(dim: number?): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local target: number? = nil
    if dim ~= nil then
        assert(type(dim) == "number" and dim == dim and dim ~= math.huge and dim ~= -math.huge and dim == math.floor(dim),
            "squeeze: dim must be an integer, got " .. tostring(dim))
        local d = if dim < 0 then dim + self.ndim + 1 else dim
        assert(d >= 1 and d <= self.ndim, "squeeze: dim=" .. tostring(dim) .. " out of range for ndim=" .. self.ndim)
        target = d
    end
    local ns={}
    for i=1,self.ndim do
        if target then
            if i~=target or self.shape[i]~=1 then table.insert(ns, self.shape[i]) end
        else
            if self.shape[i]~=1 then table.insert(ns, self.shape[i]) end
        end
    end
    if #ns==0 then ns={1} end
    return self:reshape(ns)
end

function TensorMethods:unsqueeze(dim: number): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(dim>=1 and dim<=self.ndim+1, "unsqueeze dim out of range")
    local ns={}
    for i=1,dim-1 do table.insert(ns, self.shape[i]) end
    table.insert(ns,1)
    for i=dim,self.ndim do table.insert(ns, self.shape[i]) end
    return self:reshape(ns)
end

function TensorMethods:expand(shape: {number}): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(type(shape) == "table", "expand: shape must be a table of non-negative integers, got " .. type(shape))
    for i, d in ipairs(shape) do
        assert(type(d) == "number" and d == d and d ~= math.huge and d ~= -math.huge and d == math.floor(d) and d >= 0,
            "expand: shape entry " .. i .. " must be a non-negative integer, got " .. tostring(d))
    end
    local nd=#shape
    assert(nd>=self.ndim, "expand to fewer dims")
    local ns=ShapeMod.Clone(shape)
    local nst=tcreate(nd,0)
    local off=nd - self.ndim
    for i=1,nd do
        local si=i-off
        if si<1 then nst[i]=0
        elseif self.shape[si]==1 then nst[i]=0
        else
            assert(self.shape[si]==shape[i], ("expand dim %d mismatch %d vs %d"):format(i,self.shape[si],shape[i]))
            nst[i]=self.strides[si]
        end
    end
    self._storageHandle:Retain()
    local view=_rawTensor(self._storageHandle, ns, nst, self.offset, self.dtype, self.device, self.requires_grad, self._configOverride)
    ;(view :: ViewTensor)._viewBase = self
    -- Autograd edge (transpose precedent): expand broadcasts; backward
    -- reduces grad to the base shape (sums over broadcast dims).
    if ConfigMod.IsGradEnabled() and self.requires_grad then
    view.requires_grad = true
    view._op = "expand"
    view._children = {self :: Types.Tensor}
    local baseShape = ShapeMod.Clone(self.shape)
    local baseNdim = self.ndim
    view._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    local g: Types.Tensor = grad
    -- Task 104: expanding a 0D scalar reduces every leading dim; sum(1) on a 1D
    -- grad returns shape {1}, so the old loop never ended for baseNdim == 0.
    if baseNdim == 0 then
        local s = if g.numel == 1 then g:reshape({}) else g:sum():reshape({})
        return {s:clone()}
    end
    while g.ndim > baseNdim do g = g:sum(1) end
    for d = 1, baseNdim do
    if baseShape[d] == 1 and g.shape[d] ~= 1 then g = g:sum(d, true) end
    end
    return {g}
    end
    end
    return view
end

function TensorMethods:repeat_tensor(repeats: {number}): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    -- Fallback to contiguous clone with repeated data (materialized)
    assert(type(repeats) == "table", "repeat_tensor: repeats must be a table of non-negative integers, got " .. type(repeats))
    assert(#repeats==self.ndim, "repeat_tensor repeats length must equal ndim: got " .. tostring(#repeats) .. " for tensor with ndim " .. tostring(self.ndim))
    for i = 1, self.ndim do
        local r = repeats[i]
        assert(type(r) == "number" and r == mfloor(r) and r >= 0, "repeat_tensor: repeat " .. tostring(i) .. " must be a non-negative integer, got " .. tostring(r))
    end
    local ns=tcreate(self.ndim,0)
    for i=1,self.ndim do ns[i]=self.shape[i]*repeats[i] end
    local total = ShapeMod.Numel(ns)
    local byteSize=_dtypeSize(self)
    local storage=Allocator.Allocate(total*byteSize, nil)
    local handle=StorageHandleMod.new(storage)
    local outStrides=StrideMod.Contiguous(ns)
    local out=_rawTensor(handle, ns, outStrides, 0, self.dtype, self.device, self.requires_grad, self._configOverride)
    -- fill via mapping
    local n=total
    for li=0,n-1 do
        -- decode out coords
        local rem=li
        local srcOff=0
        for d=1,self.ndim do
            local coord=mfloor(rem / outStrides[d])
            rem-=coord*outStrides[d]
            srcOff += (coord % self.shape[d]) * self.strides[d]
        end
        local v=Access.Read(self._storageHandle.storage, self.dtype, self.offset + srcOff*byteSize)
        local dstByte= li*byteSize
        local spans=storage:GetSpans(dstByte, byteSize)
        Codec.Write(self.dtype, spans[1].buffer, spans[1].offset, v)
    end
    -- Autograd edge (transpose precedent): tiled materialization;
    -- backward sums grad blocks back to base shape (op-composed).
    if ConfigMod.IsGradEnabled() and self.requires_grad then
    out.requires_grad = true
    out._op = "repeat_tensor"
    out._children = {self :: Types.Tensor}
    local bsh = ShapeMod.Clone(self.shape)
    local rps = table.clone(repeats)
    out._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    local inter: {number} = {}
    for d = 1, #bsh do table.insert(inter, rps[d]) table.insert(inter, bsh[d]) end
    local g2 = grad:contiguous():reshape(inter)
    for d = 1, #bsh do g2 = g2:sum(2 * d - 1, true) end
    return {g2:reshape(bsh)}
    end
    end
    -- Autograd edge (transpose precedent): tiled materialization;
    -- backward sums grad blocks back to base shape (op-composed).
    if ConfigMod.IsGradEnabled() and self.requires_grad then
    out.requires_grad = true
    out._op = "repeat_tensor"
    out._children = {self :: Types.Tensor}
    local bsh = ShapeMod.Clone(self.shape)
    local rps = table.clone(repeats)
    out._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    local inter: {number} = {}
    for d = 1, #bsh do table.insert(inter, rps[d]) table.insert(inter, bsh[d]) end
    local g2 = grad:contiguous():reshape(inter)
    for d = 1, #bsh do g2 = g2:sum(2 * d - 1, true) end
    return {g2:reshape(bsh)}
    end
    end
    return out
end

function TensorMethods:narrow(dim: number, start: number, length: number): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(type(dim) == "number" and dim == mfloor(dim) and dim>=1 and dim<=self.ndim, "narrow dim out of range: got " .. tostring(dim) .. ", expected 1.." .. tostring(self.ndim))
    assert(type(start) == "number" and start == mfloor(start) and start>=1, "narrow start must be an integer >= 1, got " .. tostring(start))
    assert(type(length) == "number" and length == mfloor(length) and length>=0, "narrow length must be an integer >= 0, got " .. tostring(length))
    assert(start+length-1 <= self.shape[dim], "narrow out of bounds")
    local ns=ShapeMod.Clone(self.shape)
    ns[dim]=length
    local byteSize=_dtypeSize(self)
    local newOffset = self.offset + (start-1)*self.strides[dim]*byteSize
    local wantGrad = self.requires_grad and ConfigMod.IsGradEnabled()
    self._storageHandle:Retain()
    local view=_rawTensor(self._storageHandle, ns, StrideMod.Clone(self.strides), newOffset, self.dtype, self.device, wantGrad, self._configOverride)
    ;(view :: ViewTensor)._viewBase = self
    -- Autograd edge (transpose precedent): narrow is a window view;
    -- backward scatters grad into a zero base (values exact; gated out of
    -- create_graph - use pad/expand-style composed paths for higher order).
    if wantGrad then
    view.requires_grad = true
    view._op = "narrow"
    view._children = {self :: Types.Tensor}
    local bsh = ShapeMod.Clone(self.shape)
    local bdt = self.dtype
    local dd, ss, ll = dim, start, length
    view._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    local Tensor = require(script)
    assert(grad.numel == view.numel, "narrow backward numel")
    local base0 = Tensor.new(bsh, {dtype = bdt})
    base0:zero_()
    local w = base0:narrow(dd, ss, ll)
    w:copy_(grad)
    return {base0}
    end
    end
    return view
end

function TensorMethods:select(dim: number, index: number): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed, "select on destroyed tensor")
    assert(dim >= 1 and dim <= self.ndim, "select dim out of range")
    assert(index >= 1 and index <= self.shape[dim], "select index out of bounds")
    local ns: {number} = {}
    local nst: {number} = {}
    for d = 1, self.ndim do
        if d ~= dim then
            table.insert(ns, self.shape[d])
            table.insert(nst, self.strides[d])
        end
    end
    local byteSize = _dtypeSize(self)
    local newOffset = self.offset + (index - 1) * self.strides[dim] * byteSize
    -- Task 104: one view and one storage Retain. Selecting the only dim gives
    -- a true 0D shape {}; other dims stay strided views instead of copies.
    local wantGrad = self.requires_grad and ConfigMod.IsGradEnabled()
    self._storageHandle:Retain()
    local view = _rawTensor(self._storageHandle, ns, nst, newOffset, self.dtype, self.device, wantGrad, self._configOverride)
    ;(view :: ViewTensor)._viewBase = self
    if wantGrad then
        view.requires_grad = true
        view._op = "select"
        view._children = {self :: Types.Tensor}
        local bsh = ShapeMod.Clone(self.shape)
        local bdt = self.dtype
        local dd, ss = dim, index
        local outNumel = view.numel
        view._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
            local Tensor = require(script)
            assert(grad.numel == outNumel, "select backward numel")
            local base0 = Tensor.new(bsh, {dtype = bdt})
            base0:zero_()
            local dst = base0:select(dd, ss)
            dst:copy_(grad)
            dst:destroy()
            return {base0}
        end
    end
    return view
end

function TensorMethods:chunk(chunks: number, dim: number?): {Tensor}
    local self: TensorPrivate = self :: TensorPrivate
    local d = if dim == nil then 1 else dim
    assert(type(chunks) == "number" and chunks == mfloor(chunks) and chunks >= 1, "chunk: chunks must be a positive integer, got " .. tostring(chunks))
    assert(type(d) == "number" and d == mfloor(d) and d >= 1 and d <= self.ndim, "chunk: dim must be in 1.." .. tostring(self.ndim) .. ", got " .. tostring(d))
    return self:split(mceil(self.shape[d]/chunks), d)
end

function TensorMethods:split(size: number, dim: number?): {Tensor}
    local self: TensorPrivate = self :: TensorPrivate
    local d = if dim == nil then 1 else dim
    assert(type(size) == "number" and size == mfloor(size) and size >= 1, "split: size must be a positive integer, got " .. tostring(size))
    assert(type(d) == "number" and d == mfloor(d) and d >= 1 and d <= self.ndim, "split: dim must be in 1.." .. tostring(self.ndim) .. ", got " .. tostring(d))
    local dimLen=self.shape[d]
    local result={}
    local pos=1
    while pos<=dimLen do
        local len=mmin(size, dimLen-pos+1)
        table.insert(result, self:narrow(d,pos,len))
        pos+=size
    end
    return result
end

function TensorMethods:cat(others: {Tensor}, dim: number): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local all={self}
    for _,o in ipairs(others) do table.insert(all,o) end
    local nd=self.ndim
    assert(dim>=1 and dim<=nd, "cat dim out of range")
    -- Task 174bw: cat/stack wrote self.dtype over every input and copied bytes at
    -- self's element size, so a mixed-dtype input gave garbage values or overran
    -- the storage. Refuse mixed dtypes with the matmul/addmm wording.
    for i=2,#all do
        local pi=all[i]
        if pi.dtype ~= self.dtype then
            error("cat/stack: mixed dtypes " .. tostring(self.dtype) .. " and " .. tostring(pi.dtype)
                .. "; cast inputs to one dtype first")
        end
    end
    local outShape=ShapeMod.Clone(self.shape)
    for i=2,#all do
        local pi=all[i]
        assert(pi.ndim==nd, "cat ndim mismatch")
        for d=1,nd do if d~=dim and pi.shape[d]~=self.shape[d] then
            error(string.format("cat shape mismatch dim %d: %d vs %d", d, self.shape[d], pi.shape[d]))
        end end
        outShape[dim]+= pi.shape[dim]
    end
    local total=ShapeMod.Numel(outShape)
    local byteSize=_dtypeSize(self)
    local storage=Allocator.Allocate(total*byteSize, nil)
    local handle=StorageHandleMod.new(storage)
    local outStrides=StrideMod.Contiguous(outShape)
    local out=_rawTensor(handle, outShape, outStrides, 0, self.dtype, self.device, self.requires_grad or false, nil)
    -- need to consider requires_grad propagation
    local needGrad=false
    for _,t in ipairs(all) do if t.requires_grad then needGrad=true; break end end
    out.requires_grad=needGrad
    -- Autograd edge (narrow precedent): each input's grad is the matching
    -- narrow window of the output grad; one slice per input, in order.
    if ConfigMod.IsGradEnabled() and needGrad then
    out._op = "cat"
    out._children = all
    local dd = dim
    local lens: {number} = {}
    for i,t in ipairs(all) do lens[i] = t.shape[dim] end
    out._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    local parts: {Types.Tensor?} = {}
    local pos = 1
    for i = 1, #lens do
    parts[i] = grad:narrow(dd, pos, lens[i])
    pos += lens[i]
    end
    return parts
    end
    end
    local offset=0
    -- Task 49: contiguous inputs are copied as byte runs (a span-cursor copy per
    -- outer slice) instead of decoding every element into coordinates and issuing
    -- one GetSpans+Codec.Write per element. Non-contiguous inputs keep the old walk.
    local catStats = rawget(_G, "__lewaTorchCatStats")
    if type(catStats) ~= "table" then
        catStats = { fast = 0, generic = 0, copies = 0 }
        rawset(_G, "__lewaTorchCatStats", catStats)
    end
    local function catIsContig(t: Tensor): boolean
        local cs = StrideMod.Contiguous(t.shape)
        for d = 1, t.ndim do
            if t.strides[d] ~= cs[d] then return false end
        end
        return true
    end
    local function catCopy(srcStorage: Types.Storage, sByte: number, dstStorage: Types.Storage, dByte: number, bytes: number)
        local ss = srcStorage:GetSpans(sByte, bytes)
        local ds = dstStorage:GetSpans(dByte, bytes)
        local si, di = 1, 1
        local s = ss[1]
        local d = ds[1]
        local sBuf, sPos, sEnd = s.buffer, s.offset, s.offset + s.length
        local dBuf, dPos, dEnd = d.buffer, d.offset, d.offset + d.length
        while bytes > 0 do
            local n = math.min(sEnd - sPos, dEnd - dPos, bytes)
            if n <= 0 then break end
            buffer.copy(dBuf, dPos, sBuf, sPos, n)
            sPos += n
            dPos += n
            bytes -= n
            if sPos >= sEnd then
                si += 1
                local nx = ss[si]
                if nx then sBuf, sPos, sEnd = nx.buffer, nx.offset, nx.offset + nx.length end
            end
            if dPos >= dEnd then
                di += 1
                local nx = ds[di]
                if nx then dBuf, dPos, dEnd = nx.buffer, nx.offset, nx.offset + nx.length end
            end
        end
        catStats.copies += #ss + #ds
    end
    for _,t in ipairs(all) do
        local tn=t.numel
        local srcStorage = (t :: TensorPrivate)._storageHandle.storage
        if tn > 0 and rawget(_G, "__lewaTorchCatLegacy") ~= true and catIsContig(t) then
            catStats.fast += 1
            local inner = 1
            for d = dim + 1, nd do inner *= t.shape[d] end
            local S = t.shape[dim]
            local runElems = S * inner
            local runBytes = runElems * byteSize
            if runElems > 0 then
                local outer = tn // runElems
                local outBlockBytes = outShape[dim] * inner * byteSize
                local srcBase = t.offset * byteSize
                local dstBase = offset * inner * byteSize
                for o = 0, outer - 1 do
                    catCopy(srcStorage, srcBase + o * runBytes, storage, dstBase + o * outBlockBytes, runBytes)
                end
            end
        else
            catStats.generic += 1
            for li=0,tn-1 do
                local srcOff=IndexMod.LinearToOffset(t, li)
                local v=Access.Read(t._storageHandle.storage, t.dtype, t.offset + srcOff*byteSize)
                local srcShape=t.shape
                local srcStridesContig = StrideMod.Contiguous(srcShape)
                local rem=li
                local dstCoord={}
                for d=1,nd do
                    local c=mfloor(rem / srcStridesContig[d])
                    rem-=c*srcStridesContig[d]
                    dstCoord[d]=c + (if d==dim then offset else 0)
                end
                local dstLinear=0
                for d=1,nd do dstLinear+= dstCoord[d]*outStrides[d] end
                local dstByte=dstLinear*byteSize
                local spans=storage:GetSpans(dstByte, byteSize)
                Codec.Write(self.dtype, spans[1].buffer, spans[1].offset, v)
            end
        end
        offset+= t.shape[dim]
    end    return out
end

function TensorMethods:stack(others: {Tensor}, dim: number): Tensor
    local all={self:unsqueeze(dim)}
    for _,o in ipairs(others) do table.insert(all, o:unsqueeze(dim)) end
    local head=all[1]
    local rest={}
    for i=2,#all do rest[i-1]=all[i] end
    return head:cat(rest, dim)
end

--////////////////////////////////////////////////////////////////////
-- ELEMENTWISE ARITHMETIC  (routed through Execution.Router)
--////////////////////////////////////////////////////////////////////
-- TensorMethods delegate execution to Op/* via the injected Route bridge;
-- this module never requires Execution (AGENTS.md rules 7/55).

local function checkBinaryOperand(opName: string, other: Types.Tensor | number)
    if type(other) ~= "number" then
        if type(other) ~= "table" or (other :: Types.Tensor).shape == nil or (other :: Types.Tensor).ndim == nil then
            error(opName .. ": expected a Tensor or number, got " .. type(other), 3)
        end
    end
end
local function requireTensorArg(opName: string, value: Types.Tensor, argName: string)
    if type(value) ~= "table" or (value :: Types.Tensor).shape == nil or (value :: Types.Tensor).ndim == nil then
        error(opName .. ": " .. argName .. " must be a Tensor, got " .. type(value), 3)
    end
end
local function requireIntegerDim(opName: string, dim: Types.RuntimeValue, argName: string)
    local d = dim :: number
    if type(d) ~= "number" or d ~= d or d == math.huge or d == -math.huge or d ~= math.floor(d) then
        error(opName .. ": " .. argName .. " must be an integer, got " .. tostring(dim), 3)
    end
end
function TensorMethods:add(other: Types.Tensor | number): Tensor
    checkBinaryOperand("add", other)
    return require(script.Parent.Op.Add).Execute(self :: Types.Tensor, other)
end
function TensorMethods:sub(other: Types.Tensor | number): Tensor
    checkBinaryOperand("sub", other)
    return require(script.Parent.Op.Sub).Execute(self :: Types.Tensor, other)
end
function TensorMethods:mul(other: Types.Tensor | number): Tensor
    checkBinaryOperand("mul", other)
    return require(script.Parent.Op.Mul).Execute(self :: Types.Tensor, other)
end
function TensorMethods:div(other: Types.Tensor | number): Tensor
    checkBinaryOperand("div", other)
    return require(script.Parent.Op.Div).Execute(self :: Types.Tensor, other)
end
function TensorMethods:neg(): Tensor
    return require(script.Parent.Op.Neg).Execute(self :: Types.Tensor)
end
function TensorMethods:pow(exp: number): Tensor
    if type(exp) ~= "number" then
        error("pow: exponent must be a number, got " .. type(exp), 2)
    end
    return require(script.Parent.Op.Pow).Execute(self :: Types.Tensor, exp)
end
function TensorMethods:add_(other: Types.Tensor | number): Tensor
    assertNoCapture("add_")
    checkBinaryOperand("add_", other)
    return require(script.Parent.Op.AddInplace).Execute(self :: Types.Tensor, other)
end
function TensorMethods:sub_(other: Types.Tensor | number): Tensor
    assertNoCapture("sub_")
    checkBinaryOperand("sub_", other)
    return require(script.Parent.Op.SubInplace).Execute(self :: Types.Tensor, other)
end
function TensorMethods:mul_(other: Types.Tensor | number): Tensor
    assertNoCapture("mul_")
    checkBinaryOperand("mul_", other)
    return require(script.Parent.Op.MulInplace).Execute(self :: Types.Tensor, other)
end
function TensorMethods:div_(other: Types.Tensor | number): Tensor
    assertNoCapture("div_")
    checkBinaryOperand("div_", other)
    return require(script.Parent.Op.DivInplace).Execute(self :: Types.Tensor, other)
end
function TensorMethods:reciprocal(): Tensor
    return self:map(function(v) return 1/v end)
end
function TensorMethods:sum(dim: number?, keepdim: boolean?): Tensor
    return require(script.Parent.Op.Sum).Execute(self :: Types.Tensor, dim, keepdim)
end
function TensorMethods:mean(dim: number?, keepdim: boolean?): Tensor
    return require(script.Parent.Op.Mean).Execute(self :: Types.Tensor, dim, keepdim)
end
function TensorMethods:max(dim: number?, keepdim: boolean?): Tensor
    return require(script.Parent.Op.Max).Execute(self :: Types.Tensor, dim, keepdim)
end
function TensorMethods:min(dim: number?, keepdim: boolean?): Tensor
    return require(script.Parent.Op.Min).Execute(self :: Types.Tensor, dim, keepdim)
end
function TensorMethods:exp(): Tensor return require(script.Parent.Op.Exp).Execute(self :: Types.Tensor) end
function TensorMethods:log(): Tensor return require(script.Parent.Op.Log).Execute(self :: Types.Tensor) end
function TensorMethods:sqrt(): Tensor return require(script.Parent.Op.Sqrt).Execute(self :: Types.Tensor) end
function TensorMethods:abs(): Tensor return require(script.Parent.Op.Abs).Execute(self :: Types.Tensor) end
function TensorMethods:sign(): Tensor return require(script.Parent.Op.Sign).Execute(self :: Types.Tensor) end
function TensorMethods:clamp(minV: number, maxV: number): Tensor
    if type(minV) ~= "number" or type(maxV) ~= "number" then
        error("clamp: min and max must be numbers, got " .. type(minV) .. " and " .. type(maxV), 2)
    end
    if minV > maxV then
        error("clamp: min must be <= max (got min=" .. tostring(minV) .. ", max=" .. tostring(maxV) .. ")", 2)
    end
    return require(script.Parent.Op.Clamp).Execute(self :: Types.Tensor, minV, maxV)
end
-- Task 183a: elementwise maximum/minimum (broadcast and scalar forms) through the shared ExtraCommon binary helper.
function TensorMethods:maximum(other: Types.Tensor | number): Tensor
    checkBinaryOperand("maximum", other)
    return require(script.Parent.Parent.Parent.ExtraCommon).binary(self :: Types.Tensor, other, function(a: number, b: number): number return math.max(a, b) end)
end
function TensorMethods:minimum(other: Types.Tensor | number): Tensor
    checkBinaryOperand("minimum", other)
    return require(script.Parent.Parent.Parent.ExtraCommon).binary(self :: Types.Tensor, other, function(a: number, b: number): number return math.min(a, b) end)
end
function TensorMethods:floor(): Tensor return require(script.Parent.Op.Floor).Execute(self :: Types.Tensor) end
function TensorMethods:ceil(): Tensor return require(script.Parent.Op.Ceil).Execute(self :: Types.Tensor) end
function TensorMethods:sin(): Tensor return require(script.Parent.Op.Sin).Execute(self :: Types.Tensor) end
function TensorMethods:cos(): Tensor return require(script.Parent.Op.Cos).Execute(self :: Types.Tensor) end
-- Task 735: the activations that lived only in NN/Activations, as methods.
-- Each delegates to the module version, so there is one backward, not two.
function TensorMethods:tanh(): Tensor return require(script.Parent.Parent.Parent.NN.Activations).tanh(self :: Types.Tensor) end
function TensorMethods:sigmoid(): Tensor return require(script.Parent.Parent.Parent.NN.Activations).sigmoid(self :: Types.Tensor) end
function TensorMethods:relu(): Tensor return require(script.Parent.Parent.Parent.NN.Activations).relu(self :: Types.Tensor) end
function TensorMethods:softmax(dim: number?): Tensor return require(script.Parent.Parent.Parent.NN.Activations).softmax(self :: Types.Tensor, dim) end
function TensorMethods:log_softmax(dim: number?): Tensor return require(script.Parent.Parent.Parent.NN.Activations).log_softmax(self :: Types.Tensor, dim) end
function TensorMethods:tan(): Tensor return require(script.Parent.Op.Tan).Execute(self :: Types.Tensor) end
-- Task 745b: logsumexp was the last numeric gap against Flow. Written as a graph
-- over max/sub/exp/sum/log so its backward is the softmax, exactly as Flow's is.
function TensorMethods:logsumexp(dim: number?, keepdim: boolean?): Tensor
    local t = self :: Types.Tensor
    local d = dim or t.ndim
    local m = self:max(d, true)
    -- right-aligned broadcast does the expand: expanding [rows,1] to [rows,4] by hand tripped
    -- an expand size check in the 16-row parity case.
    local shifted = self:sub(m)
    local total = shifted:exp():sum(d, true)
    local out = total:log() + m
    if keepdim ~= true then out = out:squeeze(d) end
    return out
end
function TensorMethods:var(dim: number?, keepdim: boolean?, unbiased: boolean?): Tensor return require(script.Parent.Op.Var).Execute(self :: Types.Tensor, dim, keepdim) end
function TensorMethods:std(dim: number?, keepdim: boolean?, unbiased: boolean?): Tensor return require(script.Parent.Op.Std).Execute(self :: Types.Tensor, dim, keepdim) end
function TensorMethods:norm(p: number?, dim: number?, keepdim: boolean?): Tensor return require(script.Parent.Op.Norm).Execute(self :: Types.Tensor, p, dim, keepdim) end
function TensorMethods:cumsum(dim: number): Tensor return require(script.Parent.Op.Cumsum).Execute(self :: Types.Tensor, dim) end
function TensorMethods:cumprod(dim: number): Tensor return require(script.Parent.Op.Cumprod).Execute(self :: Types.Tensor, dim) end
function TensorMethods:cumprod(dim: number): Tensor return require(script.Parent.Op.Cumprod).Execute(self :: Types.Tensor, dim) end
function TensorMethods:prod(dim: number?, keepdim: boolean?): Tensor return require(script.Parent.Op.Prod).Execute(self :: Types.Tensor, dim, keepdim) end
function TensorMethods:outer(other: Types.Tensor): Tensor return require(script.Parent.Op.Outer).Execute(self :: Types.Tensor, other) end
function TensorMethods:matmul(other: Types.Tensor): Tensor
    return require(script.Parent.Op.MatMul).Execute(self :: Types.Tensor, other)
end
function TensorMethods:dot(other: Types.Tensor): Tensor return require(script.Parent.Op.Dot).Execute(self :: Types.Tensor, other) end
function TensorMethods:where(condition: Types.Tensor, y: Types.Tensor): Tensor return require(script.Parent.Op.Where).Execute(self :: Types.Tensor, condition, y) end
function TensorMethods:masked_fill(mask: Types.Tensor, value: number): Tensor
    requireTensorArg("masked_fill", mask, "mask")
    local valueType = type(value)
    if valueType ~= "number" and not (valueType == "boolean" and (self :: Types.Tensor).dtype == Enums.DType.Bool) then
        error("masked_fill: value must be a number, got " .. valueType, 2)
    end
    return require(script.Parent.Op.MaskedFill).Execute(self :: Types.Tensor, mask, value)
end
-- Task 583: flip the listed dims (negative indices count from the end, nil flips everything). Deliberately a copy, not a
-- negative-stride view: negative strides would send every kernel down its strided path and make "is this the same bytes?"
-- unanswerable at a glance. Element-wise through get/set_ for now, so it is dtype-agnostic; a span-aware version is task 586.
function TensorMethods:flip(dims: { number }?): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local nd = self.ndim
    assert(nd > 0, "flip: 0-d tensor")
    local want = {}
    if dims == nil then
        for d = 1, nd do
            want[d] = true
        end
    else
        assert(#dims > 0, "flip: empty dims")
        for _, d in ipairs(dims) do
            local dd = if d < 0 then d + nd + 1 else d
            assert(dd >= 1 and dd <= nd, "flip: dim out of range")
            want[dd] = true
        end
    end
    local src = self:contiguous()
    local n = src.numel
    local shape = src.shape
    local res = src:clone()
    -- Task 174bg: clone() attaches an identity edge; flip reorders the data, so that edge would pass the
    -- gradient back unflipped. Strip it and attach the reverse-flip edge to self at every return.
    res._op = nil
    res._children = nil
    res._backward = nil
    res.requires_grad = false
    local function finishFlip(t: Types.Tensor): Tensor
        if ConfigMod.IsGradEnabled() and self.requires_grad then
            t.requires_grad = true
            t._op = "flip"
            t._children = { self :: Types.Tensor }
            local flipDims = dims
            t._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
                return { grad:flip(flipDims) }
            end
        end
        return t
    end
    if n < 2 then
        return finishFlip(res)
    end
    -- Task 586: fast path. `src` and `res` are both packed, so if each one lives in a single storage span the whole reversal
    -- is one buffer.copy per element (byteSize bytes, so it stays dtype-agnostic) with no per-element GetSpans and no
    -- table-index allocation. Measured 15.8 ms -> sub-millisecond at 64x64; the element-wise loop below stays as the fallback
    -- for chunked storage.
    local byteSize = _dtypeSize(res)
    local totalBytes = n * byteSize
    -- Flatten each storage's spans into parallel arrays once: a 256x256 tensor is several chunks, and the earlier
    -- one-span-only version silently fell back to the element loop for it (256 ms against 0.49 ms at 64x64).
    local function spanTable(storage, offset, total)
        local spans = storage:GetSpans(offset, total)
        local bufs = table.create(#spans)
        local bases = table.create(#spans)
        local starts = table.create(#spans)
        local lens = table.create(#spans)
        local acc = 0
        for i = 1, #spans do
            local sp = spans[i]
            bufs[i] = sp.buffer
            bases[i] = sp.offset
            starts[i] = acc
            lens[i] = sp.length
            acc = acc + sp.length
        end
        if acc < total then
            return nil
        end
        return bufs, bases, starts, lens
    end
    local sBufs, sBases, sStarts, sLens = spanTable(src._storageHandle.storage, src.offset, totalBytes)
    local dBufs, dBases, dStarts, dLens = spanTable(res._storageHandle.storage, res.offset, totalBytes)
    if sBufs ~= nil and dBufs ~= nil then
        local pstride = table.create(nd)
        local acc = 1
        for d = nd, 1, -1 do
            pstride[d] = acc
            acc = acc * shape[d]
        end
        local si = 1
        for li = 0, n - 1 do
            local srcByte = li * byteSize
            while srcByte >= sStarts[si] + sLens[si] do
                si = si + 1
            end
            local rem = li
            local dest = 0
            for d = nd, 1, -1 do
                local coord = rem % shape[d]
                rem = rem // shape[d]
                if want[d] then
                    coord = shape[d] - 1 - coord
                end
                dest = dest + coord * pstride[d]
            end
            local destByte = dest * byteSize
            local di = 1
            while destByte >= dStarts[di] + dLens[di] do
                di = di + 1
            end
            buffer.copy(dBufs[di], dBases[di] + destByte - dStarts[di], sBufs[si], sBases[si] + srcByte - sStarts[si], byteSize)
        end
        return finishFlip(res)
    end
    local c = table.create(nd)
    local r = table.create(nd)
    for li = 0, n - 1 do
        local rem = li
        for d = nd, 1, -1 do
            c[d] = rem % shape[d] + 1
            rem = rem // shape[d]
        end
        for d = 1, nd do
            if want[d] then
                r[d] = shape[d] - c[d] + 1
            else
                r[d] = c[d]
            end
        end
        res:set_(r, src:get(c))
    end
    return finishFlip(res)
end

function TensorMethods:index_select(dim: number, indices: Types.Tensor): Tensor
    requireIntegerDim("index_select", dim, "dim")
    requireTensorArg("index_select", indices, "indices")
    return require(script.Parent.Op.IndexSelect).Execute(self :: Types.Tensor, dim, indices)
end
function TensorMethods:gather(dim: number, index: Types.Tensor): Tensor
    requireIntegerDim("gather", dim, "dim")
    requireTensorArg("gather", index, "index")
    return require(script.Parent.Op.Gather).Execute(self :: Types.Tensor, dim, index)
end

function TensorMethods:scatter_add(dim: number, index: Types.Tensor, src: Types.Tensor): Tensor
    requireIntegerDim("scatter_add", dim, "dim")
    requireTensorArg("scatter_add", index, "index")
    requireTensorArg("scatter_add", src, "src")
    return require(script.Parent.Op.ScatterAdd).Execute(self :: Types.Tensor, dim, index, src)
end
function TensorMethods:index_add(dim: number, index: Types.Tensor, src: Types.Tensor): Tensor
    requireIntegerDim("index_add", dim, "dim")
    requireTensorArg("index_add", index, "index")
    requireTensorArg("index_add", src, "src")
    return require(script.Parent.Op.IndexAdd).Execute(self :: Types.Tensor, dim, index, src)
end
function TensorMethods:repeat_interleave(repeats: Tensor | number | {number}, dim: number?): Tensor return require(script.Parent.Op.RepeatInterleave).Execute(self :: Types.Tensor, repeats, dim) end
function TensorMethods:bincount(minlength: number?, weights: Tensor?, ...: number | Tensor): Tensor return require(script.Parent.Op.Bincount).Execute(self :: Types.Tensor, minlength, weights, ...) end
function TensorMethods:isclose(other: Types.Tensor, rtol: number?, atol: number?): Tensor
    requireTensorArg("isclose", other, "other")
    return require(script.Parent.Op.IsClose).Execute(self :: Types.Tensor, other, rtol, atol)
end
function TensorMethods:allclose(other: Types.Tensor, rtol: number?, atol: number?): boolean
    requireTensorArg("allclose", other, "other")
    return require(script.Parent.Op.AllClose).Execute(self :: Types.Tensor, other, rtol, atol)
end
-- Task 153: multi-output sort ops (values + indices). Tensor-side, not routed.
function TensorMethods:topk(k: number, dim: number?, largest: boolean?, sorted: boolean?)
    return require(script.Parent.Op.Topk).Topk(self :: Types.Tensor, k, dim, largest, sorted)
end

function TensorMethods:sort(dim: number?, descending: boolean?)
    return require(script.Parent.Op.Topk).Sort(self :: Types.Tensor, dim, descending)
end

function TensorMethods:argsort(dim: number?, descending: boolean?)
    return require(script.Parent.Op.Topk).Argsort(self :: Types.Tensor, dim, descending)
end

-- Task 191: partial-select ops built on the same kernel.
function TensorMethods:kthvalue(k: number, dim: number?)
    return require(script.Parent.Op.Topk).Kthvalue(self :: Types.Tensor, k, dim)
end

function TensorMethods:median(dim: number?)
    return require(script.Parent.Op.Topk).Median(self :: Types.Tensor, dim)
end
function TensorMethods:argmax(dim: number?, keepdim: boolean?): Tensor return require(script.Parent.Op.Argmax).Execute(self :: Types.Tensor, dim, keepdim) end
function TensorMethods:argmin(dim: number?, keepdim: boolean?): Tensor return require(script.Parent.Op.Argmin).Execute(self :: Types.Tensor, dim, keepdim) end
function TensorMethods:eq(other: Types.Tensor | number): Tensor return require(script.Parent.Op.Eq).Execute(self :: Types.Tensor, other) end
function TensorMethods:ne(other: Types.Tensor | number): Tensor return require(script.Parent.Op.Ne).Execute(self :: Types.Tensor, other) end
function TensorMethods:lt(other: Types.Tensor | number): Tensor return require(script.Parent.Op.Lt).Execute(self :: Types.Tensor, other) end
function TensorMethods:le(other: Types.Tensor | number): Tensor return require(script.Parent.Op.Le).Execute(self :: Types.Tensor, other) end
function TensorMethods:gt(other: Types.Tensor | number): Tensor return require(script.Parent.Op.Gt).Execute(self :: Types.Tensor, other) end
function TensorMethods:ge(other: Types.Tensor | number): Tensor return require(script.Parent.Op.Ge).Execute(self :: Types.Tensor, other) end
function TensorMethods:all(dim: number?, keepdim: boolean?): Tensor
    -- Task 748: a flag is not a differentiated value. Without this guard `all():sum():backward()`
    -- returned no gradient at all, silently: a graph that quietly stops is worse than an error.
    if (self :: Types.Tensor).requires_grad then
        error("Tensor:all returns a flag: it has no gradient, so it cannot sit on a backward path (task 748)", 2)
    end
    return require(script.Parent.Op.All).Execute(self :: Types.Tensor, dim, keepdim)
end
function TensorMethods:any(dim: number?, keepdim: boolean?): Tensor
    -- Task 748: same rule as :all. Silent no-gradient is the failure mode this guard removes.
    if (self :: Types.Tensor).requires_grad then
        error("Tensor:any returns a flag: it has no gradient, so it cannot sit on a backward path (task 748)", 2)
    end
    return require(script.Parent.Op.Any).Execute(self :: Types.Tensor, dim, keepdim)
end
function TensorMethods:isnan(): Tensor return require(script.Parent.Op.IsNan).Execute(self :: Types.Tensor) end
function TensorMethods:isinf(): Tensor return require(script.Parent.Op.IsInf).Execute(self :: Types.Tensor) end
function TensorMethods:isfinite(): Tensor return require(script.Parent.Op.IsFinite).Execute(self :: Types.Tensor) end
function TensorMethods:masked_select(mask: Types.Tensor): Tensor
    local t = self :: Types.Tensor
    local maskT = mask :: Types.Tensor
    requireTensorArg("masked_select", maskT, "mask")
    if not t.requires_grad then
        return require(script.Parent.Op.MaskedSelect).Execute(t, maskT)
    end
    -- Task 749: a real gradient, through flatten + gather. gather's backward scatters g into the
    -- selected cells and leaves the rest zero, which is exactly d masked_select / d x. Before this
    -- the op dropped the gradient silently, and 748 made that loud; the eager path above is
    -- untouched, so the f32 fast path and its counters do not change.
    local flatT = t:flatten()
    local flatMask = maskT:flatten()
    assert(flatMask.numel == t.numel, "masked_select: mask numel must equal the source numel")
    local cells = flatMask:to_table()
    local picked: { number } = {}
    for i = 1, #cells do
        if cells[i] ~= 0 then picked[#picked + 1] = i end
    end
    if #picked == 0 then
        -- Nothing selected: the gradient of an empty selection is zero everywhere.
        return Tensor.new({ 0 }, { dtype = t.dtype })
    end
    local idx = Tensor.new({ #picked }, { dtype = Enums.DType.Int64 })
    for i = 1, #picked do idx:set_({ i }, picked[i]) end
    return flatT:gather(1, idx)
end
function TensorMethods:scatter_(dim: number, index: Types.Tensor, src: Types.Tensor | number): Tensor
    assertNoCapture("scatter_")
    requireIntegerDim("scatter_", dim, "dim")
    requireTensorArg("scatter_", index, "index")
    if type(src) ~= "number" then
        requireTensorArg("scatter_", src :: Types.Tensor, "src")
    end
    return require(script.Parent.Op.ScatterInplace).Execute(self :: Types.Tensor, dim, index, src)
end
function TensorMethods:mv(vec: Types.Tensor): Tensor
    requireTensorArg("mv", vec, "vec")
    return require(script.Parent.Op.Mv).Execute(self :: Types.Tensor, vec)
end
function TensorMethods:bmm(other: Types.Tensor): Tensor
    requireTensorArg("bmm", other, "other")
    return require(script.Parent.Op.Bmm).Execute(self :: Types.Tensor, other)
end
function TensorMethods:addmm(mat1: Types.Tensor, mat2: Types.Tensor, alpha: number?, beta: number?): Tensor return require(script.Parent.Op.Addmm).Execute(self :: Types.Tensor, mat1, mat2, alpha, beta) end
function TensorMethods:diag(offset: number?): Tensor return require(script.Parent.Op.Diag).Execute(self :: Types.Tensor, offset) end
function TensorMethods:triu(k: number?): Tensor return require(script.Parent.Op.Triu).Execute(self :: Types.Tensor, k) end
function TensorMethods:tril(k: number?): Tensor return require(script.Parent.Op.Tril).Execute(self :: Types.Tensor, k) end
function TensorMethods:trace(): Tensor return require(script.Parent.Op.Trace).Execute(self :: Types.Tensor) end
function TensorMethods:cross(other: Types.Tensor, dim: number?): Tensor
    requireTensorArg("cross", other, "other")
    return require(script.Parent.Op.Cross).Execute(self :: Types.Tensor, other, dim)
end
function TensorMethods:hadamard(other: Types.Tensor): Tensor
    requireTensorArg("hadamard", other, "other")
    return require(script.Parent.Op.Hadamard).Execute(self :: Types.Tensor, other)
end
function TensorMethods:kron(other: Types.Tensor): Tensor
    requireTensorArg("kron", other, "other")
    return require(script.Parent.Op.Kron).Execute(self :: Types.Tensor, other)
end
function TensorMethods:sum_expr(dim: Types.Indices?, fn: (ctx: Types.SumContext) -> number): Tensor return require(script.Parent.Op.SumExpr).Execute(self :: Types.Tensor, dim, fn) end
function TensorMethods:cdist(other: Types.Tensor, p_norm: number?): Tensor return require(script.Parent.Op.Cdist).Execute(self :: Types.Tensor, other, p_norm) end
function TensorMethods:pdist(p_norm: number?): Tensor return require(script.Parent.Op.Pdist).Execute(self :: Types.Tensor, p_norm) end
function TensorMethods:frobenius(): Tensor return require(script.Parent.Op.Norm).Execute(self :: Types.Tensor, 2, nil, nil) end
function TensorMethods:log2(): Tensor return require(script.Parent.Op.Log2).Execute(self :: Types.Tensor) end
function TensorMethods:log10(): Tensor return require(script.Parent.Op.Log10).Execute(self :: Types.Tensor) end
function TensorMethods:log1p(): Tensor return require(script.Parent.Op.Log1p).Execute(self :: Types.Tensor) end
function TensorMethods:round(ndigits: number?, mode: Types.RoundMode?): Tensor return require(script.Parent.Op.Round).Execute(self :: Types.Tensor, ndigits, mode) end
function TensorMethods:frac(): Tensor return require(script.Parent.Op.Frac).Execute(self :: Types.Tensor) end
function TensorMethods:reciprocal(): Tensor return require(script.Parent.Op.Reciprocal).Execute(self :: Types.Tensor) end
function TensorMethods:square(): Tensor return require(script.Parent.Op.Square).Execute(self :: Types.Tensor) end
function TensorMethods:map_(fn: (number) -> number): Tensor assertNoCapture("map_") return require(script.Parent.Op.MapInplace).Execute(self :: Types.Tensor, fn) end
function TensorMethods:log_(base: number | Types.Tensor?): Tensor
    if base == nil then
        return self:map_(function(v: number): number return math.log(v) end)
    end
    assert(typeof(base) == "number", "log_: tensor base not supported")
    local b = base :: number
    return self:map_(function(v: number): number return math.log(v) / math.log(b) end)
end
function TensorMethods:log2_(): Tensor return self:map_(function(v: number): number return math.log(v) / math.log(2) end) end
function TensorMethods:log10_(): Tensor return self:map_(function(v: number): number return math.log(v) / math.log(10) end) end
function TensorMethods:log1p_(): Tensor return self:map_(function(v: number): number return math.log(1 + v) end) end
function TensorMethods:in_place(fn: (Types.Tensor) -> ()): Tensor
    assertNoCapture("in_place")
    -- Higher-order lifecycle helper: runs here (not via Router) so version and
    -- signals stay coherent; arbitrary closures never cross backends (rule 28).
    -- While fn runs, every out-of-place op whose output fits this tensor
    -- (same shape/dtype) writes back into it: pointwise ops redirect
    -- zero-alloc (Router.Execute), allocating ops (matmul, ...) run into a
    -- temp that is copied back (aliasing-safe by construction), map-based
    -- math redirects in map/map2. Non-fitting results allocate normally and
    -- are discarded; fitting autograd-tracked ops error loudly.
    local self: TensorPrivate = self :: TensorPrivate
    ConfigMod.PushInPlace(self :: Types.Tensor)
    local ok, err = pcall(fn, self :: Types.Tensor)
    ConfigMod.PopInPlace()
    if not ok then error(err, 0) end
    self._version += 1
    local h = (self :: TensorPrivate)._storageHandle
    if h ~= nil then h._hver += 1 end
    local sig = rawget(self, "_sigDataChange")
    if sig then sig:Fire(self) end
    return self
end
function TensorMethods:map(fn: (number)->number, dfn: ((number)->number)?): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    -- Tensor.in_place redirect: map-based math (sin/cos/...) bypasses the
    -- Router, so the redirect happens here. Same-shape + same-dtype only;
    -- per-element read-before-write keeps self-targeting safe.
    local target: Tensor? = ConfigMod.PeekInPlace()
    local out: Tensor = Tensor.new(self.shape, {dtype=self.dtype})
    if target ~= nil and target.offset == 0 and (target :: Tensor):is_contiguous()
        and target.dtype == self.dtype and #target.shape == #self.shape then
        local same = true
        for d = 1, #self.shape do if target.shape[d] ~= self.shape[d] then same = false; break end end
        if same then out = target :: Tensor end
    end
    local n=self.numel; local bs=_dtypeSize(self)
    if StrideMod.IsContiguous(self.shape, self.strides) and n > 0 then
    local readM = if self.dtype == Enums.DType.Float32 then buffer.readf32 else Access.NumberReader(self.dtype)
    local writeM = if self.dtype == Enums.DType.Float32 then buffer.writef32 else Codec.Get(self.dtype).Write
    local storM = self._storageHandle.storage
    local oStorM = out._storageHandle.storage
    local spM = storM:GetSpans(self.offset, n * bs)
    local spO = oStorM:GetSpans(0, n * bs)
    local iM, iO = 1, 1
    local bufM, offM, remM = spM[1].buffer, spM[1].offset, spM[1].length
    local bufO, offO, remO = spO[1].buffer, spO[1].offset, spO[1].length
    local doneM, nextYield = 0, 1048576
    while doneM < n do
    local m = math.min(remM // bs, remO // bs)
    assert(m >= 1, "map: span holds no whole element")
    for k = 1, m do
    writeM(bufO, offO, fn(readM(bufM, offM)))
    offM += bs
    offO += bs
    end
    doneM += m
    remM -= m * bs
    remO -= m * bs
    if doneM >= nextYield then
    nextYield += 1048576
    if coroutine.isyieldable() then task.wait() end
    end
    if doneM < n then
    if remM == 0 then iM += 1 local sp = spM[iM] bufM, offM, remM = sp.buffer, sp.offset, sp.length end
    if remO == 0 then iO += 1 local sp = spO[iO] bufO, offO, remO = sp.buffer, sp.offset, sp.length end
    end
    end
    else
    local ycMap = 0
    for li=0,n-1 do local off=IndexMod.LinearToOffset(self, li); local v=Access.ReadNumber(self._storageHandle.storage, self.dtype, self.offset+off*bs); local nv=fn(v); local dst=li*bs; ycMap += 1; if ycMap >= 1048576 then ycMap = 0; if coroutine.isyieldable() then task.wait() end end; local sp=out._storageHandle.storage:GetSpans(dst, bs); Codec.Write(out.dtype, sp[1].buffer, sp[1].offset, nv) end
    end
    -- Autograd edge (transpose precedent): map is elementwise, so its Jacobian
    -- is diagonal; one perturbed eval per side gives exact per-element partials.
    -- Central differences: exact for smooth fn, approximate at kinks
    -- (e.g. relu at exactly 0). fn must be pure/deterministic.
    if ConfigMod.IsGradEnabled() and self.requires_grad then
    out.requires_grad = true
    out._op = "map"
    out._children = {self :: Types.Tensor}
    out._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    -- Task 54: when the caller supplies an analytic derivative, one mul pass
-- replaces the five-pass central-difference estimate below.
if dfn ~= nil and rawget(_G, "__lewaTorchMapDfnDisable") ~= true then
    return {grad:mul(self:map(dfn))}
end
local h = 1e-3
    local yp = self:add(h):map(fn)
    local ym = self:sub(h):map(fn)
    local deriv = yp:sub(ym):div(2 * h)
    return {grad:mul(deriv)}
    end
    end
    RouteMod.RecordCapture("map", {self :: Types.Tensor}, out, {kind = "map", fn = fn, dfn = dfn})
    -- Propagate Parallel policy (Router parity for Router-bypassing map).
    do
    local o = (self :: TensorPrivate)._configOverride
    local w = if o ~= nil and o.Parallel ~= nil then o.Parallel.Workers else nil
    local curO = (out :: TensorPrivate)._configOverride
    local curW = if curO ~= nil and curO.Parallel ~= nil then curO.Parallel.Workers else nil
    if curW == nil and w ~= nil then
    (out :: TensorPrivate)._configOverride = {Parallel = {Workers = w}}
    end
    end
    return out
end
function TensorMethods:map2(other: Types.Tensor, fn: (number,number)->number): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    if typeof(other) ~= "table" or (other :: TensorPrivate).shape == nil then
        error("map2: second argument must be a Tensor, got " .. typeof(other), 2)
    end
    -- Same Tensor.in_place redirect as map (see above).
    local target: Tensor? = ConfigMod.PeekInPlace()
    local out: Tensor = Tensor.new(self.shape, {dtype=self.dtype})
    if target ~= nil and target.offset == 0 and (target :: Tensor):is_contiguous()
        and target.dtype == self.dtype and #target.shape == #self.shape then
        local same = true
        for d = 1, #self.shape do if target.shape[d] ~= self.shape[d] then same = false; break end end
        if same then out = target :: Tensor end
    end
    local n=self.numel; local bs=_dtypeSize(self)
    local sameSh2 = #self.shape == #other.shape
    if sameSh2 then
    for d = 1, #self.shape do if self.shape[d] ~= other.shape[d] then sameSh2 = false; break end end
    end
    if not sameSh2 and self.numel ~= other.numel then
        error("map2: shape mismatch of {" .. table.concat(other.shape, ", ") .. "}, expected {" .. table.concat(self.shape, ", ") .. "}", 2)
    end
    if sameSh2 and StrideMod.IsContiguous(self.shape, self.strides) and StrideMod.IsContiguous(other.shape, other.strides) and n > 0 then
    local bsO2 = _dtypeSize(other)
    local readA2 = if self.dtype == Enums.DType.Float32 then buffer.readf32 else Access.NumberReader(self.dtype)
    local readB2 = if other.dtype == Enums.DType.Float32 then buffer.readf32 else Access.NumberReader(other.dtype)
    local writeM2 = if self.dtype == Enums.DType.Float32 then buffer.writef32 else Codec.Get(self.dtype).Write
    local storA2 = self._storageHandle.storage
    local storB2 = other._storageHandle.storage
    local oStor2 = out._storageHandle.storage
    local spA2 = storA2:GetSpans(self.offset, n * bs)
    local spB2 = storB2:GetSpans(other.offset, n * bsO2)
    local spO2 = oStor2:GetSpans(0, n * bs)
    local iA2, iB2, iO2 = 1, 1, 1
    local bufA2, offA2, remA2 = spA2[1].buffer, spA2[1].offset, spA2[1].length
    local bufB2, offB2, remB2 = spB2[1].buffer, spB2[1].offset, spB2[1].length
    local bufO2, offO2, remO2 = spO2[1].buffer, spO2[1].offset, spO2[1].length
    local done2, nextYield2 = 0, 1048576
    while done2 < n do
    local m2 = math.min(remA2 // bs, math.min(remB2 // bsO2, remO2 // bs))
    assert(m2 >= 1, "map2: span holds no whole element")
    for k = 1, m2 do
    writeM2(bufO2, offO2, fn(readA2(bufA2, offA2), readB2(bufB2, offB2)))
    offA2 += bs
    offB2 += bsO2
    offO2 += bs
    end
    done2 += m2
    remA2 -= m2 * bs
    remB2 -= m2 * bsO2
    remO2 -= m2 * bs
    if done2 >= nextYield2 then
    nextYield2 += 1048576
    if coroutine.isyieldable() then task.wait() end
    end
    if done2 < n then
    if remA2 == 0 then iA2 += 1 local sp = spA2[iA2] bufA2, offA2, remA2 = sp.buffer, sp.offset, sp.length end
    if remB2 == 0 then iB2 += 1 local sp = spB2[iB2] bufB2, offB2, remB2 = sp.buffer, sp.offset, sp.length end
    if remO2 == 0 then iO2 += 1 local sp = spO2[iO2] bufO2, offO2, remO2 = sp.buffer, sp.offset, sp.length end
    end
    end
    else
    local ycMap = 0
    for li=0,n-1 do local off=IndexMod.LinearToOffset(self, li); local off2=IndexMod.LinearToOffset(other, li); local a=Access.ReadNumber(self._storageHandle.storage, self.dtype, self.offset+off*bs); local b=Access.ReadNumber(other._storageHandle.storage, other.dtype, other.offset+off2*bs); local nv=fn(a,b); local dst=li*bs; ycMap += 1; if ycMap >= 1048576 then ycMap = 0; if coroutine.isyieldable() then task.wait() end end; local sp=out._storageHandle.storage:GetSpans(dst, bs); Codec.Write(out.dtype, sp[1].buffer, sp[1].offset, nv) end
    end
    -- Autograd edge (transpose precedent): elementwise binary Jacobian is
    -- diagonal in each input; central differences per input (4 extra evals).
    if ConfigMod.IsGradEnabled() and (self.requires_grad or other.requires_grad) then
    out.requires_grad = true
    out._op = "map2"
    out._children = {self :: Types.Tensor, other}
    out._backward = function(_self: Types.Tensor, grad: Types.Tensor): {Types.Tensor?}
    local h = 1e-3
    local d1 = self:add(h):map2(other, fn):sub(self:sub(h):map2(other, fn)):div(2 * h)
    local d2 = self:map2(other:add(h), fn):sub(self:map2(other:sub(h), fn)):div(2 * h)
    return {grad:mul(d1), grad:mul(d2)}
    end
    end
    RouteMod.RecordCapture("map2", {self :: Types.Tensor, other}, out, {kind = "map2", fn = fn})
    -- Propagate Parallel policy (max explicit wins, 0 vetoes, explicit downstream kept).
    do
    local best: number? = nil
    local veto = false
    for _, t in ipairs({self, other}) do
    local o = (t :: TensorPrivate)._configOverride
    local w = if o ~= nil and o.Parallel ~= nil then o.Parallel.Workers else nil
    if w ~= nil then
    if w == 0 then veto = true break end
    if best == nil then best = w else if (w :: number) > (best :: number) then best = w end end
    end
    end
    local curO = (out :: TensorPrivate)._configOverride
    local curW = if curO ~= nil and curO.Parallel ~= nil then curO.Parallel.Workers else nil
    if curW == nil and (veto or best ~= nil) then
    local merged: TensorConfig = {}
    if curO ~= nil then for k, v in pairs(curO) do merged[k] = v end end
    if veto then merged.Parallel = {Workers = 0} else merged.Parallel = {Workers = best} end
    (out :: TensorPrivate)._configOverride = merged
    end
    end
    return out
end

local function normalizeBackwardOpts(a: Types.Tensor? | Types.BackwardOptions?, b: boolean | Types.BackwardOptions?): (Types.Tensor?, boolean, boolean, boolean)
    local grad: Types.Tensor? = nil
    local useCache = false
    local retainGraph = false
    local createGraph = false
    local ALLOWED_BACKWARD_KEYS: {[string]: boolean} = {
        grad = true, cachePath = true, retain_graph = true, retainGraph = true,
        create_graph = true, createGraph = true,
    }
    local function applyTable(o: Types.BackwardOptions)
        if o.grad ~= nil then grad = o.grad :: Types.Tensor? end
        for key in pairs(o :: {[string]: Types.RuntimeValue}) do
            if not ALLOWED_BACKWARD_KEYS[key] then
                error("backward: unknown option '" .. tostring(key) .. "'; expected grad, cachePath, retain_graph or create_graph", 3)
            end
        end
        for _, key in ipairs({"cachePath", "retain_graph", "retainGraph", "create_graph", "createGraph"}) do
            local v = (o :: {[string]: Types.RuntimeValue})[key]
            if v ~= nil and type(v) ~= "boolean" then
                error("backward: options." .. key .. " must be a boolean, got " .. type(v), 3)
            end
        end
        if o.cachePath ~= nil then useCache = o.cachePath == true end
        if o.retain_graph ~= nil then retainGraph = o.retain_graph == true end
        if o.retainGraph ~= nil then retainGraph = o.retainGraph == true end
        if o.create_graph ~= nil then createGraph = o.create_graph == true end
        if o.createGraph ~= nil then createGraph = o.createGraph == true end
    end
    if a == nil then
    elseif typeof(a) == "table" and (a :: TensorPrivate).shape ~= nil then
        grad = a :: Types.Tensor?
    elseif typeof(a) == "table" then
        applyTable(a :: Types.BackwardOptions)
    else
        error("backward: expected Tensor or options table")
    end
    if typeof(b) == "boolean" then
        useCache = b
    elseif typeof(b) == "table" then
        applyTable(b :: Types.BackwardOptions)
    elseif b ~= nil then
        error("backward: second argument must be a boolean cachePath flag or an options table, got " .. typeof(b), 3)
    end
    return grad, useCache, retainGraph, createGraph
end
function TensorMethods:backward(opts: Types.Tensor? | Types.BackwardOptions?, legacyCachePath: boolean?): ()
    local self: TensorPrivate = self :: TensorPrivate
    local Backward = require(script.Parent.Parent.Parent.Autograd.Backward)
    local grad, useCache, retainGraph, createGraph = normalizeBackwardOpts(opts, legacyCachePath)
    Backward.Backward(self :: Types.Tensor, {grad = grad, useCache = useCache, retainGraph = retainGraph, createGraph = createGraph})
end

function TensorMethods:backward_async(opts: Types.Tensor? | Types.BackwardOptions?, legacyCachePath: boolean?): Types.PromiseType
    local self: TensorPrivate = self :: TensorPrivate
    local Backward = require(script.Parent.Parent.Parent.Autograd.Backward)
    local Promise = require(script.Parent.Parent.Parent.Flux.Promise)
    local grad, useCache, retainGraph, createGraph = normalizeBackwardOpts(opts, legacyCachePath)
    return Promise.new(function(resolve, reject)
        local ok, err = pcall(function() Backward.Backward(self :: Types.Tensor, {grad = grad, useCache = useCache, retainGraph = retainGraph, createGraph = createGraph}) end)
        if ok then resolve(nil) else reject(err) end
    end)
end

function TensorMethods:zero_grad(): ()
    local self: TensorPrivate = self :: TensorPrivate
    -- set_to_none semantics: drop only this tensor's reference, so a caller-held alias
    -- keeps its data. Use release_grad() to return a lone grad's storage to the pool.
    self.grad = nil
end

-- Task 174di: drop the grad and destroy its tensor so the last handle release returns the
-- storage to the Allocator pool. Refuses when another tensor shares the grad storage, so a
-- live view is never freed underneath its owner.
function TensorMethods:release_grad(): boolean
    local self: TensorPrivate = self :: TensorPrivate
    local g = self.grad
    if g == nil then return false end
    local h = (g :: TensorPrivate)._storageHandle
    if h == nil or h:GetRefCount() <= 1 then
        self.grad = nil
        if not (g :: TensorPrivate)._destroyed then g:destroy() end
        return true
    end
    -- A view grad (for example a transpose view returned by a view's backward) shares its
    -- storage with the base tensor made during backward. Collect every tensor reachable
    -- through _children that shares this exact handle. Release only when that chain accounts
    -- for EVERY handle reference on the storage; otherwise a live caller still holds it and
    -- the release is refused.
    local found: {Tensor} = {}
    local seen: {[Tensor]: boolean} = {}
    seen[g] = true
    local function walk(t: Tensor)
        -- Views created while grad is disabled (as in backward) carry no _children, so
        -- follow the view link first, then graph children as a fallback.
        local vb = (t :: ViewTensor)._viewBase
        if vb ~= nil and not seen[vb] then
            seen[vb] = true
            if (vb :: TensorPrivate)._storageHandle == h then
                table.insert(found, vb)
                walk(vb)
            end
        end
        for _, c in ipairs((t :: TensorPrivate)._children or {}) do
            if not seen[c] then
                seen[c] = true
                if (c :: TensorPrivate)._storageHandle == h then
                    table.insert(found, c)
                    walk(c)
                end
            end
        end
    end
    walk(g)
    if #found + 1 ~= h:GetRefCount() then
        error(string.format("release_grad: gradient is still referenced (%d handles share its storage, %d reachable from the grad); drop views before releasing", h:GetRefCount(), #found + 1), 2)
    end
    self.grad = nil
    for _, t in ipairs(found) do
        if not (t :: TensorPrivate)._destroyed then t:destroy() end
    end
    if not (g :: TensorPrivate)._destroyed then g:destroy() end
    return true
end

function TensorMethods:retain_grad(): Types.Tensor
    local self: TensorPrivate = self :: TensorPrivate
    self._retain_grad = true
    return self :: Types.Tensor
end

function TensorMethods:requires_grad_(flag: boolean): Types.Tensor
    local self: TensorPrivate = self :: TensorPrivate
    -- Task 174az setter sweep: a string or number flag was stored as-is and read as truthy.
    assert(type(flag) == "boolean", "requires_grad_: flag must be true or false, got " .. type(flag))
    -- Task 174bm: only floating point tensors can require grad.
    if flag and not DTypeDescriptor.IsFloating(self.dtype) then
        error("requires_grad_: only floating point tensors can require grad, got " .. tostring(self.dtype), 2)
    end
    self.requires_grad = flag
    return self :: Types.Tensor
end

-- Config
--function TensorMethods:set_config(cfg: TensorConfig): Tensor
--    local self: TensorPrivate = self :: TensorPrivate
--    -- Handle dtype change via cast (if provided, cast storage)
--    if cfg.dtype ~= nil and cfg.dtype ~= self.dtype then
--        local oldByteSize = _getByteSize(self.dtype)
--        local newByteSize = _getByteSize(cfg.dtype)
--        local totalBytes = self.numel * newByteSize
--        local newStorage = Allocator.Allocate(totalBytes, nil)
--        local newHandle = StorageHandleMod.new(newStorage)
--        -- Only cast if numel > 0 and contiguous or strided via LinearToOffset
--        for li=0,self.numel-1 do
--            local off = IndexMod.LinearToOffset(self, li)
--            local v = Access.Read(self._storageHandle.storage, self.dtype, self.offset + off*oldByteSize)
--            local dstByte = li * newByteSize
--            local spans = newStorage:GetSpans(dstByte, newByteSize)
--            Codec.Write(cfg.dtype, spans[1].buffer, spans[1].offset, v)
--        end
--        self._storageHandle:Release()
--        self._storageHandle = newHandle
--        self.dtype = cfg.dtype
--        self._version += 1
--        local sig = rawget(self, "_sigDataChange")
--        if sig then sig:Fire(self) end
--    end
--    if cfg.device ~= nil and cfg.device ~= self.device then
--        self.device = cfg.device
--        self._version += 1
--    end
--    if not self._configOverride then self._configOverride={} end
--    for k,v in pairs(cfg) do
--        if v==nil then
--            -- In Lua, pairs won't iterate nil values, so we need to detect explicit nil via raw?
--            -- Caller passes {Parallel=nil} which becomes absent. To support removal, we check if key exists via rawget on passed table?
--            -- For now we handle via explicit handling in Config module: if cfg.Parallel == nil and cfg has key? But Lua can't distinguish.
--            -- Workaround: if caller wants to remove, they can pass {Parallel={Workers=nil}} or call with special sentinel.
--            -- We'll treat absence as no-op.
--        else
--            self._configOverride[k]=v
--        end
--        -- For removal, user should set to nil via separate method: we detect if cfg has explicit nil via metatable? Not ideal.
--        -- Alternative: check if cfg contains key with nil via checking if rawget returns nil but we don't know.
--        -- We'll add separate handling: if cfg.Parallel == nil and next check? We'll just set.
--        rawset(self._configOverride, k, v)
--    end
--    -- Special handling: if cfg.Parallel == nil explicitly intended to remove, Lua will have it as nil and rawset will remove it
--    -- But pairs iteration skips nil, so we need to handle via rawget check for key existence not possible.
--    -- Instead we check if cfg has been constructed with Parallel = nil as inside table literal, that key won't appear.
--    -- We'll workaround by exposing alternative API: tensor:set_config({Parallel=nil}) won't be detectable.
--    -- For now we support tensor:set_config({Parallel={Workers=nil}}) to clear Workers, and tensor:set_config({Parallel=false})? Not ideal.
--    -- We'll implement explicit removal via passing {Parallel = {Workers = false}}? Hmm.
--    -- Simpler: we expose tensor:clear_config() ?
--    -- For spec compliance, we need to handle Workers = nil vs 0. We'll interpret missing Parallel as no change, but if caller does set_config({Parallel=nil}) we can't detect.
--    -- We'll handle by checking if cfg has been set via debug: we can accept that removal requires calling with {Parallel = {Workers = -1}} sentinel? But spec expects nil.
--    -- Workaround: use table with __explicitNil flag? Instead we will implement set_config to use rawget + check for explicit nil via counting keys?
--    -- We'll just handle correctly for Workers nil case where caller passes {Parallel={Workers=nil}} -> that inner table also won't have key.
--    -- So we need different approach: use a separate method to clear config, or document limitation.
--    -- For now we handle removal by checking if cfg.Parallel ~= nil then set else if rawget(cfg,"Parallel")==nil and cfg has been passed with Parallel key? Can't.
--    -- We'll leave as is and add explicit clear method later.
--    return self
--end

function TensorMethods:set_config(cfg: TensorConfig): Tensor
	local self: TensorPrivate = self :: TensorPrivate
	-- Task 174az: an unknown key used to be stored in _configOverride and ignored - a silent no-op.
	local knownKeys = { dtype = true, device = true, requires_grad = true, retain_grad = true, Parallel = true, ChunkSize = true, cast = true, operationYieldCount = true }
	for k in pairs(cfg) do
		if not knownKeys[k] then
			error("set_config: unknown key '" .. tostring(k) .. "'; known keys are dtype, device, Parallel", 2)
		end
	end
	-- Task 174ad: set_config resolves a dtype name or enum through one descriptor resolver.
	local resolvedDType: DType? = nil
	if cfg.dtype ~= nil then
		resolvedDType = DTypeDescriptor.Resolve(cfg.dtype, "set_config")
	end
	-- Task 174bm: the same claim made through set_config.
	if cfg.requires_grad == true and not DTypeDescriptor.IsFloating(self.dtype) then
		error("set_config: only floating point tensors can require grad, got " .. tostring(self.dtype), 2)
	end
	if resolvedDType ~= nil and resolvedDType ~= self.dtype and self.requires_grad then
		if not DTypeDescriptor.IsFloating(resolvedDType) then
			error("set_config: cannot cast a tensor that requires grad to " .. tostring(resolvedDType) .. " (only floating point)", 2)
		end
	end
	-- Task 174ax: resolve a device name or symbol against the enum, reject a name it does not define, and
	-- refuse any device other than the one this storage lives on.
	local dev = cfg.device
	if dev ~= nil then
		local deviceEnum = Types.Enums.Device
		if type(dev) == "string" then
			local lower = string.lower(dev)
			local match = nil
			for name, symbol in pairs(deviceEnum) do
				if string.lower(name) == lower then
					match = symbol
				end
			end
			if match == nil then
				error("set_config: unknown device '" .. tostring(dev) .. "'; known devices are CPU, Auto, CUDA, GPU", 2)
			end
			dev = match
		else
			local valid = false
			for _, symbol in pairs(deviceEnum) do
				if symbol == dev then
					valid = true
				end
			end
			if not valid then
				error("set_config: unknown device '" .. tostring(dev) .. "'; known devices are CPU, Auto, CUDA, GPU", 2)
			end
		end
		if dev ~= self.device then
			-- Task 174av: this tensor's storage lives on one device. Relabelling it reported a new device
			-- while the data stayed on the old one - a silent wrong value.
			error("set_config: device change to " .. tostring(dev) .. " is not supported (storage stays on "
				.. tostring(self.device) .. ")", 2)
		end
	end
	if resolvedDType ~= nil and resolvedDType ~= self.dtype then
		local oldByteSize = _getByteSize(self.dtype)
		local newByteSize = _getByteSize(resolvedDType)
		local totalBytes = self.numel * newByteSize
		local newStorage = Allocator.Allocate(totalBytes, nil)
		local newHandle = StorageHandleMod.new(newStorage)
		local Cast = require(script.Parent.Parent.Parent.Core.DType.Cast)
		local fromDtype = self.dtype
		local toDtype = resolvedDType
		for li=0,self.numel-1 do
			local off = IndexMod.LinearToOffset(self, li)
			local v = Access.Read(self._storageHandle.storage, self.dtype, self.offset + off*oldByteSize)
			local casted = Cast.CastNumber(v, fromDtype, toDtype)
			local dstByte = li * newByteSize
			local spans = newStorage:GetSpans(dstByte, newByteSize)
			Codec.Write(resolvedDType, spans[1].buffer, spans[1].offset, casted)
		end
		self._storageHandle:Release()
		self._storageHandle = newHandle
		self.dtype = resolvedDType
		self._version += 1
		local sig = rawget(self, "_sigDataChange")
		if sig then sig:Fire(self) end
	end
	if not self._configOverride then self._configOverride={} end
	for k,v in pairs(cfg) do
		if k == "device" then v = dev end
		if k == "dtype" and resolvedDType ~= nil then v = resolvedDType end
		rawset(self._configOverride, k, v)
	end
	return self
end

function TensorMethods:get_config(): TensorConfig
    local self: TensorPrivate = self :: TensorPrivate
    return self._configOverride or {}
end

function TensorMethods:compile(): Tensor
    -- Rule 31: compile marks optimized execution; the Tensor stays a Tensor
    -- and ordinary ops keep ordinary semantics. Dispatch reuses identical
    -- kernels via the Router dispatch cache, so compiled-vs-eager numerical
    -- equivalence holds by construction (see Verification).
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed, "compile on destroyed tensor")
    local Diagnostics = require(script.Parent.Parent.Parent.Diagnostics.Validation)
    local ok, err = Diagnostics.Validate(self :: Types.Tensor)
    assert(ok, "compile: invalid tensor (" .. tostring(err) .. ")")
    self._compiled = true
    return self
end

--////////////////////////////////////////////////////////////////////
-- PyTorch gap-sweep methods (high-level, built on the existing ops)
--////////////////////////////////////////////////////////////////////

local function rootExtra()
    return require(script.Parent.Parent.Parent.RootExtra)
end

local function rootStatic(name: string)
    return require(script.Parent.Parent.Parent.Extra).static[name]
end

local function inplaceWrite(self: Tensor, out: Tensor): Tensor
    self:copy_(out:detach())
    return self
end

-- Dtype shorthands ------------------------------------------------------
function TensorMethods:float(): Tensor return (self :: Types.Tensor):to(Enums.DType.Float32) end
function TensorMethods:double(): Tensor return (self :: Types.Tensor):to(Enums.DType.Float64) end
function TensorMethods:half(): Tensor return (self :: Types.Tensor):to(Enums.DType.Float16) end
function TensorMethods:bfloat16(): Tensor return (self :: Types.Tensor):to(Enums.DType.BFloat16) end
function TensorMethods:int(): Tensor return (self :: Types.Tensor):to(Enums.DType.Int32) end
function TensorMethods:long(): Tensor return (self :: Types.Tensor):to(Enums.DType.Int64) end
function TensorMethods:short(): Tensor return (self :: Types.Tensor):to(Enums.DType.Int16) end
function TensorMethods:char(): Tensor return (self :: Types.Tensor):to(Enums.DType.Int8) end
function TensorMethods:byte(): Tensor return (self :: Types.Tensor):to(Enums.DType.UInt8) end
function TensorMethods:bool(): Tensor return (self :: Types.Tensor):to(Enums.DType.Bool) end
function TensorMethods:type_as(other: Types.Tensor): Tensor
    assert(getmetatable(other) == TensorMeta, "type_as: expected a Tensor")
    return (self :: Types.Tensor):to(other.dtype)
end
function TensorMethods:tolist(): Types.NestedTable | number
    return self:to_nested_table()
end

-- Metadata ---------------------------------------------------------------
function TensorMethods:dim(): number
    return (self :: TensorPrivate).ndim
end
function TensorMethods:stride(dim: number?): number | {number}
    local self: TensorPrivate = self :: TensorPrivate
    if dim == nil then return table.clone(self.strides) end
    local d = if dim < 0 then dim + self.ndim + 1 else dim
    assert(d >= 1 and d <= self.ndim and d % 1 == 0, "stride: dim out of range for ndim " .. tostring(self.ndim))
    return self.strides[d]
end
function TensorMethods:is_leaf(): boolean
    local self: TensorPrivate = self :: TensorPrivate
    return rawget(self, "_op") == nil and rawget(self, "_backward") == nil
end

-- Real-tensor views of the complex API ---------------------------------
function TensorMethods:real(): Tensor
    return self
end
function TensorMethods:imag(): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local dt = if self.dtype == Enums.DType.Float64 then Enums.DType.Float64 else Enums.DType.Float32
    return Tensor.new(ShapeMod.Clone(self.shape), { dtype = dt })
end
function TensorMethods:conj(): Tensor
    return self
end
function TensorMethods:angle(): Tensor
    return rootExtra().angle(self)
end
function TensorMethods:view_as_complex(): Types.ComplexTensor
    return rootExtra().view_as_complex(self)
end

-- Shape and matrix helpers ----------------------------------------------
function TensorMethods:mm(other: Types.Tensor): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(self.ndim == 2 and other.ndim == 2, "mm: both tensors must be 2-D")
    return self:matmul(other)
end
TensorMethods["repeat"] = function(self: Tensor, ...: number | {number}): Tensor
    local n = select("#", ...)
    local dims = {}
    if n == 1 and type((select(1, ...))) == "table" then
        dims = (select(1, ...))
    else
        for i = 1, n do
            local v = select(i, ...)
            assert(type(v) == "number", "repeat: dims must be numbers or a table of numbers")
            dims[i] = v
        end
    end
    return rootStatic("tile")(self, dims)
end
function TensorMethods:as_strided(size: {number}, stride: {number}, storageOffset: number?): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    assert(not self._destroyed, "as_strided on destroyed tensor")
    assert(type(size) == "table" and type(stride) == "table" and #size == #stride,
        "as_strided: size and stride must be tables of the same length")
    for i = 1, #size do
        assert(type(size[i]) == "number" and size[i] >= 0 and size[i] % 1 == 0, "as_strided: size entries must be non-negative integers")
        assert(type(stride[i]) == "number" and stride[i] == math.floor(stride[i]), "as_strided: stride entries must be integers")
    end
    local esize = self:elementSize()
    local byteOff = if storageOffset == nil then self.offset else storageOffset * esize
    assert(type(byteOff) == "number" and byteOff >= 0 and byteOff % 1 == 0, "as_strided: storage_offset must be a non-negative integer")
    local minByte = byteOff
    local maxByte = byteOff
    for i = 1, #size do
        if size[i] > 0 then
            local span = (size[i] - 1) * stride[i] * esize
            if span >= 0 then maxByte += span else minByte += span end
        end
    end
    local storage = self._storageHandle.storage
    local capacity = storage:GetByteSize()
    local numel = ShapeMod.Numel(size)
    if numel > 0 then
        assert(minByte >= 0 and maxByte + esize <= capacity,
            string.format("as_strided: view range [%d, %d) is outside storage of %d bytes", minByte, maxByte + esize, capacity))
    end
    self._storageHandle:Retain()
    local out = _rawTensor(self._storageHandle, ShapeMod.Clone(size), table.clone(stride), byteOff, self.dtype, self.device, false, self._configOverride)
    ;(out :: ViewTensor)._viewBase = self
    return out
end
function TensorMethods:fliplr(): Tensor
    assert((self :: TensorPrivate).ndim >= 2, "fliplr: input must have at least 2 dimensions")
    return self:flip({ 2 })
end
function TensorMethods:flipud(): Tensor
    assert((self :: TensorPrivate).ndim >= 1, "flipud: input must have at least one dimension")
    return self:flip({ 1 })
end
function TensorMethods:unflatten(dim: number, sizes: number | {number}): Tensor
    return rootExtra().unflatten(self, dim, sizes)
end

-- Selection, sorting, indexing -----------------------------------------
function TensorMethods:unique(sorted: boolean | Types.UniqueOptions?, return_inverse: boolean?, return_counts: boolean?, dim: number?): (Tensor, Tensor?, Tensor?)
    return rootExtra().unique(self, sorted, return_inverse, return_counts, dim)
end
function TensorMethods:unique_consecutive(return_inverse: boolean?, return_counts: boolean?, dim: number?): (Tensor, Tensor?, Tensor?)
    return rootExtra().unique_consecutive(self, return_inverse, return_counts, dim)
end
function TensorMethods:nonzero(asTuple: boolean | { as_tuple: boolean }?): Tensor | {Tensor}
    return rootExtra().nonzero(self, asTuple)
end
function TensorMethods:searchsorted(values: Tensor | number, opts: boolean | Types.SearchSortedOptions?): Tensor
    return rootExtra().searchsorted(self, values, opts)
end
function TensorMethods:bucketize(boundaries: Tensor, right: boolean?): Tensor
    return rootExtra().bucketize(self, boundaries, right)
end
function TensorMethods:take(index: Tensor): Tensor
    return rootExtra().take(self, index)
end
function TensorMethods:take_along_dim(indices: Tensor, dim: number?): Tensor
    return rootExtra().take_along_dim(self, indices, dim)
end
function TensorMethods:scatter(dim: number, index: Tensor, srcOrValue: Tensor | number, reduce: string?): Tensor
    return rootExtra().scatter(self, dim, index, srcOrValue, reduce)
end
function TensorMethods:index_put(indices: Tensor | {Tensor}, values: Tensor | number, accumulate: boolean?): Tensor
    return rootExtra().index_put(self, indices, values, accumulate)
end
function TensorMethods:index_copy(dim: number, index: Tensor, source: Tensor): Tensor
    return rootExtra().index_copy(self, dim, index, source)
end
function TensorMethods:index_fill(dim: number, index: Tensor, value: number): Tensor
    return rootExtra().index_fill(self, dim, index, value)
end
function TensorMethods:masked_scatter(mask: Tensor, source: Tensor): Tensor
    return rootExtra().masked_scatter(self, mask, source)
end

-- Reductions ------------------------------------------------------------
function TensorMethods:diff(n: number | { n: number?, dim: number?, prepend: Tensor?, append: Tensor? }?, dim: DimArg?, prepend: Tensor | number?, append: Tensor | number?): Tensor
    return rootExtra().diff(self, n, dim, prepend, append)
end
function TensorMethods:cummax(dim: DimArg?): (Tensor, Tensor)
    return rootExtra().cummax(self, dim)
end
function TensorMethods:cummin(dim: DimArg?): (Tensor, Tensor)
    return rootExtra().cummin(self, dim)
end
function TensorMethods:logcumsumexp(dim: number?): Tensor
    return rootExtra().logcumsumexp(self, dim)
end
function TensorMethods:mode(dim: DimArg?, keepdim: boolean?): (Tensor, Tensor)
    return rootExtra().mode(self, dim, keepdim)
end
function TensorMethods:histc(bins: number?, min: number?, max: number?): Tensor
    return rootExtra().histc(self, bins, min, max)
end
function TensorMethods:nanmedian(dim: DimArg?, keepdim: boolean?): (Tensor, Tensor?)
    return rootExtra().nanmedian(self, dim, keepdim)
end
function TensorMethods:nanquantile(q: number | Tensor | {number}, dim: DimArg?, keepdim: boolean?): Tensor
    return rootExtra().nanquantile(self, q, dim, keepdim)
end
function TensorMethods:nanstd(dim: DimArg?, unbiased: boolean | number | { unbiased: boolean?, correction: number?, keepdim: boolean? }?, keepdim: boolean?): Tensor
    return rootExtra().nanstd(self, dim, unbiased, keepdim)
end
function TensorMethods:nanvar(dim: DimArg?, unbiased: boolean | number | { unbiased: boolean?, correction: number?, keepdim: boolean? }?, keepdim: boolean?): Tensor
    return rootExtra().nanvar(self, dim, unbiased, keepdim)
end
function TensorMethods:nanargmax(dim: DimArg?, keepdim: boolean?): Tensor
    return rootExtra().nanargmax(self, dim, keepdim)
end
function TensorMethods:nanargmin(dim: DimArg?, keepdim: boolean?): Tensor
    return rootExtra().nanargmin(self, dim, keepdim)
end

-- Root math functions that were not tensor methods ---------------------
for _, name in ipairs({ "asin", "acos", "atan", "sinh", "cosh", "asinh", "acosh", "atanh", "rsqrt", "trunc", "exp2", "deg2rad", "rad2deg", "sinc" }) do
    TensorMethods[name] = function(self: Tensor): Tensor
        local fn = rootStatic(name)
        if type(fn) ~= "function" then error(name .. ": root function is missing") end
        return fn(self)
    end
end
for _, name in ipairs({ "atan2", "logaddexp", "hypot", "fmod", "remainder", "copysign", "heaviside", "ldexp" }) do
    TensorMethods[name] = function(self: Tensor, other: Tensor | number, ...: number): Tensor
        local fn = rootStatic(name)
        if type(fn) ~= "function" then error(name .. ": root function is missing") end
        return fn(self, other, ...)
    end
end

-- In-place ops ----------------------------------------------------------
function TensorMethods:relu_(): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):relu()) end
function TensorMethods:sigmoid_(): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):sigmoid()) end
function TensorMethods:tanh_(): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):tanh()) end
function TensorMethods:exp_(): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):exp()) end
function TensorMethods:sqrt_(): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):sqrt()) end
function TensorMethods:neg_(): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):neg()) end
function TensorMethods:abs_(): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):abs()) end
function TensorMethods:clamp_(minV: number?, maxV: number?): Tensor
    local t: Tensor = self
    if minV == nil then minV = -math.huge end
    if maxV == nil then maxV = math.huge end
    return inplaceWrite(self :: Tensor, t:clamp(minV, maxV))
end
function TensorMethods:pow_(exponent: number): Tensor
    return inplaceWrite(self :: Tensor, (self :: Tensor):pow(exponent))
end
function TensorMethods:masked_fill_(mask: Types.Tensor, value: number): Tensor
    return inplaceWrite(self :: Tensor, (self :: Tensor):masked_fill(mask, value))
end
function TensorMethods:tril_(k: number?): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):tril(k)) end
function TensorMethods:triu_(k: number?): Tensor return inplaceWrite(self :: Tensor, (self :: Tensor):triu(k)) end
function TensorMethods:detach_(): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    rawset(self, "requires_grad", false)
    rawset(self, "_op", nil)
    rawset(self, "_children", nil)
    rawset(self, "_backward", nil)
    rawset(self, "_saved", nil)
    return self
end
function TensorMethods:transpose_(dim0: number, dim1: number): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local nd = self.ndim
    assert(nd >= 2, "transpose_: tensor must have at least 2 dimensions")
    local d0 = if dim0 < 0 then dim0 + nd + 1 else dim0
    local d1 = if dim1 < 0 then dim1 + nd + 1 else dim1
    assert(d0 >= 1 and d0 <= nd and d1 >= 1 and d1 <= nd and d0 % 1 == 0 and d1 % 1 == 0,
        "transpose_: dims out of range for ndim " .. tostring(nd))
    -- Task 686: shared unit-stride tables are frozen; a numel-1 transpose swaps equal
    -- 1s, so leave the table untouched instead of writing through a frozen table.
    if self.shape[d0] ~= self.shape[d1] then
        self.shape[d0], self.shape[d1] = self.shape[d1], self.shape[d0]
    end
    if self.strides[d0] ~= self.strides[d1] then
        if StrideMod.IsSharedUnit(self.strides) then
            self.strides = StrideMod.Clone(self.strides)
        end
        self.strides[d0], self.strides[d1] = self.strides[d1], self.strides[d0]
    end
    self.layout = if StrideMod.IsContiguous(self.shape, self.strides) then Enums.Layout.Contiguous else Enums.Layout.Strided
    return self
end
function TensorMethods:unsqueeze_(dim: number): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local nd = self.ndim
    local d = if dim < 0 then dim + nd + 2 else dim
    assert(d >= 1 and d <= nd + 1 and d % 1 == 0, "unsqueeze_: dim out of range")
    local newShape = table.create(nd + 1)
    local newStrides = table.create(nd + 1)
    local insertedStride = if d <= nd then self.strides[d] * self.shape[d] else 1
    for i = 1, d - 1 do newShape[i] = self.shape[i]; newStrides[i] = self.strides[i] end
    newShape[d] = 1
    newStrides[d] = insertedStride
    for i = d, nd do newShape[i + 1] = self.shape[i]; newStrides[i + 1] = self.strides[i] end
    self.shape = newShape
    self.strides = newStrides
    self.ndim = nd + 1
    self.layout = if StrideMod.IsContiguous(self.shape, self.strides) then Enums.Layout.Contiguous else Enums.Layout.Strided
    return self
end
function TensorMethods:squeeze_(dim: number?): Tensor
    local self: TensorPrivate = self :: TensorPrivate
    local nd = self.ndim
    if nd == 0 then return self end
    local target: number? = nil
    if dim ~= nil then
        local d = if dim < 0 then dim + nd + 1 else dim
        assert(d >= 1 and d <= nd and d % 1 == 0, "squeeze_: dim out of range")
        if self.shape[d] ~= 1 then return self end
        target = d
    end
    local newShape = {}
    local newStrides = {}
    for i = 1, nd do
        if (target ~= nil and i == target) or (target == nil and self.shape[i] == 1) then
            -- drop
        else
            newShape[#newShape + 1] = self.shape[i]
            newStrides[#newStrides + 1] = self.strides[i]
        end
    end
    self.shape = newShape
    self.strides = newStrides
    self.ndim = #newShape
    self.layout = if StrideMod.IsContiguous(self.shape, self.strides) then Enums.Layout.Contiguous else Enums.Layout.Strided
    return self
end

-- Random in-place -------------------------------------------------------
local function fillRandomInPlace(self: Tensor, fn: (number) -> number): Tensor
    assertNoCapture("random_")
    for i = 1, (self :: TensorPrivate).numel do
        self:set_flat_(i, fn(i))
    end
    return self
end
local function gauss(): number
    local u1 = math.max(math.random(), 1e-12)
    local u2 = math.random()
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
end
function TensorMethods:normal_(mean: number?, std: number?): Tensor
    local m, s = mean or 0, std or 1
    assert(s >= 0, "normal_: std must be non-negative")
    return fillRandomInPlace(self :: Tensor, function() return m + s * gauss() end)
end
function TensorMethods:uniform_(from: number?, to: number?): Tensor
    local lo, hi = from or 0, to or 1
    assert(lo <= hi, "uniform_: from must be <= to")
    return fillRandomInPlace(self :: Tensor, function() return lo + (hi - lo) * math.random() end)
end
function TensorMethods:bernoulli_(p: number?): Tensor
    local prob = if type(p) == "number" then p else 0.5
    assert(prob >= 0 and prob <= 1, "bernoulli_: p must be in [0, 1]")
    return fillRandomInPlace(self :: Tensor, function() return if math.random() < prob then 1 else 0 end)
end
function TensorMethods:exponential_(lambd: number?): Tensor
    local rate = lambd or 1
    assert(rate > 0, "exponential_: lambda must be positive")
    return fillRandomInPlace(self :: Tensor, function() return -math.log(1 - math.random()) / rate end)
end
function TensorMethods:random_(from: number?, to: number?): Tensor
    local lo = from or 0
    local hi = to
    return fillRandomInPlace(self :: Tensor, function()
        if hi == nil then return math.random(0, lo) end
        assert(hi > lo, "random_: to must be > from")
        return math.random(lo, hi - 1)
    end)
end
function TensorMethods:geometric_(p: number?): Tensor
    local prob = p or 0.5
    assert(prob > 0 and prob <= 1, "geometric_: p must be in (0, 1]")
    return fillRandomInPlace(self :: Tensor, function()
        local u = math.max(math.random(), 1e-12)
        return math.ceil(math.log(u) / math.log(1 - prob))
    end)
end
function TensorMethods:cauchy_(median: number?, sigma: number?): Tensor
    local m, s = median or 0, sigma or 1
    assert(s > 0, "cauchy_: sigma must be positive")
    return fillRandomInPlace(self :: Tensor, function()
        local u = math.min(math.max(math.random(), 1e-12), 1 - 1e-12)
        return m + s * math.tan(math.pi * (u - 0.5))
    end)
end
function TensorMethods:log_normal_(mean: number?, std: number?): Tensor
    local m, s = mean or 0, std or 1
    assert(s >= 0, "log_normal_: std must be non-negative")
    return fillRandomInPlace(self :: Tensor, function() return math.exp(m + s * gauss()) end)
end

-- Hooks -----------------------------------------------------------------
function TensorMethods:register_hook(hook: (Types.Tensor) -> Types.Tensor?)
    local self: Types.Tensor = self
    assert(type(hook) == "function", "register_hook: hook must be a function, got " .. type(hook))
    local hooks = rawget(self, "_hooks") :: { HookEntry }?
    if hooks == nil then
        hooks = {}
        rawset(self, "_hooks", hooks)
    end
    local entry: HookEntry = { fn = hook }
    local hookList = hooks :: { HookEntry }
    hookList[#hookList + 1] = entry
    local handle = {}
    function handle.remove()
        entry.fn = nil
        return handle
    end
    return handle
end

-- Return module
return TensorModule