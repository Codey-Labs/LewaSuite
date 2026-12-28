--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Flow  custom-element tensors (v2)
--
-- A Flow definition names a custom element type T and how tensors of T
-- behave. Resolution order for every op: config.operations -> native
-- metamethod (only with metamethodAttempt) -> numeric fallback through
-- elementToNumber / elementConstructor.
--
-- Constructors (all on a Flow instance):
--   :new(data, shape?, requires_grad?)  nested table (shape inferred),
--        flat table, number fill, existing LewaTorch.Tensor, or FlowTensor
--   :wrap(flatElements, shape)          elements already built
--   :zeros/:ones/:full(shape, v)        use config.zero/one when given
--   :tensor(t)                          wrap a LewaTorch.Tensor
--
-- Registry: Flow.New / Flow.Get / Flow.Exists / Flow.List / Flow.Destroy.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local FlowTensor = require(script.Parent.FlowTensor)

local Flow = {}
Flow.__index = Flow

local CREATE = table.create

-- One runtime Flow instance has one custom element type T; the registry
-- stores instances with that type erased as Elem.
type Elem = Types.RuntimeValue
type AnyFlow = Types.FlowInstance<Elem>
type FT = Types.FlowTensor<Elem>
type Input = Types.FlowInput<Elem>
type TensorLike = { shape: Types.Shape, numel: number, to_table: () -> {number} }
type FlowTensorNode = FT & { _flow: AnyFlow }

local registry: {[string]: AnyFlow} = {}

local function identityElement(n: number): Elem
	return n
end

local function identityNumber(x: Elem): number
	if typeof(x) == "number" then return x end
	error("Flow: config.elementToNumber is required for non-numeric elements", 3)
end

local function copyValue(v: Elem): Elem
	if typeof(v) == "table" then
		local out: {[Elem]: Elem} = {}
		for k, x in pairs(v :: {[Elem]: Elem}) do out[k] = copyValue(x) end
		return out
	end
	return v
end

local function prepare(config: Types.FlowConfig<Elem>): Types.FlowConfig<Elem>
	assert(typeof(config) == "table", "Flow.New needs a config table")
	local cfg = table.clone(config) :: Types.FlowConfig<Elem>
	cfg.elementConstructor = cfg.elementConstructor or identityElement
	cfg.elementToNumber = cfg.elementToNumber or identityNumber
	if cfg.differentiable == nil then cfg.differentiable = true end
	return cfg
end

local function numelOf(shape: Types.Shape): number
	if typeof(shape) ~= "table" then
		error("Flow: shape must be a table of non-negative integers, got " .. typeof(shape), 3)
	end
	local n = 1
	for i = 1, #shape do
		local d = shape[i]
		if type(d) ~= "number" or d ~= d or d == math.huge or d == -math.huge or d < 0 or d ~= math.floor(d) then
			error("Flow: shape entry " .. i .. " must be a non-negative integer, got " .. tostring(d), 3)
		end
		n *= d
	end
	return n
end

local function isTensor(v: Elem): boolean
	if typeof(v) ~= "table" then return false end
	return rawget(v, "shape") ~= nil and rawget(v, "numel") ~= nil
		and rawget(v, "elements") == nil and typeof((v :: TensorLike).to_table) == "function"
end

local function isFlowTensor(v: Elem): boolean
	return typeof(v) == "table" and rawget(v, "elements") ~= nil and rawget(v, "_flow") ~= nil
end

-- Infer shape from a nested array; returns shape and the flat element list.
local function infer(data: {Elem}): (Types.Shape, {Elem})
	local shape: {number} = {}
	local cur: {Elem} = data
	while true do
		local n = #cur
		assert(n > 0, "Flow:new needs a non-empty array")
		local first = cur[1]
		local childIsArray = typeof(first) == "table" and #(first :: {Elem}) > 0 and rawget(first, "shape") == nil
		if not childIsArray then
			table.insert(shape, n)
			return shape, cur
		end
		local row1 = first :: {Elem}
		local len = #row1
		for i = 2, n do
			local c = cur[i]
			if typeof(c) ~= "table" or #(c :: {Elem}) ~= len or rawget(c, "shape") ~= nil then
				error("Flow:new: ragged nested table (first row has " .. len .. " items, row " .. i .. " does not)", 3)
			end
		end
		table.insert(shape, n)
		local innerFirst = row1[1]
		local innerIsArray = typeof(innerFirst) == "table" and #(innerFirst :: {Elem}) > 0 and rawget(innerFirst, "shape") == nil
		local flat: {Elem} = CREATE(n * len)
		local k = 0
		for i = 1, n do
			local row = cur[i] :: {Elem}
			for j = 1, len do
				k += 1
				flat[k] = row[j]
			end
		end
		if not innerIsArray then
			table.insert(shape, len)
			return shape, flat
		end
		cur = flat
	end
end

local function flattenAll(v: Elem, out: {Elem})
	if typeof(v) == "table" then
		local items = v :: {Elem}
		for i = 1, #items do flattenAll(items[i], out) end
	else
		table.insert(out, v)
	end
end

-- Registry -----------------------------------------------------------
function Flow.New<T>(name: string, config: Types.FlowConfig<T>): Types.FlowInstance<T>
	assert(typeof(name) == "string" and name ~= "", "Flow.New needs a name")
	assert(not registry[name], "Flow exists: " .. name .. " (call Flow.Destroy first)")
	local f = setmetatable({ name = name, config = prepare(config :: Types.FlowConfig<Elem>) }, Flow) :: AnyFlow
	registry[name] = f
	return f :: Types.FlowInstance<T>
end

function Flow.Get(name: string): AnyFlow?
	return registry[name]
end

function Flow.Exists(name: string): boolean
	return registry[name] ~= nil
end

function Flow.Destroy(name: string): ()
	registry[name] = nil
end

function Flow.List(): {string}
	local out: {string} = {}
	for k in pairs(registry) do table.insert(out, k) end
	table.sort(out)
	return out
end

-- Config helpers -----------------------------------------------------
local function zeroOf(self: AnyFlow): Elem
	local cfg = self.config
	if cfg.zero ~= nil then return copyValue(cfg.zero) end
	return cfg.elementConstructor(0)
end

local function oneOf(self: AnyFlow): Elem
	local cfg = self.config
	if cfg.one ~= nil then return copyValue(cfg.one) end
	return cfg.elementConstructor(1)
end

local function box(self: AnyFlow, v: Elem): Elem
	if typeof(v) == "number" then return self.config.elementConstructor(v) end
	if typeof(v) == "table" then return copyValue(v) end
	return v
end

local function build(self: AnyFlow, shape: Types.Shape, elems: {Elem}, requires_grad: boolean?): FT
	return FlowTensor.fromElements(self, shape, elems, requires_grad == true)
end

-- Constructors -------------------------------------------------------
Flow.zeros = function(self: AnyFlow, shape: Types.Shape, requires_grad: boolean?): FT
	local n = numelOf(shape)
	local els: {Elem} = CREATE(n)
	for i = 1, n do els[i] = zeroOf(self) end
	return build(self, table.clone(shape), els, requires_grad)
end

Flow.ones = function(self: AnyFlow, shape: Types.Shape, requires_grad: boolean?): FT
	local n = numelOf(shape)
	local els: {Elem} = CREATE(n)
	for i = 1, n do els[i] = oneOf(self) end
	return build(self, table.clone(shape), els, requires_grad)
end

Flow.full = function(self: AnyFlow, shape: Types.Shape, value: Elem, requires_grad: boolean?): FT
	local n = numelOf(shape)
	local els: {Elem} = CREATE(n)
	for i = 1, n do els[i] = box(self, value) end
	return build(self, table.clone(shape), els, requires_grad)
end

Flow.wrap = function(self: AnyFlow, elems: {Elem}, shape: Types.Shape): FT
	return FlowTensor.wrap(self, elems, shape)
end

Flow.tensor = function(self: AnyFlow, t: Types.Tensor): FT
	assert(isTensor(t), "Flow:tensor needs a LewaTorch.Tensor")
	local nums = t:to_table()
	local n = #nums
	local els: {Elem} = CREATE(n)
	local cfg = self.config
	local numeric = typeof(cfg.elementConstructor(0)) == "number"
	for i = 1, n do
		els[i] = if numeric then nums[i] else cfg.elementConstructor(nums[i])
	end
	return build(self, table.clone(t.shape), els, false)
end

Flow.new = function(self: AnyFlow, data: Input, shape: Types.Shape?, requires_grad: boolean?): FT
	local cfg = self.config
	if typeof(data) == "number" then
		local shp = shape or { 1 }
		local n = numelOf(shp)
		local els: {Elem} = CREATE(n)
		local v = cfg.elementConstructor(data)
		for i = 1, n do els[i] = copyValue(v) end
		return build(self, table.clone(shp), els, requires_grad)
	end
	if isFlowTensor(data) then
		local d = data :: FlowTensorNode
		assert(d._flow == self, "Flow:new: FlowTensor belongs to a different flow")
		return d:clone()
	end
	if isTensor(data) then
		local t = data :: Types.Tensor
		local nums = t:to_table()
		local tshape = table.clone(t.shape)
		if shape ~= nil then
			assert(#shape == #tshape, "Flow:new shape rank mismatch")
			for d = 1, #shape do assert(shape[d] == tshape[d], "Flow:new shape mismatch") end
		end
		local n = #nums
		local els: {Elem} = CREATE(n)
		local numeric = typeof(cfg.elementConstructor(0)) == "number"
		for i = 1, n do
			els[i] = if numeric then nums[i] else cfg.elementConstructor(nums[i])
		end
		return build(self, tshape, els, requires_grad)
	end
	if typeof(data) ~= "table" then
		-- Scalar fill of a non-number T (Vector3, CFrame, ...).
		local shp = shape or { 1 }
		local n = numelOf(shp)
		local els: {Elem} = CREATE(n)
		for i = 1, n do els[i] = copyValue(data) end
		return build(self, table.clone(shp), els, requires_grad)
	end
	local dataArr = data :: {Elem}
	local shp: Types.Shape
	local raw: {Elem}
	if shape ~= nil then
		shp = table.clone(shape)
		local numel = numelOf(shp)
		if #dataArr == numel then
			raw = dataArr
		else
			local flat: {Elem} = {}
			flattenAll(data, flat)
			assert(#flat == numel, "Flow:new: data has " .. #flat .. " values, shape " .. table.concat(shp, "x") .. " needs " .. numel)
			raw = flat
		end
	else
		shp, raw = infer(dataArr)
	end
	local n = numelOf(shp)
	local els: {Elem} = CREATE(n)
	for i = 1, n do els[i] = box(self, raw[i]) end
	return build(self, shp, els, requires_grad)
end

-- Op dispatch (kept for callers that resolve an op by name).
Flow.resolveOp = function(self: AnyFlow, opName: string, a: Elem, b: Elem?): FT | Elem
	local ops = self.config.operations
	local custom = if ops ~= nil then (ops :: {[string]: Elem})[opName] else nil
	if typeof(custom) == "function" then return (custom :: (Elem, Elem) -> Elem)(a, b) end
	local wrapped = FlowTensor.wrap(self, { a }, { 1 })
	return FlowTensor.op(wrapped, opName, b)
end

return Flow
