--!strict
--!optimize 2
-- Schema object: public properties, chain methods, common wrappers, and the
-- private weak table that stores each schema's spec and cached checker.
local Compile = require(script.Parent.Compile)
local Issues = require(script.Parent.Issues)
local Types = require(script.Parent.Parent.Types.Shared)

--=====================
--// SETUP
--=====================

local PublicMethods, PrivateMethods = {}, {}
local PublicAPI, PrivateAPI = { __index = PublicMethods }, { __index = PrivateMethods }

--=====================
--// TYPES
--=====================

type Public = {
	Description: string?,
}

type Private = {
	Spec: Compile.Spec,
	Checker: Compile.Checker?,
}

export type Schema = typeof(setmetatable({} :: Public, PublicAPI))
type SchemaPrivate = typeof(setmetatable({} :: Private, PrivateAPI))

local Private = setmetatable({} :: { [Schema]: SchemaPrivate }, { __mode = "k" })

local Exposed = {}

--=====================
--// LOCALS
--=====================

local type = type
local typeof = typeof
local pairs = pairs
local pcall = pcall
local select = select
local error = error
local tostring = tostring
local tableClone = table.clone
local tableCreate = table.create
local tableFreeze = table.freeze
local mathMax = math.max
local mathMin = math.min
local stringMatch = string.match
local HUGE = math.huge

local function buildError(message: string): ()
	error("LewaSchema: " .. message, 3)
end

local function getSpec(schema: Schema): Compile.Spec
	return Private[schema].Spec
end

local function isSchema(value: Types.Value): boolean
	if type(value) ~= "table" then
		return false
	end
	return Private[value :: Schema] ~= nil
end

local function checkSchema(value: Types.Value): Schema
	if not isSchema(value) then
		error("LewaSchema: Expected a schema. Call the type first, for example String().", 3)
	end
	return value :: Schema
end

local function isFiniteNumber(value: Types.Value): boolean
	if type(value) ~= "number" then
		return false
	end
	local numberValue = value :: number
	return numberValue == numberValue and numberValue ~= HUGE and numberValue ~= -HUGE
end

local function cloneFields(fields: { [string]: Types.SchemaRef }): { [string]: Types.SchemaRef }
	local copy: { [string]: Types.SchemaRef } = {}
	for name, schema in pairs(fields) do
		copy[name] = schema
	end
	return copy
end

local function cloneSpec(schema: Schema): Compile.Spec
	return tableClone(getSpec(schema))
end

local hooks: Compile.Hooks

local function getChecker(schema: Schema): Compile.Checker
	local priv = Private[schema]
	local checker = priv.Checker
	if checker == nil then
		checker = Compile.build(priv.Spec, hooks)
		priv.Checker = checker
	end
	return checker
end

local function resolveLazy(schema: Schema): Schema
	local spec = getSpec(schema)
	local inner = spec.LazyInner
	if inner ~= nil then
		return inner :: Schema
	end
	local lazyFn = spec.Lazy
	if lazyFn == nil then
		buildError("Lazy schema is missing its function.")
	end
	local raw = (lazyFn :: () -> Types.Value)()
	if not isSchema(raw) then
		buildError("Lazy function must return a schema.")
	end
	local innerSchema = raw :: Schema
	spec.LazyInner = innerSchema
	return innerSchema
end

local function allowsNil(schema: Schema, seen: { [Schema]: boolean }?): boolean
	local spec = getSpec(schema)
	if spec.HasDefault == true or spec.Nullable == true then
		return true
	end
	local kind = spec.Kind
	if kind == "Union" then
		local branches = spec.Branches
		if branches == nil then
			return false
		end
		local guard = seen or {}
		for i = 1, #branches do
			if allowsNil(branches[i] :: Schema, guard) then
				return true
			end
		end
		return false
	elseif kind == "Intersection" then
		local branches = spec.Branches
		if branches == nil or #branches == 0 then
			return false
		end
		local guard = seen or {}
		for i = 1, #branches do
			if not allowsNil(branches[i] :: Schema, guard) then
				return false
			end
		end
		return true
	elseif kind == "Lazy" then
		if spec.LazyRequired == true then
			return false
		end
		local guard = seen or {}
		if guard[schema] then
			return false
		end
		guard[schema] = true
		return allowsNil(resolveLazy(schema), guard)
	end
	return false
end

hooks = {
	Compile = function(schema: Types.SchemaRef): Compile.Checker
		return getChecker(schema :: Schema)
	end,
	Spec = function(schema: Types.SchemaRef): Compile.Spec
		return getSpec(schema :: Schema)
	end,
	AllowsNil = function(schema: Types.SchemaRef): boolean
		return allowsNil(schema :: Schema)
	end,
	CheckSchema = function(value: Types.Value): Types.SchemaRef
		return checkSchema(value)
	end,
}

--=====================
--// BOUND HELPERS
--=====================

local function assertFinite(value: number, labelText: string): number
	if type(value) ~= "number" then
		buildError(labelText .. " needs a number.")
	end
	local numberValue = value :: number
	if not isFiniteNumber(numberValue) then
		buildError(labelText .. " needs a finite number.")
	end
	return numberValue
end

local function assertNonNegativeInteger(value: number, labelText: string): number
	local numberValue = assertFinite(value, labelText)
	if numberValue < 0 or numberValue % 1 ~= 0 then
		buildError(labelText .. " needs a whole number of 0 or more.")
	end
	return numberValue
end

local function assertPositiveInteger(value: number, labelText: string): number
	local numberValue = assertFinite(value, labelText)
	if numberValue < 1 or numberValue % 1 ~= 0 then
		buildError(labelText .. " needs a whole number of 1 or more.")
	end
	return numberValue
end

local function setMinLen(spec: Compile.Spec, value: number, method: string): ()
	local lengthValue = assertNonNegativeInteger(value, method .. " length")
	local exact = spec.ExactLen
	if exact ~= nil and lengthValue > exact then
		buildError(method .. " cannot be above length.")
	end
	local max = spec.MaxLen
	if max ~= nil and lengthValue > max then
		buildError(method .. " cannot be above max.")
	end
	local current = spec.MinLen
	if current == nil or lengthValue > current then
		spec.MinLen = lengthValue
	end
end

local function setMaxLen(spec: Compile.Spec, value: number, method: string): ()
	local lengthValue = assertNonNegativeInteger(value, method .. " length")
	local exact = spec.ExactLen
	if exact ~= nil and lengthValue < exact then
		buildError(method .. " cannot be below length.")
	end
	local min = spec.MinLen
	if min ~= nil and lengthValue < min then
		buildError(method .. " cannot be below min.")
	end
	local current = spec.MaxLen
	if current == nil or lengthValue < current then
		spec.MaxLen = lengthValue
	end
end

local function setExactLen(spec: Compile.Spec, value: number): ()
	local lengthValue = assertNonNegativeInteger(value, "length")
	local min = spec.MinLen
	if min ~= nil and lengthValue < min then
		buildError("length cannot be below min.")
	end
	local max = spec.MaxLen
	if max ~= nil and lengthValue > max then
		buildError("length cannot be above max.")
	end
	spec.ExactLen = lengthValue
end

local function boundsSatisfiable(
	lower: number,
	lowerExclusive: boolean,
	upper: number,
	upperExclusive: boolean
): boolean
	if lower < upper then
		return true
	end
	if lower > upper then
		return false
	end
	return not lowerExclusive and not upperExclusive
end

local function setLowerBound(spec: Compile.Spec, value: number, exclusive: boolean, labelText: string): ()
	local bound = assertFinite(value, labelText)
	local lower = spec.Lower
	local lowerExclusive = spec.LowerExclusive == true
	if lower == nil or bound > lower or (bound == lower and exclusive and not lowerExclusive) then
		spec.Lower = bound
		spec.LowerExclusive = exclusive
		lower = bound
		lowerExclusive = exclusive
	end
	local upper = spec.Upper
	if upper ~= nil then
		local upperExclusive = spec.UpperExclusive == true
		if not boundsSatisfiable(lower :: number, lowerExclusive, upper, upperExclusive) then
			buildError(labelText .. " cannot be above max.")
		end
	end
end

local function setUpperBound(spec: Compile.Spec, value: number, exclusive: boolean, labelText: string): ()
	local bound = assertFinite(value, labelText)
	local upper = spec.Upper
	local upperExclusive = spec.UpperExclusive == true
	if upper == nil or bound < upper or (bound == upper and exclusive and not upperExclusive) then
		spec.Upper = bound
		spec.UpperExclusive = exclusive
		upper = bound
		upperExclusive = exclusive
	end
	local lower = spec.Lower
	if lower ~= nil then
		local lowerExclusive = spec.LowerExclusive == true
		if not boundsSatisfiable(lower, lowerExclusive, upper :: number, upperExclusive) then
			buildError(labelText .. " cannot be below min.")
		end
	end
end

local function vectorParts(kind: string, value: Types.Value, labelText: string): { number }
	if type(value) == "number" then
		local numberValue = assertFinite(value :: number, labelText)
		if kind == "Vector3" then
			return { numberValue, numberValue, numberValue }
		end
		return { numberValue, numberValue }
	end
	if typeof(value) ~= kind then
		buildError(labelText .. " needs a number or a " .. kind .. " for " .. kind .. " schemas.")
	end
	local vector = value :: Types.VectorLike
	local x = vector.X
	local y = vector.Y
	if not isFiniteNumber(x) or not isFiniteNumber(y) then
		buildError(labelText .. " needs finite vector parts.")
	end
	if kind == "Vector3" then
		local z = vector.Z
		if not isFiniteNumber(z) then
			buildError(labelText .. " needs finite vector parts.")
		end
		return { x, y, z :: number }
	end
	return { x, y }
end

local function setVectorBound(
	spec: Compile.Spec,
	kind: string,
	value: Types.Value,
	isMin: boolean,
	labelText: string
): ()
	local parts = vectorParts(kind, value, labelText)
	local count = #parts
	local current = if isMin then spec.VectorMin else spec.VectorMax
	local result = tableCreate(count)
	for i = 1, count do
		local part = parts[i]
		if current == nil then
			result[i] = part
		elseif isMin then
			result[i] = mathMax(current[i], part)
		else
			result[i] = mathMin(current[i], part)
		end
	end
	if isMin then
		spec.VectorMin = result
	else
		spec.VectorMax = result
	end
	local lower = spec.VectorMin
	local upper = spec.VectorMax
	if lower ~= nil and upper ~= nil then
		for i = 1, count do
			if lower[i] > upper[i] then
				buildError(labelText .. " cannot be above max.")
			end
		end
	end
end

local function setMagnitudeBounds(spec: Compile.Spec, minValue: number, maxValue: number?): ()
	local minMagnitude = assertFinite(minValue, "magnitude min")
	if minMagnitude < 0 then
		buildError("magnitude min cannot be negative.")
	end
	local existingMin = spec.MagnitudeMin
	if existingMin ~= nil and existingMin > minMagnitude then
		minMagnitude = existingMin
	end
	local maxMagnitude = spec.MagnitudeMax
	if maxValue ~= nil then
		local bound = assertFinite(maxValue, "magnitude max")
		if bound < 0 then
			buildError("magnitude max cannot be negative.")
		end
		if maxMagnitude == nil or bound < maxMagnitude then
			maxMagnitude = bound
		end
	end
	if maxMagnitude ~= nil and minMagnitude > maxMagnitude then
		buildError("magnitude min cannot be above max.")
	end
	spec.MagnitudeMin = minMagnitude
	spec.MagnitudeMax = maxMagnitude
end

local function makeRequiredSchema(schema: Schema): Schema
	local spec = getSpec(schema)
	local kind = spec.Kind
	if kind == "Union" or kind == "Intersection" then
		local branches = spec.Branches
		local clone = tableClone(spec)
		clone.Nullable = false
		if branches ~= nil then
			local requiredBranches = tableCreate(#branches)
			for i = 1, #branches do
				requiredBranches[i] = makeRequiredSchema(branches[i] :: Schema)
			end
			clone.Branches = requiredBranches
		end
		return Exposed.fromSpec(clone)
	elseif kind == "Lazy" then
		-- Do not resolve the lazy function while chaining. A self-referencing
		-- schema is not assigned yet. Mark the field required instead.
		local clone = tableClone(spec)
		clone.Nullable = false
		clone.LazyInner = nil
		clone.LazyRequired = true
		return Exposed.fromSpec(clone)
	end
	local clone = tableClone(spec)
	clone.Nullable = false
	return Exposed.fromSpec(clone)
end

local function registerTag(seen: { [Types.Value]: boolean }, value: Types.Value): ()
	if value == nil or (type(value) == "number" and (value :: number) ~= (value :: number)) then
		buildError("Discriminated tag values cannot be nil or NaN.")
	end
	if seen[value] == true then
		buildError("Discriminated tag value " .. Issues.formatValue(value) .. " is used by more than one branch.")
	end
	seen[value] = true
end

local function validateDiscriminated(spec: Compile.Spec, field: string): ()
	local branches = spec.Branches
	if branches == nil or #branches == 0 then
		buildError("Union:discriminated needs at least one branch.")
	end
	local seen: { [Types.Value]: boolean } = {}
	for i = 1, #(branches :: { Types.SchemaRef }) do
		local branch = (branches :: { Types.SchemaRef })[i] :: Schema
		local branchSpec = getSpec(branch)
		if branchSpec.Kind ~= "Object" or branchSpec.Fields == nil then
			buildError("Union:discriminated needs every branch to be an Object schema.")
		end
		local tagSchema = (branchSpec.Fields :: { [string]: Types.SchemaRef })[field]
		if tagSchema == nil then
			buildError("Union:discriminated needs every branch to have field " .. field .. ".")
		end
		local tagSpec = getSpec(tagSchema :: Schema)
		if tagSpec.Nullable == true then
			buildError("Union:discriminated needs a non-nullable Literal or Choice at field " .. field .. ".")
		end
		if tagSpec.Kind == "Literal" then
			if tagSpec.HasLiteral ~= true then
				buildError("Union:discriminated tag Literal is missing its value.")
			end
			registerTag(seen, tagSpec.Literal)
		elseif tagSpec.Kind == "Choice" then
			local choices = tagSpec.Choices or {}
			for j = 1, #choices do
				registerTag(seen, choices[j])
			end
		else
			buildError("Union:discriminated needs a Literal or Choice at field " .. field .. ".")
		end
	end
end

--=====================
--// PRIVATE METHODS
--=====================

function PrivateMethods:EnsureChecker(): Compile.Checker
	local checker = self.Checker
	if checker == nil then
		checker = Compile.build(self.Spec, hooks)
		self.Checker = checker
	end
	return checker
end

--=====================
--// PUBLIC METHODS - COMMON
--=====================

--- Returns a schema that also accepts nil.
function PublicMethods:nullable(): Schema
	local spec = cloneSpec(self)
	spec.Nullable = true
	return Exposed.fromSpec(spec)
end

--- Returns a schema that uses value when the input is nil.
-- Table defaults need a function, for example :default(function() return {} end).
-- Default values still go through every check.
function PublicMethods:default(value: Types.Value): Schema
	if type(value) == "table" then
		buildError("Table defaults need a function, for example :default(function() return {} end).")
	end
	if value == nil then
		buildError("default value cannot be nil. Use :nullable() to accept nil.")
	end
	local spec = cloneSpec(self)
	spec.HasDefault = true
	spec.Default = value
	return Exposed.fromSpec(spec)
end

--- Adds a custom check after defaults, coercion, upgrades, and other checks.
-- Returning false or raising gives a Custom issue.
function PublicMethods:refine(fn: (value: Types.Value) -> boolean, message: string?): Schema
	if type(fn) ~= "function" then
		buildError("refine() needs a function.")
	end
	if message ~= nil and type(message) ~= "string" then
		buildError("refine() message must be a string.")
	end
	local spec = cloneSpec(self)
	local refines = if spec.Refines ~= nil then tableClone(spec.Refines) else {}
	refines[#refines + 1] = { Fn = fn, Message = message }
	spec.Refines = refines
	return Exposed.fromSpec(spec)
end

--- Replaces the message for issues made by this schema. Child issues keep their own messages.
function PublicMethods:message(text: string): Schema
	if type(text) ~= "string" then
		buildError("message() needs a string.")
	end
	local spec = cloneSpec(self)
	spec.Message = text
	return Exposed.fromSpec(spec)
end

--- Stores a note for docs and tools. It does not change checks.
function PublicMethods:describe(text: string): Schema
	if type(text) ~= "string" then
		buildError("describe() needs a string.")
	end
	local spec = cloneSpec(self)
	spec.Description = text
	return Exposed.fromSpec(spec)
end

--- Checks value and returns { OK = true, Value } or { OK = false, Issues }.
-- It never raises for bad input values.
function PublicMethods:Validate<T>(value: T): Types.Result<T>
	local priv = Private[self]
	local checker = priv.Checker
	if checker == nil then
		checker = priv:EnsureChecker()
	end
	local ctx = Issues.newContext()
	local ok, out = (checker :: Compile.Checker)(value :: Types.Value, ctx)
	if ok then
		return { OK = true, Value = out :: T } :: Types.Result<T>
	end
	return { OK = false, Issues = ctx.Issues } :: Types.Result<T>
end

--- Returns true when value passes. This path makes no issue tables and stops at the first error.
function PublicMethods:IsValid<T>(value: T): boolean
	local priv = Private[self]
	local checker = priv.Checker
	if checker == nil then
		checker = priv:EnsureChecker()
	end
	local ok = (checker :: Compile.Checker)(value :: Types.Value, nil)
	return ok
end

--- Converts input before checks on Number, Integer, Boolean, Vector2, Vector3, and DateTime.
-- Other schema types raise a build error.
function PublicMethods:coerce(): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if
		kind ~= "Number"
		and kind ~= "Integer"
		and kind ~= "Boolean"
		and kind ~= "Vector2"
		and kind ~= "Vector3"
		and kind ~= "DateTime"
	then
		buildError("coerce() is not supported on " .. kind .. " schemas.")
	end
	spec.Coerce = true
	return Exposed.fromSpec(spec)
end

--=====================
--// PUBLIC METHODS - BOUNDS
--=====================

--- Sets a minimum.
-- String and Buffer: byte length. Array and Dictionary: count.
-- Number, Integer, DateTime, NumberRange, and NumberSequence: inclusive lower bound.
-- Vector2 and Vector3: lower bound for each part, given as a number or vector.
function PublicMethods:min(value: number | Types.VectorLike): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind == "String" or kind == "Buffer" or kind == "Array" or kind == "Dictionary" then
		if type(value) ~= "number" then
			buildError("min() needs a number for " .. kind .. " schemas.")
		end
		setMinLen(spec, value :: number, "min")
		return Exposed.fromSpec(spec)
	elseif
		kind == "Number"
		or kind == "Integer"
		or kind == "NumberRange"
		or kind == "NumberSequence"
		or kind == "DateTime"
	then
		if type(value) ~= "number" then
			buildError("min() needs a number for " .. kind .. " schemas.")
		end
		setLowerBound(spec, value :: number, false, "min")
		return Exposed.fromSpec(spec)
	elseif kind == "Vector2" or kind == "Vector3" then
		setVectorBound(spec, kind, value, true, "min")
		return Exposed.fromSpec(spec)
	end
	buildError("min() is not supported on " .. kind .. " schemas.")
end

--- Sets a maximum.
-- String and Buffer: byte length. Array and Dictionary: count.
-- Number, Integer, DateTime, NumberRange, and NumberSequence: inclusive upper bound.
-- Vector2 and Vector3: upper bound for each part, given as a number or vector.
function PublicMethods:max(value: number | Types.VectorLike): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind == "String" or kind == "Buffer" or kind == "Array" or kind == "Dictionary" then
		if type(value) ~= "number" then
			buildError("max() needs a number for " .. kind .. " schemas.")
		end
		setMaxLen(spec, value :: number, "max")
		return Exposed.fromSpec(spec)
	elseif
		kind == "Number"
		or kind == "Integer"
		or kind == "NumberRange"
		or kind == "NumberSequence"
		or kind == "DateTime"
	then
		if type(value) ~= "number" then
			buildError("max() needs a number for " .. kind .. " schemas.")
		end
		setUpperBound(spec, value :: number, false, "max")
		return Exposed.fromSpec(spec)
	elseif kind == "Vector2" or kind == "Vector3" then
		setVectorBound(spec, kind, value, false, "max")
		return Exposed.fromSpec(spec)
	end
	buildError("max() is not supported on " .. kind .. " schemas.")
end

--- Requires an exact byte length or count on String, Buffer, Array, and Dictionary.
function PublicMethods:length(value: number): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind ~= "String" and kind ~= "Buffer" and kind ~= "Array" and kind ~= "Dictionary" then
		buildError("length() is not supported on " .. kind .. " schemas.")
	end
	if type(value) ~= "number" then
		buildError("length() needs a number.")
	end
	setExactLen(spec, value :: number)
	return Exposed.fromSpec(spec)
end

--=====================
--// PUBLIC METHODS - STRING
--=====================

--- Requires a String to match a Lua pattern with string.match.
function PublicMethods:pattern(value: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "String" then
		buildError("pattern() is only for String schemas.")
	end
	if type(value) ~= "string" then
		buildError("pattern() needs a string.")
	end
	local ok, err = pcall(stringMatch, "", value)
	if not ok then
		buildError("Invalid pattern: " .. tostring(err))
	end
	spec.Pattern = value
	return Exposed.fromSpec(spec)
end

--- Requires a String to start with value.
function PublicMethods:startsWith(value: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "String" then
		buildError("startsWith() is only for String schemas.")
	end
	if type(value) ~= "string" then
		buildError("startsWith() needs a string.")
	end
	spec.StartsWith = value
	return Exposed.fromSpec(spec)
end

--- Requires a String to end with value.
function PublicMethods:endsWith(value: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "String" then
		buildError("endsWith() is only for String schemas.")
	end
	if type(value) ~= "string" then
		buildError("endsWith() needs a string.")
	end
	spec.EndsWith = value
	return Exposed.fromSpec(spec)
end

--- Requires a String to contain value.
function PublicMethods:contains(value: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "String" then
		buildError("contains() is only for String schemas.")
	end
	if type(value) ~= "string" then
		buildError("contains() needs a string.")
	end
	spec.Contains = value
	return Exposed.fromSpec(spec)
end

--- Requires a String to contain only ASCII bytes from 0 to 127.
function PublicMethods:ascii(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "String" then
		buildError("ascii() is only for String schemas.")
	end
	spec.Ascii = true
	return Exposed.fromSpec(spec)
end

--- Requires a String with a basic email shape: local@domain.tld.
function PublicMethods:email(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "String" then
		buildError("email() is only for String schemas.")
	end
	spec.Email = true
	return Exposed.fromSpec(spec)
end

--- Requires a String with an http:// or https:// URL and a host.
function PublicMethods:url(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "String" then
		buildError("url() is only for String schemas.")
	end
	spec.Url = true
	return Exposed.fromSpec(spec)
end

--- Requires a String UUID in 8-4-4-4-12 hexadecimal form.
function PublicMethods:uuid(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "String" then
		buildError("uuid() is only for String schemas.")
	end
	spec.Uuid = true
	return Exposed.fromSpec(spec)
end

--=====================
--// PUBLIC METHODS - NUMBER AND INTEGER
--=====================

--- Requires a Number greater than value.
function PublicMethods:gt(value: number): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind ~= "Number" and kind ~= "Integer" then
		buildError("gt() is only for Number and Integer schemas.")
	end
	if type(value) ~= "number" then
		buildError("gt() needs a number.")
	end
	setLowerBound(spec, value :: number, true, "gt")
	return Exposed.fromSpec(spec)
end

--- Requires a Number less than value.
function PublicMethods:lt(value: number): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind ~= "Number" and kind ~= "Integer" then
		buildError("lt() is only for Number and Integer schemas.")
	end
	if type(value) ~= "number" then
		buildError("lt() needs a number.")
	end
	setUpperBound(spec, value :: number, true, "lt")
	return Exposed.fromSpec(spec)
end

--- Requires a Number between low and high, inclusive.
function PublicMethods:between(low: number, high: number): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind ~= "Number" and kind ~= "Integer" then
		buildError("between() is only for Number and Integer schemas.")
	end
	if type(low) ~= "number" or type(high) ~= "number" then
		buildError("between() needs two numbers.")
	end
	local lowValue = assertFinite(low, "between")
	local highValue = assertFinite(high, "between")
	if lowValue > highValue then
		buildError("between() needs the first value to be less than or equal to the second.")
	end
	setLowerBound(spec, lowValue, false, "between")
	setUpperBound(spec, highValue, false, "between")
	return Exposed.fromSpec(spec)
end

--- Requires a Number to be a whole number.
function PublicMethods:int(): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind ~= "Number" and kind ~= "Integer" then
		buildError("int() is only for Number and Integer schemas.")
	end
	spec.IsInteger = true
	return Exposed.fromSpec(spec)
end

--- Requires a Number greater than 0.
function PublicMethods:positive(): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind ~= "Number" and kind ~= "Integer" then
		buildError("positive() is only for Number and Integer schemas.")
	end
	setLowerBound(spec, 0, true, "positive")
	return Exposed.fromSpec(spec)
end

--- Requires a Number less than 0.
function PublicMethods:negative(): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind ~= "Number" and kind ~= "Integer" then
		buildError("negative() is only for Number and Integer schemas.")
	end
	setUpperBound(spec, 0, true, "negative")
	return Exposed.fromSpec(spec)
end

--- Requires an Integer to be a multiple of value, a positive whole number.
function PublicMethods:multipleOf(value: number): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Integer" then
		buildError("multipleOf() is only for Integer schemas.")
	end
	if type(value) ~= "number" then
		buildError("multipleOf() needs a number.")
	end
	local step = assertPositiveInteger(value :: number, "multipleOf")
	spec.MultipleOf = step
	return Exposed.fromSpec(spec)
end

--=====================
--// PUBLIC METHODS - OBJECT
--=====================

--- Object: reports unknown keys with UnknownKey.
function PublicMethods:strict(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("strict() is only for Object schemas.")
	end
	spec.Mode = "strict"
	return Exposed.fromSpec(spec)
end

--- Object: removes unknown keys. This is the default mode.
function PublicMethods:strip(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("strip() is only for Object schemas.")
	end
	spec.Mode = "strip"
	return Exposed.fromSpec(spec)
end

--- Object: keeps unknown keys without checks.
function PublicMethods:passthrough(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("passthrough() is only for Object schemas.")
	end
	spec.Mode = "passthrough"
	return Exposed.fromSpec(spec)
end

--- Object: checks every unknown key with schema and keeps it.
function PublicMethods:catchall(schema: Schema): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("catchall() is only for Object schemas.")
	end
	if not isSchema(schema) then
		buildError("catchall() needs a schema.")
	end
	spec.Mode = "catchall"
	spec.Catchall = schema
	return Exposed.fromSpec(spec)
end

--- Object: keeps only the named fields and strips the rest.
-- Unknown field names raise a build error.
function PublicMethods:pick(...: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("pick() is only for Object schemas.")
	end
	local fields = spec.Fields
	if fields == nil then
		buildError("Object schema is missing its fields.")
	end
	local fieldMap = fields :: { [string]: Types.SchemaRef }
	local count = select("#", ...)
	local picked: { [string]: Types.SchemaRef } = {}
	for i = 1, count do
		local name = select(i, ...)
		if type(name) ~= "string" then
			buildError("pick() field names must be strings.")
		end
		local field = fieldMap[name]
		if field == nil then
			buildError("pick() field does not exist: " .. name)
		end
		picked[name] = field
	end
	spec.Fields = picked
	return Exposed.fromSpec(spec)
end

--- Object: removes the named fields. Unknown field names raise a build error.
function PublicMethods:omit(...: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("omit() is only for Object schemas.")
	end
	local fields = spec.Fields
	if fields == nil then
		buildError("Object schema is missing its fields.")
	end
	local fieldMap = fields :: { [string]: Types.SchemaRef }
	local removed: { [string]: Types.SchemaRef } = cloneFields(fieldMap)
	local count = select("#", ...)
	for i = 1, count do
		local name = select(i, ...)
		if type(name) ~= "string" then
			buildError("omit() field names must be strings.")
		end
		if fieldMap[name] == nil then
			buildError("omit() field does not exist: " .. name)
		end
		removed[name] = nil
	end
	spec.Fields = removed
	return Exposed.fromSpec(spec)
end

--- Object: makes every field nullable, so missing fields pass.
function PublicMethods:partial(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("partial() is only for Object schemas.")
	end
	local fields = spec.Fields
	if fields == nil then
		buildError("Object schema is missing its fields.")
	end
	local relaxed: { [string]: Types.SchemaRef } = {}
	for name, fieldSchema in pairs(fields) do
		local fieldSpec = cloneSpec(fieldSchema :: Schema)
		fieldSpec.Nullable = true
		relaxed[name] = Exposed.fromSpec(fieldSpec)
	end
	spec.Fields = relaxed
	return Exposed.fromSpec(spec)
end

--- Object: removes nil acceptance from every field.
-- A field with a default can still fill a missing value.
function PublicMethods:required(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("required() is only for Object schemas.")
	end
	local fields = spec.Fields
	if fields == nil then
		buildError("Object schema is missing its fields.")
	end
	local requiredFields: { [string]: Types.SchemaRef } = {}
	for name, fieldSchema in pairs(fields) do
		requiredFields[name] = makeRequiredSchema(fieldSchema :: Schema)
	end
	spec.Fields = requiredFields
	return Exposed.fromSpec(spec)
end

--- Object: adds fields or replaces fields with the same name.
function PublicMethods:extend(fields: { [string]: Schema }): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("extend() is only for Object schemas.")
	end
	if type(fields) ~= "table" then
		buildError("extend() needs a table of field schemas.")
	end
	local merged = cloneFields(spec.Fields or {})
	for name, fieldSchema in pairs(fields) do
		if type(name) ~= "string" or name == "" then
			buildError("extend() field names must be non-empty strings.")
		end
		if not isSchema(fieldSchema) then
			buildError("extend() field " .. name .. " must be a schema.")
		end
		if name == "Version" and spec.Versioned == true then
			buildError("Do not add Version to fields; versioned Object schemas add it.")
		end
		merged[name] = fieldSchema
	end
	spec.Fields = merged
	return Exposed.fromSpec(spec)
end

--- Object: joins another Object's fields. Fields in other replace the same names.
-- The unknown-key mode of the called schema stays.
function PublicMethods:merge(other: Schema): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("merge() is only for Object schemas.")
	end
	if not isSchema(other) then
		buildError("merge() needs an Object schema.")
	end
	local otherSpec = getSpec(other)
	if otherSpec.Kind ~= "Object" or otherSpec.Fields == nil then
		buildError("merge() needs an Object schema.")
	end
	local merged = cloneFields(spec.Fields or {})
	for name, fieldSchema in pairs(otherSpec.Fields :: { [string]: Types.SchemaRef }) do
		merged[name] = fieldSchema
	end
	if spec.Versioned == true and merged.Version ~= nil then
		buildError("Do not add Version to fields; versioned Object schemas add it.")
	end
	spec.Fields = merged
	return Exposed.fromSpec(spec)
end

--- Object: sets the current version, a whole number of 1 or more.
-- Versioned Objects add the Version field.
function PublicMethods:version(value: number): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("version() is only for Object schemas.")
	end
	if type(value) ~= "number" then
		buildError("version() needs a number.")
	end
	local versionNumber = assertPositiveInteger(value :: number, "version")
	if spec.Fields ~= nil and (spec.Fields :: { [string]: Types.SchemaRef }).Version ~= nil then
		buildError("Do not add Version to fields; versioned Object schemas add it.")
	end
	local upgrades = spec.Upgrades
	if upgrades ~= nil then
		for from in pairs(upgrades) do
			if type(from) ~= "number" or from < 1 or from % 1 ~= 0 or from >= versionNumber then
				buildError(
					"Upgrade step from version "
						.. tostring(from)
						.. " is not valid for version "
						.. tostring(versionNumber)
						.. "."
				)
			end
		end
	end
	spec.Versioned = true
	spec.CurrentVersion = versionNumber
	return Exposed.fromSpec(spec)
end

--- Object: adds an upgrade from version from to from + 1.
-- Every old version needs a step. Upgrades run before field checks.
function PublicMethods:upgrade(from: number, fn: Compile.UpgradeFn): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Object" then
		buildError("upgrade() is only for Object schemas.")
	end
	if type(from) ~= "number" then
		buildError("upgrade() needs a version number.")
	end
	if spec.Fields ~= nil and (spec.Fields :: { [string]: Types.SchemaRef }).Version ~= nil then
		buildError("Do not add Version to fields; versioned Object schemas add it.")
	end
	local fromVersion = assertPositiveInteger(from :: number, "upgrade version")
	local currentVersion = spec.CurrentVersion
	if currentVersion ~= nil and fromVersion >= currentVersion then
		buildError(
			"upgrade() from version "
				.. tostring(fromVersion)
				.. " is not valid for version "
				.. tostring(currentVersion)
				.. "."
		)
	end
	if type(fn) ~= "function" then
		buildError("upgrade() needs a function.")
	end
	local upgrades = if spec.Upgrades ~= nil then tableClone(spec.Upgrades) else {}
	if upgrades[fromVersion] ~= nil then
		buildError("upgrade() from version " .. tostring(fromVersion) .. " is already defined.")
	end
	upgrades[fromVersion] = fn
	spec.Upgrades = upgrades
	spec.Versioned = true
	return Exposed.fromSpec(spec)
end

--=====================
--// PUBLIC METHODS - ARRAY, TUPLE, UNION
--=====================

--- Array: requires every item to be different, compared with ==.
function PublicMethods:unique(): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Array" then
		buildError("unique() is only for Array schemas.")
	end
	spec.Unique = true
	return Exposed.fromSpec(spec)
end

--- Tuple: lets items after the fixed positions pass schema.
function PublicMethods:rest(schema: Schema): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Tuple" then
		buildError("rest() is only for Tuple schemas.")
	end
	if not isSchema(schema) then
		buildError("rest() needs a schema.")
	end
	spec.Rest = schema
	return Exposed.fromSpec(spec)
end

--- Union: selects one branch by a Literal or Choice tag field in each Object branch.
function PublicMethods:discriminated(field: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Union" then
		buildError("discriminated() is only for Union schemas.")
	end
	if type(field) ~= "string" or field == "" then
		buildError("discriminated() needs a non-empty field name.")
	end
	validateDiscriminated(spec, field)
	spec.Discriminated = field
	return Exposed.fromSpec(spec)
end

--=====================
--// PUBLIC METHODS - ROBLOX TYPES
--=====================

--- Instance: adds an IsA(className) check. A bad class name fails validation, not raises.
function PublicMethods:isA(className: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Instance" then
		buildError("isA() is only for Instance schemas.")
	end
	if type(className) ~= "string" then
		buildError("isA() needs a class name string.")
	end
	local list = if spec.IsAList ~= nil then tableClone(spec.IsAList) else {}
	list[#list + 1] = className
	spec.IsAList = list
	return Exposed.fromSpec(spec)
end

--- Instance: requires the exact ClassName.
function PublicMethods:className(name: string): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "Instance" then
		buildError("className() is only for Instance schemas.")
	end
	if type(name) ~= "string" then
		buildError("className() needs a class name string.")
	end
	spec.ExactClass = name
	return Exposed.fromSpec(spec)
end

--- Vector2 and Vector3: requires the vector length to be at least low and at most high.
function PublicMethods:magnitude(low: number, high: number?): Schema
	local spec = cloneSpec(self)
	local kind = spec.Kind
	if kind ~= "Vector2" and kind ~= "Vector3" then
		buildError("magnitude() is only for Vector2 and Vector3 schemas.")
	end
	if type(low) ~= "number" then
		buildError("magnitude() needs a number.")
	end
	if high ~= nil and type(high) ~= "number" then
		buildError("magnitude() max must be a number.")
	end
	setMagnitudeBounds(spec, low :: number, high :: number?)
	return Exposed.fromSpec(spec)
end

--- TweenInfo: requires Time in seconds to be at least low and at most high.
function PublicMethods:time(low: number, high: number?): Schema
	local spec = cloneSpec(self)
	if spec.Kind ~= "TweenInfo" then
		buildError("time() is only for TweenInfo schemas.")
	end
	if type(low) ~= "number" then
		buildError("time() needs a number.")
	end
	local lowTime = assertFinite(low :: number, "time")
	if lowTime < 0 then
		buildError("time() cannot be negative.")
	end
	local highTime: number? = nil
	if high ~= nil then
		if type(high) ~= "number" then
			buildError("time() max must be a number.")
		end
		highTime = assertFinite(high :: number, "time")
		if highTime < lowTime then
			buildError("time() min cannot be above max.")
		end
	end
	spec.Lower = lowTime
	spec.LowerExclusive = false
	spec.Upper = highTime
	spec.UpperExclusive = false
	return Exposed.fromSpec(spec)
end

--=====================
--// CONSTRUCTOR
--=====================

function Exposed.fromSpec(spec: Compile.Spec): Schema
	local self = setmetatable(
		{
			Description = spec.Description,
		} :: Public,
		PublicAPI
	)
	local private = setmetatable(
		{
			Spec = spec,
			Checker = nil,
		} :: Private,
		PrivateAPI
	)
	Private[self] = private
	tableFreeze(self)
	return self
end

function Exposed.new(kind: string): Schema
	return Exposed.fromSpec({
		Kind = kind,
		Nullable = false,
	})
end

-- Internal helpers for the type constructor modules. They are not copied onto
-- the public LewaSchema table.
Exposed.isSchema = isSchema
Exposed.getSpec = getSpec

return tableFreeze(Exposed)
