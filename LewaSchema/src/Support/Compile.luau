--!strict
--!optimize 2
-- Builds fast check functions for one schema. The same compiled function runs
-- in two modes:
--   ctx == nil  -> IsValid path. No issue tables, no path strings, stops at the
--                  first problem.
--   ctx ~= nil  -> Validate path. Collects every issue; paths and messages are
--                  built only when a check fails.
local Issues = require(script.Parent.Issues)
local Types = require(script.Parent.Parent.Types.Shared)

export type RefineSpec = {
	Fn: (value: Types.Value) -> boolean,
	Message: string?,
}

export type UpgradeFn = (old: Types.TableValue) -> Types.Value

export type Spec = {
	Kind: string,
	Nullable: boolean,
	HasDefault: boolean?,
	Default: Types.Value?,
	Refines: { RefineSpec }?,
	Message: string?,
	Description: string?,

	-- String and Buffer
	MinLen: number?,
	MaxLen: number?,
	ExactLen: number?,
	Pattern: string?,
	StartsWith: string?,
	EndsWith: string?,
	Contains: string?,
	Ascii: boolean?,
	Email: boolean?,
	Url: boolean?,
	Uuid: boolean?,

	-- Number, Integer, and comparing scalar rules
	Lower: number?,
	LowerExclusive: boolean?,
	Upper: number?,
	UpperExclusive: boolean?,
	IsInteger: boolean?,
	MultipleOf: number?,
	Coerce: boolean?,

	-- Literal, Choice, DataType, and type-only schemas
	HasLiteral: boolean?,
	Literal: Types.Value?,
	Choices: { Types.Value }?,
	ChoiceSet: { [Types.Value]: boolean }?,
	TypeName: string?,
	TypeNameAlt: string?,

	-- Object
	Fields: { [string]: Types.SchemaRef }?,
	Mode: string?,
	Catchall: Types.SchemaRef?,
	Versioned: boolean?,
	CurrentVersion: number?,
	Upgrades: { [number]: UpgradeFn }?,

	-- Array, Tuple, Dictionary
	Item: Types.SchemaRef?,
	Items: { Types.SchemaRef }?,
	Rest: Types.SchemaRef?,
	Key: Types.SchemaRef?,
	Value: Types.SchemaRef?,
	Unique: boolean?,

	-- Union and Intersection
	Branches: { Types.SchemaRef }?,
	Discriminated: string?,

	-- Lazy
	Lazy: (() -> Types.Value)?,
	LazyInner: Types.SchemaRef?,
	LazyRequired: boolean?,

	-- Roblox types
	IsAList: { string }?,
	ExactClass: string?,
	EnumType: Types.Value?,
	VectorMin: { number }?,
	VectorMax: { number }?,
	MagnitudeMin: number?,
	MagnitudeMax: number?,
}

export type Checker = (value: Types.Value, ctx: Issues.Context?) -> (boolean, Types.Value)

export type Hooks = {
	Compile: (schema: Types.SchemaRef) -> Checker,
	Spec: (schema: Types.SchemaRef) -> Spec,
	AllowsNil: (schema: Types.SchemaRef) -> boolean,
	CheckSchema: (value: Types.Value) -> Types.SchemaRef,
}

local C = Issues.Codes
local type = type
local typeof = typeof
local pairs = pairs
local ipairs = ipairs
local pcall = pcall
local error = error
local tostring = tostring
local tonumber = tonumber
local HUGE = math.huge
local sqrt = math.sqrt
local tableClone = table.clone
local tableCreate = table.create
local tableSort = table.sort
local tableConcat = table.concat
local stringFind = string.find
local stringMatch = string.match
local stringSub = string.sub
local stringFormat = string.format

local UUID_PATTERN = "^%x%x%x%x%x%x%x%x%-%x%x%x%x%-%x%x%x%x%-%x%x%x%x%-%x%x%x%x%x%x%x%x%x%x%x%x$"

local function isFinite(value: number): boolean
	return value == value and value ~= HUGE and value ~= -HUGE
end

local function byteText(count: number): string
	if count == 1 then
		return "1 byte"
	end
	return tostring(count) .. " bytes"
end

local function itemText(count: number): string
	if count == 1 then
		return "1 item"
	end
	return tostring(count) .. " items"
end

local function entryText(count: number): string
	if count == 1 then
		return "1 entry"
	end
	return tostring(count) .. " entries"
end

local function isEmail(text: string): boolean
	local at = stringFind(text, "@", 1, true)
	if at == nil or at == 1 or at == #text then
		return false
	end
	if stringFind(text, "@", at + 1, true) ~= nil then
		return false
	end
	if stringFind(text, "%s") ~= nil then
		return false
	end
	local domain = stringSub(text, at + 1)
	if stringFind(domain, ".", 1, true) == nil then
		return false
	end
	if stringSub(domain, 1, 1) == "." or stringSub(domain, -1) == "." then
		return false
	end
	if stringFind(domain, "..", 1, true) ~= nil then
		return false
	end
	return true
end

local function isUrl(text: string): boolean
	if stringFind(text, "%s") ~= nil then
		return false
	end
	local rest: string
	if stringSub(text, 1, 7) == "http://" then
		rest = stringSub(text, 8)
	elseif stringSub(text, 1, 8) == "https://" then
		rest = stringSub(text, 9)
	else
		return false
	end
	if rest == "" then
		return false
	end
	local cut = stringFind(rest, "[/?#]")
	local host = if cut ~= nil then stringSub(rest, 1, cut - 1) else rest
	return #host > 0
end

local function isAscii(text: string): boolean
	return stringFind(text, "[^%z\1-\127]") == nil
end

local function isUuid(text: string): boolean
	return stringMatch(text, UUID_PATTERN) ~= nil
end

local function vectorText(values: { number }): string
	local first = values[1]
	local same = true
	for i = 2, #values do
		if values[i] ~= first then
			same = false
			break
		end
	end
	if same then
		return tostring(first)
	end
	local parts = tableCreate(#values)
	for i = 1, #values do
		parts[i] = tostring(values[i])
	end
	return "(" .. tableConcat(parts, ", ") .. ")"
end

local function buildString(spec: Spec): Checker
	local minLen = spec.MinLen
	local maxLen = spec.MaxLen
	local exactLen = spec.ExactLen
	local pattern = spec.Pattern
	local startsWith = spec.StartsWith
	local endsWith = spec.EndsWith
	local contains = spec.Contains
	local ascii = spec.Ascii == true
	local email = spec.Email == true
	local url = spec.Url == true
	local uuid = spec.Uuid == true
	local message = spec.Message
	local startsLen = if startsWith ~= nil then #startsWith else 0
	local endsLen = if endsWith ~= nil then #endsWith else 0
	local endsEmpty = endsLen == 0
	local containsEmpty = contains == nil or contains == ""
	local startsEmpty = startsLen == 0

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if type(current) ~= "string" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a string."))
			return false, nil
		end
		local text = current :: string
		local ok = true

		if exactLen ~= nil then
			if #text ~= exactLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.WrongLength,
					message or (Issues.label(ctx) .. " must be exactly " .. byteText(exactLen) .. ".")
				)
				ok = false
			end
		else
			if minLen ~= nil and #text < minLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooSmall,
					message or (Issues.label(ctx) .. " must be at least " .. byteText(minLen) .. ".")
				)
				ok = false
			end
			if maxLen ~= nil and #text > maxLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooLarge,
					message or (Issues.label(ctx) .. " must be at most " .. byteText(maxLen) .. ".")
				)
				ok = false
			end
		end

		if pattern ~= nil and stringMatch(text, pattern) == nil then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.PatternMismatch,
				message or (Issues.label(ctx) .. " does not match the required pattern.")
			)
			ok = false
		end

		if startsWith ~= nil and not startsEmpty and stringSub(text, 1, startsLen) ~= startsWith then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.PatternMismatch,
				message or (Issues.label(ctx) .. " must start with " .. Issues.formatValue(startsWith) .. ".")
			)
			ok = false
		end

		if endsWith ~= nil and not endsEmpty and stringSub(text, -endsLen) ~= endsWith then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.PatternMismatch,
				message or (Issues.label(ctx) .. " must end with " .. Issues.formatValue(endsWith) .. ".")
			)
			ok = false
		end

		if not containsEmpty and stringFind(text, contains :: string, 1, true) == nil then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.PatternMismatch,
				message or (Issues.label(ctx) .. " must contain " .. Issues.formatValue(contains) .. ".")
			)
			ok = false
		end

		if ascii and not isAscii(text) then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidFormat, message or (Issues.label(ctx) .. " must contain only ASCII characters."))
			ok = false
		end

		if email and not isEmail(text) then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidFormat, message or (Issues.label(ctx) .. " must be a valid email address."))
			ok = false
		end

		if url and not isUrl(text) then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidFormat, message or (Issues.label(ctx) .. " must be a valid URL."))
			ok = false
		end

		if uuid and not isUuid(text) then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidFormat, message or (Issues.label(ctx) .. " must be a valid UUID."))
			ok = false
		end

		if not ok then
			return false, nil
		end
		return true, text
	end
end

local function buildNumber(spec: Spec, isIntegerKind: boolean): Checker
	local coerce = spec.Coerce == true
	local isInteger = isIntegerKind or spec.IsInteger == true
	local lower = spec.Lower
	local lowerExclusive = spec.LowerExclusive == true
	local upper = spec.Upper
	local upperExclusive = spec.UpperExclusive == true
	local multipleOf = spec.MultipleOf
	local message = spec.Message

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if coerce and type(current) == "string" then
			local converted = tonumber(current :: string)
			if converted ~= nil then
				current = converted
			end
		end
		if type(current) ~= "number" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a number."))
			return false, nil
		end
		local numberValue = current :: number
		if not isFinite(numberValue) then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.NotFinite, message or (Issues.label(ctx) .. " must be a finite number."))
			return false, nil
		end

		local ok = true
		local integerOk = true
		if isInteger and numberValue % 1 ~= 0 then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.NotInteger, message or (Issues.label(ctx) .. " must be a whole number."))
			ok = false
			integerOk = false
		end

		if multipleOf ~= nil and integerOk and numberValue % multipleOf ~= 0 then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.NotMultiple,
				message or (Issues.label(ctx) .. " must be a multiple of " .. tostring(multipleOf) .. ".")
			)
			ok = false
		end

		if lower ~= nil then
			local bad = if lowerExclusive then not (numberValue > lower) else not (numberValue >= lower)
			if bad then
				if ctx == nil then
					return false, nil
				end
				local default = if lowerExclusive
					then Issues.label(ctx) .. " must be greater than " .. tostring(lower) .. "."
					else Issues.label(ctx) .. " must be " .. tostring(lower) .. " or more."
				Issues.emit(ctx, C.TooSmall, message or default)
				ok = false
			end
		end

		if upper ~= nil then
			local bad = if upperExclusive then not (numberValue < upper) else not (numberValue <= upper)
			if bad then
				if ctx == nil then
					return false, nil
				end
				local default = if upperExclusive
					then Issues.label(ctx) .. " must be less than " .. tostring(upper) .. "."
					else Issues.label(ctx) .. " must be " .. tostring(upper) .. " or less."
				Issues.emit(ctx, C.TooLarge, message or default)
				ok = false
			end
		end

		if not ok then
			return false, nil
		end
		return true, numberValue
	end
end

local function buildBoolean(spec: Spec): Checker
	local coerce = spec.Coerce == true
	local message = spec.Message

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if coerce then
			local kind = type(current)
			if kind == "string" then
				local text = current :: string
				if text == "true" then
					current = true
				elseif text == "false" then
					current = false
				end
			elseif kind == "number" then
				local numberValue = current :: number
				if numberValue == 1 then
					current = true
				elseif numberValue == 0 then
					current = false
				end
			end
		end
		if type(current) ~= "boolean" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a boolean."))
			return false, nil
		end
		return true, current
	end
end

local function buildAny(spec: Spec): Checker
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if current == nil then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must not be nil."))
			return false, nil
		end
		return true, current
	end
end

local function buildNil(spec: Spec): Checker
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if ctx == nil then
			return false, nil
		end
		Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be nil."))
		return false, nil
	end
end

local function buildSimpleType(spec: Spec, expectedType: string, labelText: string): Checker
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if type(current) ~= expectedType then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be " .. labelText .. "."))
			return false, nil
		end
		return true, current
	end
end

local function buildLiteral(spec: Spec): Checker
	local literal = spec.Literal
	local message = spec.Message
	-- A Literal schema always requires a stored value, including false.
	local hasLiteral = spec.HasLiteral == true
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if not hasLiteral or current ~= literal then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.NoMatch,
				message or (Issues.label(ctx) .. " must be " .. Issues.formatValue(literal) .. ".")
			)
			return false, nil
		end
		return true, current
	end
end

local function buildChoice(spec: Spec): Checker
	local choiceSet = spec.ChoiceSet
	local choices = spec.Choices or {}
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		local matched = false
		if current ~= nil and choiceSet ~= nil then
			if type(current) == "number" and (current :: number) ~= (current :: number) then
				matched = false
			else
				matched = choiceSet[current] == true
			end
		end
		if not matched then
			if ctx == nil then
				return false, nil
			end
			local parts = tableCreate(#choices)
			for i = 1, #choices do
				parts[i] = Issues.formatValue(choices[i])
			end
			local default = Issues.label(ctx) .. " must be one of: " .. tableConcat(parts, ", ") .. "."
			Issues.emit(ctx, C.NoMatch, message or default)
			return false, nil
		end
		return true, current
	end
end

local function buildBuffer(spec: Spec): Checker
	local minLen = spec.MinLen
	local maxLen = spec.MaxLen
	local exactLen = spec.ExactLen
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if type(current) ~= "buffer" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a buffer."))
			return false, nil
		end
		local length = buffer.len(current :: buffer)
		local ok = true
		if exactLen ~= nil then
			if length ~= exactLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.WrongLength,
					message or (Issues.label(ctx) .. " must be exactly " .. byteText(exactLen) .. ".")
				)
				ok = false
			end
		else
			if minLen ~= nil and length < minLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooSmall,
					message or (Issues.label(ctx) .. " must be at least " .. byteText(minLen) .. ".")
				)
				ok = false
			end
			if maxLen ~= nil and length > maxLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooLarge,
					message or (Issues.label(ctx) .. " must be at most " .. byteText(maxLen) .. ".")
				)
				ok = false
			end
		end
		if not ok then
			return false, nil
		end
		return true, current
	end
end

local function buildTypeName(spec: Spec): Checker
	local typeName = spec.TypeName or ""
	local altTypeName = spec.TypeNameAlt
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		local actual = typeof(current)
		if actual ~= typeName and (altTypeName == nil or actual ~= altTypeName) then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be of type " .. typeName .. "."))
			return false, nil
		end
		return true, current
	end
end

local function buildInstance(spec: Spec): Checker
	local isAList = spec.IsAList or {}
	local isACount = #isAList
	local exactClass = spec.ExactClass
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if typeof(current) ~= "Instance" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be an Instance."))
			return false, nil
		end
		local instance = current :: Types.InstanceLike
		local ok = true
		for i = 1, isACount do
			local className = isAList[i]
			local callOk, passed = pcall(instance.IsA, instance, className)
			if not callOk or passed ~= true then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.InvalidType,
					message or (Issues.label(ctx) .. " must be an Instance that is a " .. className .. ".")
				)
				ok = false
			end
		end
		if exactClass ~= nil and instance.ClassName ~= exactClass then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.InvalidType,
				message or (Issues.label(ctx) .. " must be exactly a " .. exactClass .. " Instance.")
			)
			ok = false
		end
		if not ok then
			return false, nil
		end
		return true, current
	end
end

local function buildEnumItem(spec: Spec): Checker
	local enumType = spec.EnumType
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if typeof(current) ~= "EnumItem" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be an EnumItem."))
			return false, nil
		end
		if enumType ~= nil then
			local item = current :: Types.EnumItemLike
			if item.EnumType ~= enumType then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.InvalidType,
					message or (Issues.label(ctx) .. " must be an item of the required Enum.")
				)
				return false, nil
			end
		end
		return true, current
	end
end

local function buildVector(spec: Spec, kind: string): Checker
	local isVector3 = kind == "Vector3"
	local coerce = spec.Coerce == true
	local vectorMin = spec.VectorMin
	local vectorMax = spec.VectorMax
	local magnitudeMin = spec.MagnitudeMin
	local magnitudeMax = spec.MagnitudeMax
	local message = spec.Message

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if coerce and type(current) == "table" then
			local raw = current :: Types.Map
			local x = raw.x
			local y = raw.y
			local z = raw.z
			local xOk = type(x) == "number"
			local yOk = type(y) == "number"
			local zOk = if isVector3 then type(z) == "number" else true
			if xOk and yOk and zOk then
				if isVector3 then
					current = Vector3.new(x :: number, y :: number, z :: number)
				else
					current = Vector2.new(x :: number, y :: number)
				end
			end
		end

		if typeof(current) ~= kind then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a " .. kind .. "."))
			return false, nil
		end

		local vector = current :: Types.VectorLike
		local x = vector.X
		local y = vector.Y
		local z = if isVector3 then (vector.Z or 0) else 0
		local finite = isFinite(x) and isFinite(y) and (not isVector3 or isFinite(z))
		if not finite then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.NotFinite, message or (Issues.label(ctx) .. " must contain only finite numbers."))
			return false, nil
		end

		local ok = true
		if vectorMin ~= nil then
			local below = x < vectorMin[1] or y < vectorMin[2] or (isVector3 and z < vectorMin[3])
			if below then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooSmall,
					message or (Issues.label(ctx) .. " must be at least " .. vectorText(vectorMin) .. ".")
				)
				ok = false
			end
		end
		if vectorMax ~= nil then
			local above = x > vectorMax[1] or y > vectorMax[2] or (isVector3 and z > vectorMax[3])
			if above then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooLarge,
					message or (Issues.label(ctx) .. " must be at most " .. vectorText(vectorMax) .. ".")
				)
				ok = false
			end
		end
		if magnitudeMin ~= nil or magnitudeMax ~= nil then
			local square = x * x + y * y
			if isVector3 then
				square += z * z
			end
			local magnitude = sqrt(square)
			if magnitudeMin ~= nil and magnitude < magnitudeMin then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooSmall,
					message
						or (Issues.label(ctx) .. " must have a magnitude of at least " .. tostring(magnitudeMin) .. ".")
				)
				ok = false
			end
			if magnitudeMax ~= nil and magnitude > magnitudeMax then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooLarge,
					message
						or (Issues.label(ctx) .. " must have a magnitude of at most " .. tostring(magnitudeMax) .. ".")
				)
				ok = false
			end
		end
		if not ok then
			return false, nil
		end
		return true, current
	end
end

local function buildDateTime(spec: Spec): Checker
	local coerce = spec.Coerce == true
	local lower = spec.Lower
	local upper = spec.Upper
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if coerce then
			local currentType = type(current)
			if currentType == "number" then
				local seconds = current :: number
				if isFinite(seconds) then
					local callOk, built = pcall(DateTime.fromUnixTimestamp, seconds)
					if callOk then
						current = built :: Types.Value
					end
				end
			elseif currentType == "string" then
				local callOk, built = pcall(DateTime.fromIsoDate, current :: string)
				if callOk then
					current = built :: Types.Value
				end
			end
		end
		if typeof(current) ~= "DateTime" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a DateTime."))
			return false, nil
		end
		local timestamp = (current :: Types.DateTimeLike).UnixTimestamp
		local ok = true
		if lower ~= nil and timestamp < lower then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.TooSmall,
				message or (Issues.label(ctx) .. " must be at or after " .. tostring(lower) .. " Unix seconds.")
			)
			ok = false
		end
		if upper ~= nil and timestamp > upper then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.TooLarge,
				message or (Issues.label(ctx) .. " must be at or before " .. tostring(upper) .. " Unix seconds.")
			)
			ok = false
		end
		if not ok then
			return false, nil
		end
		return true, current
	end
end

local function buildNumberRange(spec: Spec): Checker
	local lower = spec.Lower
	local upper = spec.Upper
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if typeof(current) ~= "NumberRange" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a NumberRange."))
			return false, nil
		end
		local range = current :: Types.NumberRangeLike
		local ok = true
		if lower ~= nil and range.Min < lower then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.TooSmall,
				message or (Issues.label(ctx) .. ".Min must be at least " .. tostring(lower) .. ".")
			)
			ok = false
		end
		if upper ~= nil and range.Max > upper then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.TooLarge,
				message or (Issues.label(ctx) .. ".Max must be at most " .. tostring(upper) .. ".")
			)
			ok = false
		end
		if not ok then
			return false, nil
		end
		return true, current
	end
end

local function buildNumberSequence(spec: Spec): Checker
	local lower = spec.Lower
	local upper = spec.Upper
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if typeof(current) ~= "NumberSequence" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a NumberSequence."))
			return false, nil
		end
		local sequence = current :: Types.NumberSequenceLike
		local keypoints = sequence.Keypoints
		local tooSmall = false
		local tooLarge = false
		if lower ~= nil or upper ~= nil then
			for i = 1, #keypoints do
				local value = keypoints[i].Value
				if lower ~= nil and value < lower then
					if ctx == nil then
						return false, nil
					end
					tooSmall = true
				end
				if upper ~= nil and value > upper then
					if ctx == nil then
						return false, nil
					end
					tooLarge = true
				end
			end
		end
		local ok = true
		if tooSmall then
			Issues.emit(
				ctx :: Issues.Context,
				C.TooSmall,
				message
					or (Issues.label(ctx :: Issues.Context) .. " values must be at least " .. tostring(lower) .. ".")
			)
			ok = false
		end
		if tooLarge then
			Issues.emit(
				ctx :: Issues.Context,
				C.TooLarge,
				message or (Issues.label(ctx :: Issues.Context) .. " values must be at most " .. tostring(upper) .. ".")
			)
			ok = false
		end
		if not ok then
			return false, nil
		end
		return true, current
	end
end

local function buildTweenInfo(spec: Spec): Checker
	local lower = spec.Lower
	local upper = spec.Upper
	local message = spec.Message
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if typeof(current) ~= "TweenInfo" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a TweenInfo."))
			return false, nil
		end
		local info = current :: Types.TweenInfoLike
		local ok = true
		if lower ~= nil and info.Time < lower then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.TooSmall,
				message or (Issues.label(ctx) .. ".Time must be at least " .. tostring(lower) .. " seconds.")
			)
			ok = false
		end
		if upper ~= nil and info.Time > upper then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.TooLarge,
				message or (Issues.label(ctx) .. ".Time must be at most " .. tostring(upper) .. " seconds.")
			)
			ok = false
		end
		if not ok then
			return false, nil
		end
		return true, current
	end
end

local function buildArray(spec: Spec, hooks: Hooks): Checker
	local itemSchema = spec.Item
	if itemSchema == nil then
		error("LewaSchema: Array schema is missing its item schema.", 0)
	end
	local itemChecker = hooks.Compile(itemSchema)
	local minLen = spec.MinLen
	local maxLen = spec.MaxLen
	local exactLen = spec.ExactLen
	local unique = spec.Unique == true
	local message = spec.Message

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if type(current) ~= "table" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a list."))
			return false, nil
		end
		local raw = current :: Types.Map
		local count = 0
		local highest = 0
		local dense = true
		for key in pairs(raw) do
			count += 1
			if type(key) ~= "number" then
				dense = false
			else
				local index = key :: number
				if index < 1 or index % 1 ~= 0 then
					dense = false
				elseif index > highest then
					highest = index
				end
			end
		end
		if not dense or highest ~= count then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.NotDense,
				message or (Issues.label(ctx) .. " must be a dense list with no gaps or extra keys.")
			)
			return false, nil
		end

		local ok = true
		if exactLen ~= nil then
			if count ~= exactLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.WrongLength,
					message or (Issues.label(ctx) .. " must contain exactly " .. itemText(exactLen) .. ".")
				)
				ok = false
			end
		else
			if minLen ~= nil and count < minLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooSmall,
					message or (Issues.label(ctx) .. " must contain at least " .. itemText(minLen) .. ".")
				)
				ok = false
			end
			if maxLen ~= nil and count > maxLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooLarge,
					message or (Issues.label(ctx) .. " must contain at most " .. itemText(maxLen) .. ".")
				)
				ok = false
			end
		end

		local out: Types.Map? = nil
		for i = 1, count do
			if ctx ~= nil then
				Issues.pushIndex(ctx, i)
			end
			local itemOk, itemOut = itemChecker(raw[i], ctx)
			if ctx ~= nil then
				Issues.pop(ctx)
			end
			if not itemOk then
				ok = false
				if ctx == nil then
					return false, nil
				end
			else
				local original = raw[i]
				if itemOut ~= original then
					if out == nil then
						out = {}
						for j = 1, i - 1 do
							out[j] = raw[j]
						end
					end
					out[i] = itemOut
				elseif out ~= nil then
					out[i] = original
				end
			end
		end

		if not ok then
			return false, nil
		end

		local values: Types.Map = if out ~= nil then out else raw
		if unique and count > 1 then
			local seenPrimitive: { [Types.Key]: boolean } = {}
			local seenOther = tableCreate(count) :: { Types.Value }
			local otherCount = 0
			local duplicate = false
			for i = 1, count do
				local value = values[i]
				local valueType = type(value)
				if valueType == "boolean" or valueType == "string" or valueType == "number" then
					local isNaN = valueType == "number" and (value :: number) ~= (value :: number)
					if not isNaN then
						if seenPrimitive[value :: Types.Key] == true then
							duplicate = true
							break
						end
						seenPrimitive[value :: Types.Key] = true
					end
				else
					-- Compare with == so tables with __eq follow Luau equality.
					for j = 1, otherCount do
						if seenOther[j] == value then
							duplicate = true
							break
						end
					end
					if duplicate then
						break
					end
					otherCount += 1
					seenOther[otherCount] = value
				end
			end
			if duplicate then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(ctx, C.NotUnique, message or (Issues.label(ctx) .. " must not contain duplicate items."))
				ok = false
			end
		end

		if not ok then
			return false, nil
		end
		if out ~= nil then
			return true, out
		end
		return true, current
	end
end

local function buildTuple(spec: Spec, hooks: Hooks): Checker
	local items = spec.Items or {}
	local itemCount = #items
	local itemCheckers = tableCreate(itemCount)
	local itemAllowsNil = tableCreate(itemCount)
	for i = 1, itemCount do
		itemCheckers[i] = hooks.Compile(items[i])
		itemAllowsNil[i] = hooks.AllowsNil(items[i])
	end
	local restSchema = spec.Rest
	local restChecker = if restSchema ~= nil then hooks.Compile(restSchema) else nil
	local message = spec.Message

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if type(current) ~= "table" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a tuple."))
			return false, nil
		end
		local raw = current :: Types.Map
		local count = 0
		local highest = 0
		local dense = true
		for key in pairs(raw) do
			count += 1
			if type(key) ~= "number" then
				dense = false
			else
				local index = key :: number
				if index < 1 or index % 1 ~= 0 then
					dense = false
				elseif index > highest then
					highest = index
				end
			end
		end
		if not dense or highest ~= count then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.NotDense,
				message or (Issues.label(ctx) .. " must be a dense list with no gaps or extra keys.")
			)
			return false, nil
		end

		local ok = true
		if restChecker == nil and count > itemCount then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(
				ctx,
				C.TooLarge,
				message or (Issues.label(ctx) .. " must contain at most " .. itemText(itemCount) .. ".")
			)
			ok = false
		end

		local out: Types.Map? = nil
		local fixedLimit = if count < itemCount then count else itemCount
		for i = 1, fixedLimit do
			if ctx ~= nil then
				Issues.pushIndex(ctx, i)
			end
			local itemOk, itemOut = itemCheckers[i](raw[i], ctx)
			if ctx ~= nil then
				Issues.pop(ctx)
			end
			if not itemOk then
				ok = false
				if ctx == nil then
					return false, nil
				end
			else
				local original = raw[i]
				if itemOut ~= original then
					if out == nil then
						out = tableClone(raw)
					end
					out[i] = itemOut
				end
			end
		end

		if restChecker ~= nil and count > itemCount then
			for i = itemCount + 1, count do
				if ctx ~= nil then
					Issues.pushIndex(ctx, i)
				end
				local restOk, restOut = restChecker(raw[i], ctx)
				if ctx ~= nil then
					Issues.pop(ctx)
				end
				if not restOk then
					ok = false
					if ctx == nil then
						return false, nil
					end
				else
					local original = raw[i]
					if restOut ~= original then
						if out == nil then
							out = tableClone(raw)
						end
						out[i] = restOut
					end
				end
			end
		end

		for i = count + 1, itemCount do
			if ctx ~= nil then
				Issues.pushIndex(ctx, i)
			end
			if itemAllowsNil[i] then
				local itemOk, itemOut = itemCheckers[i](nil, ctx)
				if ctx ~= nil then
					Issues.pop(ctx)
				end
				if not itemOk then
					ok = false
					if ctx == nil then
						return false, nil
					end
				elseif itemOut ~= nil then
					if out == nil then
						out = tableClone(raw)
					end
					out[i] = itemOut
				end
			else
				if ctx == nil then
					return false, nil
				end
				Issues.emit(ctx, C.MissingField, Issues.label(ctx) .. " is required.")
				Issues.pop(ctx)
				ok = false
			end
		end

		if not ok then
			return false, nil
		end
		if out ~= nil then
			return true, out
		end
		return true, current
	end
end

local function buildDictionary(spec: Spec, hooks: Hooks): Checker
	local keySchema = spec.Key
	local valueSchema = spec.Value
	if keySchema == nil or valueSchema == nil then
		error("LewaSchema: Dictionary schema is missing its key or value schema.", 0)
	end
	local keyChecker = hooks.Compile(keySchema)
	local valueChecker = hooks.Compile(valueSchema)
	local minLen = spec.MinLen
	local maxLen = spec.MaxLen
	local exactLen = spec.ExactLen
	local message = spec.Message

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if type(current) ~= "table" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be a dictionary."))
			return false, nil
		end
		local raw = current :: Types.Map
		local count = 0
		local ok = true
		local out: Types.Map? = nil

		for key, value in pairs(raw) do
			count += 1
			if ctx ~= nil then
				Issues.pushKey(ctx, key)
			end
			local keyOk, outKey = keyChecker(key, ctx)
			if not keyOk then
				ok = false
				if ctx == nil then
					return false, nil
				end
			else
				local valueOk, outValue = valueChecker(value, ctx)
				if not valueOk then
					ok = false
					if ctx == nil then
						return false, nil
					end
				else
					if outKey ~= key or outValue ~= value then
						if out == nil then
							out = tableClone(raw)
						end
						if outKey ~= key then
							out[key] = nil
							out[outKey :: Types.Key] = outValue
						else
							out[key] = outValue
						end
					end
				end
			end
			if ctx ~= nil then
				Issues.pop(ctx)
			end
		end

		if exactLen ~= nil then
			if count ~= exactLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.WrongLength,
					message or (Issues.label(ctx) .. " must contain exactly " .. entryText(exactLen) .. ".")
				)
				ok = false
			end
		else
			if minLen ~= nil and count < minLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooSmall,
					message or (Issues.label(ctx) .. " must contain at least " .. entryText(minLen) .. ".")
				)
				ok = false
			end
			if maxLen ~= nil and count > maxLen then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(
					ctx,
					C.TooLarge,
					message or (Issues.label(ctx) .. " must contain at most " .. entryText(maxLen) .. ".")
				)
				ok = false
			end
		end

		if not ok then
			return false, nil
		end
		if out ~= nil then
			return true, out
		end
		return true, current
	end
end

local function buildObject(spec: Spec, hooks: Hooks): Checker
	local fields = spec.Fields
	if fields == nil then
		error("LewaSchema: Object schema is missing its fields.", 0)
	end
	local fieldNames: { string } = {}
	for name in pairs(fields) do
		fieldNames[#fieldNames + 1] = name
	end
	tableSort(fieldNames)
	local fieldCount = #fieldNames
	local fieldCheckers: { [string]: Checker } = {}
	local fieldSpecs: { [string]: Spec } = {}
	local fieldAllowsNil: { [string]: boolean } = {}
	local fieldSet: { [string]: boolean } = {}
	for i = 1, fieldCount do
		local name = fieldNames[i]
		local schema = fields[name]
		fieldCheckers[name] = hooks.Compile(schema)
		fieldSpecs[name] = hooks.Spec(schema)
		fieldAllowsNil[name] = hooks.AllowsNil(schema)
		fieldSet[name] = true
	end

	local mode = spec.Mode or "strip"
	local isStrict = mode == "strict"
	local isStrip = mode == "strip"
	local isCatchall = mode == "catchall"
	local catchall = spec.Catchall
	local catchallChecker: Checker? = nil
	if isCatchall then
		if catchall == nil then
			error("LewaSchema: Object catchall mode is missing its catchall schema.", 0)
		end
		catchallChecker = hooks.Compile(catchall)
	end

	local versioned = spec.Versioned == true
	local currentVersion = spec.CurrentVersion or 1
	local upgrades = spec.Upgrades
	if versioned then
		if fields["Version"] ~= nil then
			error("LewaSchema: Do not add Version to fields; versioned Object schemas add it.", 0)
		end
		for from = 1, currentVersion - 1 do
			if upgrades == nil or upgrades[from] == nil then
				error(
					"LewaSchema: Object schema version "
						.. currentVersion
						.. " is missing an upgrade step from version "
						.. from
						.. ".",
					0
				)
			end
		end
		if upgrades ~= nil then
			for from in pairs(upgrades) do
				if type(from) ~= "number" or from < 1 or from % 1 ~= 0 or from >= currentVersion then
					error(
						"LewaSchema: Upgrade step from version "
							.. tostring(from)
							.. " is not valid for version "
							.. currentVersion
							.. ".",
						0
					)
				end
			end
		end
	end
	local message = spec.Message

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if type(current) ~= "table" then
			if ctx == nil then
				return false, nil
			end
			Issues.emit(ctx, C.InvalidType, message or (Issues.label(ctx) .. " must be an object."))
			return false, nil
		end
		local raw = current :: Types.Map
		local source = raw
		local out: Types.Map? = nil
		local ok = true

		if versioned then
			local rawVersion = raw.Version
			local version: number
			if rawVersion == nil then
				version = 1
			elseif type(rawVersion) ~= "number" then
				if ctx == nil then
					return false, nil
				end
				Issues.pushField(ctx, "Version")
				Issues.emit(
					ctx,
					C.InvalidVersion,
					message or (Issues.label(ctx) .. " must be an integer of 1 or more.")
				)
				Issues.pop(ctx)
				return false, nil
			else
				local versionNumber = rawVersion :: number
				if not isFinite(versionNumber) or versionNumber % 1 ~= 0 or versionNumber < 1 then
					if ctx == nil then
						return false, nil
					end
					Issues.pushField(ctx, "Version")
					Issues.emit(
						ctx,
						C.InvalidVersion,
						message or (Issues.label(ctx) .. " must be an integer of 1 or more.")
					)
					Issues.pop(ctx)
					return false, nil
				end
				version = versionNumber
			end

			if version > currentVersion then
				if ctx == nil then
					return false, nil
				end
				Issues.pushField(ctx, "Version")
				Issues.emit(
					ctx,
					C.VersionTooNew,
					message or (Issues.label(ctx) .. " must be at most " .. tostring(currentVersion) .. ".")
				)
				Issues.pop(ctx)
				return false, nil
			end

			if version < currentVersion then
				local work = tableClone(raw)
				local steps = upgrades :: { [number]: UpgradeFn }
				for from = version, currentVersion - 1 do
					local step = steps[from]
					local callOk, result = pcall(step, work :: Types.TableValue)
					if not callOk or type(result) ~= "table" then
						if ctx == nil then
							return false, nil
						end
						Issues.emit(
							ctx,
							C.UpgradeFailed,
							message or ("Upgrade from version " .. tostring(from) .. " failed.")
						)
						return false, nil
					end
					work = result :: Types.Map
				end
				source = work
				out = work
			end
		end

		for i = 1, fieldCount do
			local name = fieldNames[i]
			local original = source[name]
			if original == nil and not fieldAllowsNil[name] then
				if ctx == nil then
					return false, nil
				end
				Issues.pushField(ctx, name)
				local fieldMessage = message or fieldSpecs[name].Message
				Issues.emit(ctx, C.MissingField, fieldMessage or (name .. " is required."))
				Issues.pop(ctx)
				ok = false
			else
				if ctx ~= nil then
					Issues.pushField(ctx, name)
				end
				local fieldOk, fieldOut = fieldCheckers[name](original, ctx)
				if ctx ~= nil then
					Issues.pop(ctx)
				end
				if not fieldOk then
					ok = false
					if ctx == nil then
						return false, nil
					end
				elseif fieldOut ~= original then
					if out == nil then
						out = tableClone(source)
					end
					out[name] = fieldOut
				end
			end
		end

		for key, value in pairs(source) do
			local keyIsString = type(key) == "string"
			local known = (keyIsString and fieldSet[key :: string] == true) or (versioned and key == "Version")
			if not known then
				if isStrict then
					if ctx == nil then
						return false, nil
					end
					if keyIsString then
						Issues.pushField(ctx, key :: string)
					else
						Issues.pushKey(ctx, key)
					end
					local label = Issues.label(ctx)
					Issues.emit(ctx, C.UnknownKey, message or (label .. " is not an allowed field."))
					Issues.pop(ctx)
					ok = false
				elseif isCatchall then
					if ctx ~= nil then
						if keyIsString then
							Issues.pushField(ctx, key :: string)
						else
							Issues.pushKey(ctx, key)
						end
					end
					local catchOk, catchOut = (catchallChecker :: Checker)(value, ctx)
					if ctx ~= nil then
						Issues.pop(ctx)
					end
					if not catchOk then
						ok = false
						if ctx == nil then
							return false, nil
						end
					elseif catchOut ~= value then
						if out == nil then
							out = tableClone(source)
						end
						out[key] = catchOut
					end
				elseif isStrip then
					if out == nil then
						out = tableClone(source)
					end
					out[key] = nil
				end
				-- passthrough keeps the unknown key without checks.
			end
		end

		if not ok then
			return false, nil
		end

		if versioned then
			if out == nil then
				if raw.Version ~= currentVersion then
					out = tableClone(source)
					out.Version = currentVersion
				end
			elseif out.Version ~= currentVersion then
				out.Version = currentVersion
			end
		end

		if out ~= nil then
			return true, out
		end
		return true, current
	end
end

local function buildUnion(spec: Spec, hooks: Hooks): Checker
	local branches = spec.Branches
	if branches == nil or #branches == 0 then
		error("LewaSchema: Union schema needs at least one branch.", 0)
	end
	local branchCount = #branches
	local checkers = tableCreate(branchCount)
	for i = 1, branchCount do
		checkers[i] = hooks.Compile(branches[i])
	end
	local message = spec.Message
	local discriminated = spec.Discriminated

	if discriminated ~= nil then
		local tagMap: { [Types.Value]: number } = {}
		for i = 1, branchCount do
			local branchSpec = hooks.Spec(branches[i])
			local branchFields = branchSpec.Fields
			if branchSpec.Kind ~= "Object" or branchFields == nil then
				error("LewaSchema: Union:discriminated needs Object branches.", 0)
			end
			local tagSchema = branchFields[discriminated]
			if tagSchema == nil then
				error("LewaSchema: A Union branch is missing the discriminated field " .. discriminated .. ".", 0)
			end
			local tagSpec = hooks.Spec(tagSchema)
			if tagSpec.Kind == "Literal" then
				if tagSpec.HasLiteral ~= true then
					error("LewaSchema: Discriminated tag Literal is missing its value.", 0)
				end
				local tagValue = tagSpec.Literal
				if tagValue == nil or (type(tagValue) == "number" and (tagValue :: number) ~= (tagValue :: number)) then
					error("LewaSchema: Discriminated tag values cannot be nil or NaN.", 0)
				end
				if tagMap[tagValue] ~= nil then
					error(
						"LewaSchema: Discriminated tag value "
							.. Issues.formatValue(tagValue)
							.. " is used by more than one branch.",
						0
					)
				end
				tagMap[tagValue] = i
			elseif tagSpec.Kind == "Choice" then
				local choices = tagSpec.Choices or {}
				for j = 1, #choices do
					local tagValue = choices[j]
					if
						tagValue == nil or (type(tagValue) == "number" and (tagValue :: number) ~= (tagValue :: number))
					then
						error("LewaSchema: Discriminated tag values cannot be nil or NaN.", 0)
					end
					if tagMap[tagValue] ~= nil then
						error(
							"LewaSchema: Discriminated tag value "
								.. Issues.formatValue(tagValue)
								.. " is used by more than one branch.",
							0
						)
					end
					tagMap[tagValue] = i
				end
			else
				error(
					"LewaSchema: Discriminated branches need a Literal or Choice at field " .. discriminated .. ".",
					0
				)
			end
		end

		return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
			if type(current) ~= "table" then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(ctx, C.NoMatch, message or (Issues.label(ctx) .. " does not match any allowed type."))
				return false, nil
			end
			local raw = current :: Types.Map
			local tag = raw[discriminated]
			if tag == nil or (type(tag) == "number" and (tag :: number) ~= (tag :: number)) then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(ctx, C.NoMatch, message or (Issues.label(ctx) .. " does not match any allowed type."))
				return false, nil
			end
			local index = tagMap[tag]
			if index == nil then
				if ctx == nil then
					return false, nil
				end
				Issues.emit(ctx, C.NoMatch, message or (Issues.label(ctx) .. " does not match any allowed type."))
				return false, nil
			end
			return checkers[index](current, ctx)
		end
	end

	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		if ctx == nil then
			for i = 1, branchCount do
				local branchOk, branchOut = checkers[i](current, nil)
				if branchOk then
					return true, branchOut
				end
			end
			return false, nil
		end
		for i = 1, branchCount do
			local before = #ctx.Issues
			local branchOk, branchOut = checkers[i](current, ctx)
			if branchOk then
				return true, branchOut
			end
			local issues = ctx.Issues
			for j = #issues, before + 1, -1 do
				issues[j] = nil
			end
		end
		Issues.emit(ctx, C.NoMatch, message or (Issues.label(ctx) .. " does not match any allowed type."))
		return false, nil
	end
end

local function buildIntersection(spec: Spec, hooks: Hooks): Checker
	local branches = spec.Branches
	if branches == nil or #branches == 0 then
		error("LewaSchema: Intersection schema needs at least one schema.", 0)
	end
	local branchCount = #branches
	local checkers = tableCreate(branchCount)
	for i = 1, branchCount do
		checkers[i] = hooks.Compile(branches[i])
	end
	if branchCount == 1 then
		return checkers[1]
	end
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		local outputs: { Types.Value } = tableCreate(branchCount)
		local allTables = true
		local lastOut: Types.Value = nil
		local ok = true
		for i = 1, branchCount do
			local branchOk, branchOut = checkers[i](current, ctx)
			outputs[i] = branchOut
			lastOut = branchOut
			if type(branchOut) ~= "table" then
				allTables = false
			end
			if not branchOk then
				ok = false
				if ctx == nil then
					return false, nil
				end
			end
		end
		if not ok then
			return false, nil
		end
		if allTables then
			local merged: Types.Map = {}
			for i = 1, branchCount do
				local part = outputs[i] :: Types.Map
				for key, value in pairs(part) do
					merged[key] = value
				end
			end
			return true, merged
		end
		return true, lastOut
	end
end

local function buildLazy(spec: Spec, hooks: Hooks): Checker
	local lazyFn = spec.Lazy
	if lazyFn == nil then
		error("LewaSchema: Lazy schema is missing its function.", 0)
	end
	local innerChecker: Checker? = nil
	return function(current: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		local checker = innerChecker
		if checker == nil then
			local inner = spec.LazyInner
			if inner == nil then
				inner = hooks.CheckSchema(lazyFn())
				spec.LazyInner = inner
			end
			checker = hooks.Compile(inner)
			innerChecker = checker
		end
		return checker(current, ctx)
	end
end

local Compile = {}

function Compile.build(spec: Spec, hooks: Hooks): Checker
	local kind = spec.Kind
	local body: Checker
	if kind == "String" then
		body = buildString(spec)
	elseif kind == "Number" then
		body = buildNumber(spec, false)
	elseif kind == "Integer" then
		body = buildNumber(spec, true)
	elseif kind == "Boolean" then
		body = buildBoolean(spec)
	elseif kind == "Any" then
		body = buildAny(spec)
	elseif kind == "Nil" then
		body = buildNil(spec)
	elseif kind == "Func" then
		body = buildSimpleType(spec, "function", "a function")
	elseif kind == "Thread" then
		body = buildSimpleType(spec, "thread", "a thread")
	elseif kind == "Literal" then
		body = buildLiteral(spec)
	elseif kind == "Choice" then
		body = buildChoice(spec)
	elseif kind == "Buffer" then
		body = buildBuffer(spec)
	elseif kind == "TypeName" then
		body = buildTypeName(spec)
	elseif kind == "Object" then
		body = buildObject(spec, hooks)
	elseif kind == "Array" then
		body = buildArray(spec, hooks)
	elseif kind == "Tuple" then
		body = buildTuple(spec, hooks)
	elseif kind == "Dictionary" then
		body = buildDictionary(spec, hooks)
	elseif kind == "Union" then
		body = buildUnion(spec, hooks)
	elseif kind == "Intersection" then
		body = buildIntersection(spec, hooks)
	elseif kind == "Lazy" then
		body = buildLazy(spec, hooks)
	elseif kind == "Instance" then
		body = buildInstance(spec)
	elseif kind == "EnumItem" then
		body = buildEnumItem(spec)
	elseif kind == "Vector2" or kind == "Vector3" then
		body = buildVector(spec, kind)
	elseif kind == "DateTime" then
		body = buildDateTime(spec)
	elseif kind == "NumberRange" then
		body = buildNumberRange(spec)
	elseif kind == "NumberSequence" then
		body = buildNumberSequence(spec)
	elseif kind == "TweenInfo" then
		body = buildTweenInfo(spec)
	else
		error("LewaSchema: Unknown schema kind " .. tostring(kind) .. ".", 0)
	end

	local hasDefault = spec.HasDefault == true
	local default = spec.Default
	local nullable = spec.Nullable == true
	local refines = spec.Refines
	local message = spec.Message

	return function(value: Types.Value, ctx: Issues.Context?): (boolean, Types.Value)
		local current = value

		-- 1. A default replaces nil input.
		if current == nil and hasDefault then
			local defaultValue = default
			if type(defaultValue) == "function" then
				local callOk, result = pcall(defaultValue :: () -> Types.Value)
				if not callOk then
					if ctx == nil then
						return false, nil
					end
					Issues.emit(ctx, C.DefaultFailed, message or "Default function raised an error.")
					return false, nil
				end
				current = result :: Types.Value
			else
				current = defaultValue
			end
		end

		-- 2. An explicitly nullable schema accepts nil before refinements.
		if current == nil and nullable then
			return true, nil
		end

		-- 3, 4, 5. Coercion, upgrades, type checks, rules, fields, and items.
		local ok, out = body(current, ctx)
		if not ok then
			return false, nil
		end

		-- 6. Refinements see the final value and never run for nil.
		if out == nil then
			return true, nil
		end
		if refines ~= nil then
			local refineCount = #refines
			for i = 1, refineCount do
				local refine = refines[i]
				local callOk, passed = pcall(refine.Fn, out)
				if not callOk or passed ~= true then
					if ctx == nil then
						return false, nil
					end
					local refineMessage = refine.Message
					if refineMessage == nil then
						refineMessage = message
					end
					if refineMessage == nil then
						refineMessage = if callOk
							then "Value failed a custom check."
							else "Custom check raised an error."
					end
					Issues.emit(ctx, C.Custom, refineMessage)
					ok = false
				end
			end
			if not ok then
				return false, nil
			end
		end
		return true, out
	end
end

return table.freeze(Compile)
