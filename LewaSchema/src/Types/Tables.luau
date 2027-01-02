--!strict
--!optimize 2
-- Table schema constructors: Object, Array, Tuple, Dictionary, Union,
-- Intersection, and Lazy. All arguments are checked when the schema is made.
local Schema = require(script.Parent.Parent.Support.Schema)
local Types = require(script.Parent.Shared)

local Tables = {}

local type = type
local select = select
local pairs = pairs
local error = error
local tableCreate = table.create
local tableFreeze = table.freeze

local function validKeyValue(value: Types.Value): boolean
	if value == nil then
		return false
	end
	if type(value) == "number" and (value :: number) ~= (value :: number) then
		return false
	end
	return true
end

local function isKeySchema(schema: Schema.Schema): boolean
	local spec = Schema.getSpec(schema)
	local kind = spec.Kind
	if kind == "String" or kind == "Number" or kind == "Integer" or kind == "Boolean" then
		return true
	end
	if kind == "Literal" then
		return spec.HasLiteral == true and validKeyValue(spec.Literal)
	end
	if kind == "Choice" then
		local choices = spec.Choices
		if choices == nil or #choices == 0 then
			return false
		end
		for i = 1, #choices do
			if not validKeyValue(choices[i]) then
				return false
			end
		end
		return true
	end
	if kind == "Union" then
		if spec.Discriminated ~= nil then
			return false
		end
		local branches = spec.Branches
		if branches == nil or #branches == 0 then
			return false
		end
		for i = 1, #branches do
			if not isKeySchema((branches :: { Types.SchemaRef })[i] :: Schema.Schema) then
				return false
			end
		end
		return true
	end
	return false
end

--- Accepts a table with named fields. Unknown keys are stripped by default.
function Tables.Object(fields: { [string]: Schema.Schema }): Schema.Schema
	if type(fields) ~= "table" then
		error("LewaSchema: Object needs a table of field schemas.", 2)
	end
	local copy: { [string]: Types.SchemaRef } = {}
	for name, fieldSchema in pairs(fields) do
		if type(name) ~= "string" or name == "" then
			error("LewaSchema: Object field names must be non-empty strings.", 2)
		end
		if not Schema.isSchema(fieldSchema) then
			error("LewaSchema: Object field " .. name .. " must be a schema. Use String() not String.", 2)
		end
		copy[name] = fieldSchema
	end
	return Schema.fromSpec({
		Kind = "Object",
		Nullable = false,
		Fields = copy,
		Mode = "strip",
	})
end

--- Accepts a dense list with items checked by item.
function Tables.Array(item: Schema.Schema): Schema.Schema
	if not Schema.isSchema(item) then
		error("LewaSchema: Array needs a schema. Did you mean Array(String()) instead of Array(String)?", 2)
	end
	return Schema.fromSpec({
		Kind = "Array",
		Nullable = false,
		Item = item,
	})
end

--- Accepts a dense list with fixed items checked in order.
function Tables.Tuple(...: Schema.Schema): Schema.Schema
	local count = select("#", ...)
	local items = tableCreate(count) :: { Types.SchemaRef }
	for i = 1, count do
		local item = select(i, ...)
		if not Schema.isSchema(item) then
			error("LewaSchema: Tuple needs schemas. Call each type first, for example String().", 2)
		end
		items[i] = item
	end
	return Schema.fromSpec({
		Kind = "Tuple",
		Nullable = false,
		Items = items,
	})
end

--- Accepts a table with checked keys and values.
function Tables.Dictionary(key: Schema.Schema, value: Schema.Schema): Schema.Schema
	if not Schema.isSchema(key) then
		error("LewaSchema: Dictionary needs a key schema.", 2)
	end
	if not Schema.isSchema(value) then
		error("LewaSchema: Dictionary needs a value schema.", 2)
	end
	if not isKeySchema(key) then
		error(
			"LewaSchema: Dictionary keys must be String, Number, Integer, Boolean, Literal, Choice, or a Union of these.",
			2
		)
	end
	return Schema.fromSpec({
		Kind = "Dictionary",
		Nullable = false,
		Key = key,
		Value = value,
	})
end

--- Accepts a value that passes one branch. Branches run in order.
function Tables.Union(...: Schema.Schema): Schema.Schema
	local count = select("#", ...)
	if count == 0 then
		error("LewaSchema: Union needs at least one schema.", 2)
	end
	local branches = tableCreate(count) :: { Types.SchemaRef }
	for i = 1, count do
		local branch = select(i, ...)
		if not Schema.isSchema(branch) then
			error("LewaSchema: Union needs schemas. Call each type first, for example String().", 2)
		end
		branches[i] = branch
	end
	return Schema.fromSpec({
		Kind = "Union",
		Nullable = false,
		Branches = branches,
	})
end

--- Accepts a value that passes every schema.
function Tables.Intersection(...: Schema.Schema): Schema.Schema
	local count = select("#", ...)
	if count == 0 then
		error("LewaSchema: Intersection needs at least one schema.", 2)
	end
	local branches = tableCreate(count) :: { Types.SchemaRef }
	for i = 1, count do
		local branch = select(i, ...)
		if not Schema.isSchema(branch) then
			error("LewaSchema: Intersection needs schemas. Call each type first, for example String().", 2)
		end
		branches[i] = branch
	end
	return Schema.fromSpec({
		Kind = "Intersection",
		Nullable = false,
		Branches = branches,
	})
end

--- Accepts a value that passes the schema from fn. fn runs once on first use.
function Tables.Lazy(fn: () -> Schema.Schema): Schema.Schema
	if type(fn) ~= "function" then
		error("LewaSchema: Lazy needs a function that returns a schema.", 2)
	end
	return Schema.fromSpec({
		Kind = "Lazy",
		Nullable = false,
		Lazy = fn :: () -> Types.Value,
	})
end

tableFreeze(Tables)
return Tables
