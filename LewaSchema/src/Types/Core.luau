--!strict
--!optimize 2
-- Core and Luau schema constructors. These run in pure Luau and Lune.
local Schema = require(script.Parent.Parent.Support.Schema)
local Types = require(script.Parent.Shared)

local Core = {}

local type = type
local select = select
local error = error
local tableCreate = table.create
local tableFreeze = table.freeze

--- Accepts any string.
function Core.String(): Schema.Schema
	return Schema.new("String")
end

--- Accepts any finite number.
function Core.Number(): Schema.Schema
	return Schema.new("Number")
end

--- Accepts any finite whole number.
function Core.Integer(): Schema.Schema
	return Schema.new("Integer")
end

--- Accepts any boolean.
function Core.Boolean(): Schema.Schema
	return Schema.new("Boolean")
end

--- Accepts any non-nil value.
function Core.Any(): Schema.Schema
	return Schema.new("Any")
end

--- Accepts nil, or nil plus the schema given.
-- @param ... Types.Value -- Zero or one schema. Nil(schema) is the same as schema:nullable().
-- @return Schema.Schema
function Core.Nil(...: Types.Value): Schema.Schema
	local count = select("#", ...)
	if count > 1 then
		error("LewaSchema: Nil accepts zero or one schema.", 2)
	end
	if count == 1 then
		local inner = select(1, ...)
		if inner == nil then
			return Schema.fromSpec({ Kind = "Nil", Nullable = true })
		end
		if not Schema.isSchema(inner) then
			error("LewaSchema: Nil needs a schema, for example Nil(String()).", 2)
		end
		return (inner :: Schema.Schema):nullable()
	end
	return Schema.fromSpec({ Kind = "Nil", Nullable = true })
end

--- Accepts a function.
function Core.Func(): Schema.Schema
	return Schema.new("Func")
end

--- Accepts a thread.
function Core.Thread(): Schema.Schema
	return Schema.new("Thread")
end

--- Accepts a buffer.
function Core.Buffer(): Schema.Schema
	return Schema.new("Buffer")
end

--- Accepts exactly the given value. Nil and NaN raise a build error.
function Core.Literal(value: Types.Value): Schema.Schema
	if value == nil then
		error("LewaSchema: Literal value cannot be nil. Use Nil() to accept nil.", 2)
	end
	if type(value) == "number" and (value :: number) ~= (value :: number) then
		error("LewaSchema: Literal value cannot be NaN.", 2)
	end
	return Schema.fromSpec({
		Kind = "Literal",
		Nullable = false,
		HasLiteral = true,
		Literal = value,
	})
end

--- Accepts any of the given values. Nil and NaN values raise a build error.
function Core.Choice(...: Types.Value): Schema.Schema
	local count = select("#", ...)
	if count == 0 then
		error("LewaSchema: Choice needs at least one value.", 2)
	end
	local choices = tableCreate(count) :: { Types.Value }
	local choiceSet: { [Types.Value]: boolean } = {}
	for i = 1, count do
		local value = select(i, ...)
		if value == nil then
			error("LewaSchema: Choice values cannot be nil. Use :nullable() to accept nil.", 2)
		end
		if type(value) == "number" and (value :: number) ~= (value :: number) then
			error("LewaSchema: Choice values cannot be NaN.", 2)
		end
		choices[i] = value
		choiceSet[value] = true
	end
	return Schema.fromSpec({
		Kind = "Choice",
		Nullable = false,
		Choices = choices,
		ChoiceSet = choiceSet,
	})
end

--- Accepts values whose typeof equals name. Use it for Luau and future Roblox data types.
function Core.DataType(name: string): Schema.Schema
	if type(name) ~= "string" or name == "" then
		error("LewaSchema: DataType needs a non-empty type name.", 2)
	end
	return Schema.fromSpec({
		Kind = "TypeName",
		Nullable = false,
		TypeName = name,
	})
end

tableFreeze(Core)
return Core
