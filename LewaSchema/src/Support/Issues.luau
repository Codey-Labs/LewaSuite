--!strict
--!optimize 2
-- Issue tables, issue codes, and lazy validation paths.
-- Paths are built only when an issue exists. A validation context keeps a
-- stack of path frames so the success path allocates no strings.
local Enums = require(script.Parent.Parent.Types.Enums)
local Types = require(script.Parent.Parent.Types.Shared)

export type Context = {
	Issues: { Types.Issue },
	Keys: { Types.Value },
	Kinds: { number },
	Count: number,
}

local FIELD = 1
local INDEX = 2
local KEY = 3

local stringGsub = string.gsub
local stringFormat = string.format
local tostring = tostring
local type = type
local tableInsert = table.insert
local tableConcat = table.concat

local function escapeKey(text: string): string
	local escaped = stringGsub(text, "\\", "\\\\")
	escaped = stringGsub(escaped, '"', '\\"')
	escaped = stringGsub(escaped, "\n", "\\n")
	escaped = stringGsub(escaped, "\r", "\\r")
	escaped = stringGsub(escaped, "\t", "\\t")
	return escaped
end

local function keyText(key: Types.Value): string
	local keyType = type(key)
	if keyType == "string" then
		return '["' .. escapeKey(key :: string) .. '"]'
	end
	if keyType == "number" then
		return "[" .. tostring(key) .. "]"
	end
	if keyType == "boolean" then
		return "[" .. tostring(key) .. "]"
	end
	return "[" .. tostring(key) .. "]"
end

local Issues = {}

Issues.Codes = Enums.Codes

function Issues.newContext(): Context
	return {
		Issues = {},
		Keys = {},
		Kinds = {},
		Count = 0,
	}
end

function Issues.pushField(ctx: Context, name: string): ()
	local count = ctx.Count + 1
	ctx.Count = count
	ctx.Keys[count] = name
	ctx.Kinds[count] = FIELD
end

function Issues.pushIndex(ctx: Context, index: number): ()
	local count = ctx.Count + 1
	ctx.Count = count
	ctx.Keys[count] = index
	ctx.Kinds[count] = INDEX
end

function Issues.pushKey(ctx: Context, key: Types.Value): ()
	local count = ctx.Count + 1
	ctx.Count = count
	ctx.Keys[count] = key
	ctx.Kinds[count] = KEY
end

function Issues.pop(ctx: Context): ()
	local count = ctx.Count
	ctx.Keys[count] = nil
	ctx.Kinds[count] = nil
	ctx.Count = count - 1
end

-- Returns the field name for messages when the path ends at a named field.
-- Every other path position uses "Value".
function Issues.label(ctx: Context): string
	local count = ctx.Count
	if count > 0 and ctx.Kinds[count] == FIELD then
		return ctx.Keys[count] :: string
	end
	return "Value"
end

function Issues.path(ctx: Context): string
	local count = ctx.Count
	if count == 0 then
		return ""
	end
	local keys = ctx.Keys
	local kinds = ctx.Kinds
	local parts: { string } = {}
	local partCount = 0
	for i = 1, count do
		local key = keys[i]
		local kind = kinds[i]
		if kind == FIELD then
			if i == 1 then
				partCount += 1
				parts[partCount] = key :: string
			else
				partCount += 1
				parts[partCount] = "." .. (key :: string)
			end
		elseif kind == INDEX then
			partCount += 1
			parts[partCount] = "[" .. tostring(key) .. "]"
		else
			partCount += 1
			parts[partCount] = keyText(key)
		end
	end
	return tableConcat(parts)
end

-- Adds one issue at the current path. Callers check ctx ~= nil before calling
-- so the fast IsValid path never creates issue tables.
function Issues.emit(ctx: Context, code: Types.IssueCode, message: string): Types.Issue
	local issue: Types.Issue = {
		Path = Issues.path(ctx),
		Code = code,
		Message = message,
	}
	tableInsert(ctx.Issues, issue)
	return issue
end

-- Formats one value for an issue message.
function Issues.formatValue(value: Types.Value): string
	local valueType = type(value)
	if valueType == "string" then
		return stringFormat("%q", value)
	end
	if valueType == "number" then
		local numberValue = value :: number
		if numberValue ~= numberValue then
			return "NaN"
		end
	end
	return tostring(value)
end

return table.freeze(Issues)
