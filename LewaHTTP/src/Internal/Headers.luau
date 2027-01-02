--!strict
--!optimize 2
-- Header validation, merging, locked names, Cache-Control checks, cache keys,
-- and response header helpers.

local Types = require(script.Parent.Parent.Types)

export type Entry = {
	Lower: string,
	Name: string,
	Value: Types.HeaderValue,
}

export type NormalizeResult = {
	OK: boolean,
	Entries: { Entry },
	Error: string?,
}

local stringByte = string.byte
local stringFind = string.find
local stringLower = string.lower
local stringMatch = string.match
local stringSub = string.sub
local tableConcat = table.concat
local tableCreate = table.create
local tableSort = table.sort

local tokenBytes = {}
for b = 0, 255 do
	tokenBytes[b] = false
end
for b = 48, 57 do
	tokenBytes[b] = true
end
for b = 65, 90 do
	tokenBytes[b] = true
end
for b = 97, 122 do
	tokenBytes[b] = true
end
for _, char in { "!", "#", "$", "%", "&", "'", "*", "+", "-", ".", "^", "_", "`", "|", "~" } do
	tokenBytes[stringByte(char)] = true
end
table.freeze(tokenBytes)

local lockedSet = {
	["user-agent"] = true,
	["roblox-id"] = true,
	["content-length"] = true,
	["host"] = true,
}

local function IsToken(text: string): boolean
	local length = #text
	if length == 0 then
		return false
	end
	for i = 1, length do
		if not tokenBytes[stringByte(text, i) :: number] then
			return false
		end
	end
	return true
end

local function IsLocked(lowerName: string): boolean
	return lockedSet[stringLower(lowerName)] == true
end

local function CheckValue(value: Types.HeaderValue): (boolean, string?)
	if type(value) == "string" then
		if stringFind(value :: string, "[%z\r\n]") ~= nil then
			return false, "header values cannot contain CR, LF, or NUL."
		end
		return true, nil
	end
	if typeof(value) == "Secret" then
		return true, nil
	end
	return false, "header values must be strings or Secrets."
end

local function CheckName(name: string): (boolean, string?)
	if type(name) ~= "string" or not IsToken(name) then
		return false, "header names must be non-empty HTTP tokens."
	end
	if IsLocked(stringLower(name)) then
		return false, "header " .. name .. " is locked by Roblox and cannot be set."
	end
	return true, nil
end

local function Normalize(headers: Types.Headers?): NormalizeResult
	if headers == nil then
		return { OK = true, Entries = {} }
	end
	if type(headers) ~= "table" then
		return { OK = false, Entries = {}, Error = "headers must be a table." }
	end
	local entries: { Entry } = {}
	local seen: { [string]: boolean } = {}
	for key, value in pairs(headers) do
		if type(key) ~= "string" then
			return { OK = false, Entries = {}, Error = "header names must be strings." }
		end
		local nameOk, nameError = CheckName(key)
		if not nameOk then
			return { OK = false, Entries = {}, Error = nameError }
		end
		local valueOk, valueError = CheckValue(value)
		if not valueOk then
			return { OK = false, Entries = {}, Error = valueError }
		end
		local lower = stringLower(key)
		if seen[lower] then
			return { OK = false, Entries = {}, Error = "duplicate header " .. key .. "." }
		end
		seen[lower] = true
		entries[#entries + 1] = { Lower = lower, Name = key, Value = value }
	end
	tableSort(entries, function(a: Entry, b: Entry): boolean
		return a.Lower < b.Lower
	end)
	return { OK = true, Entries = entries }
end

local function Merge(defaults: { Entry }, extras: { Entry }): { Entry }
	local merged = tableCreate(#defaults + #extras)
	local count = #defaults
	for i = 1, count do
		merged[i] = defaults[i]
	end
	for i = 1, #extras do
		local extra = extras[i]
		local replaced = false
		for j = 1, count do
			if merged[j].Lower == extra.Lower then
				merged[j] = extra
				replaced = true
				break
			end
		end
		if not replaced then
			count += 1
			merged[count] = extra
		end
	end
	for i = count + 1, #defaults + #extras do
		merged[i] = nil
	end
	return merged
end

local function Find(entries: { Entry }, lowerName: string): Entry?
	for i = 1, #entries do
		if entries[i].Lower == lowerName then
			return entries[i]
		end
	end
	return nil
end

local function Has(entries: { Entry }, lowerName: string): boolean
	return Find(entries, lowerName) ~= nil
end

local function Set(entries: { Entry }, name: string, value: Types.HeaderValue): ()
	local lower = stringLower(name)
	for i = 1, #entries do
		if entries[i].Lower == lower then
			entries[i] = { Lower = lower, Name = name, Value = value }
			return
		end
	end
	entries[#entries + 1] = { Lower = lower, Name = name, Value = value }
end

local function ToTable(entries: { Entry }): Types.Headers
	local result: Types.Headers = {}
	for i = 1, #entries do
		local entry = entries[i]
		result[entry.Name] = entry.Value
	end
	return result
end

local function HasDirective(value: string, wanted: string): boolean
	local lower = stringLower(value)
	local start = 1
	local length = #lower
	while start <= length do
		local comma = stringFind(lower, ",", start, true)
		local part = stringSub(lower, start, if comma ~= nil then comma - 1 else length)
		part = stringMatch(part, "^%s*(.-)%s*$") or part
		local equals = stringFind(part, "=", 1, true)
		local name = if equals ~= nil then stringSub(part, 1, equals - 1) else part
		name = stringMatch(name, "^%s*(.-)%s*$") or name
		if name == wanted then
			return true
		end
		if comma == nil then
			break
		end
		start = comma + 1
	end
	return false
end

local function HasNoStore(entries: { Entry }): boolean
	for i = 1, #entries do
		local entry = entries[i]
		if entry.Lower == "cache-control" and type(entry.Value) == "string" then
			local value = entry.Value :: string
			if HasDirective(value, "no-store") or HasDirective(value, "no-cache") then
				return true
			end
		end
	end
	return false
end

local function CacheKey(entries: { Entry }): (boolean, string)
	local parts = tableCreate(#entries)
	for i = 1, #entries do
		local entry = entries[i]
		if type(entry.Value) ~= "string" then
			return false, ""
		end
		parts[i] = entry.Lower .. ":" .. (entry.Value :: string)
	end
	tableSort(parts)
	return true, tableConcat(parts, "\n")
end

local function GetResponse(headers: Types.ResponseHeaders, nameLower: string): string?
	if type(headers) ~= "table" then
		return nil
	end
	for key, value in pairs(headers) do
		if type(key) == "string" and stringLower(key) == nameLower and type(value) == "string" then
			return value
		end
	end
	return nil
end

local function HasNoStoreResponse(headers: Types.ResponseHeaders): boolean
	local cacheControl = GetResponse(headers, "cache-control")
	if cacheControl == nil then
		return false
	end
	return HasDirective(cacheControl, "no-store")
end

local function MergeResponse(base: Types.ResponseHeaders, overrides: Types.ResponseHeaders): Types.ResponseHeaders
	local result: Types.ResponseHeaders = {}
	local lowerToKey: { [string]: string } = {}
	for key, value in pairs(base) do
		if type(key) == "string" and type(value) == "string" then
			result[key] = value
			lowerToKey[stringLower(key)] = key
		end
	end
	for key, value in pairs(overrides) do
		if type(key) == "string" and type(value) == "string" then
			local lower = stringLower(key)
			local previous = lowerToKey[lower]
			if previous ~= nil and previous ~= key then
				result[previous] = nil
			end
			result[key] = value
			lowerToKey[lower] = key
		end
	end
	return result
end

return table.freeze({
	IsToken = IsToken,
	IsLocked = IsLocked,
	Normalize = Normalize,
	Merge = Merge,
	Find = Find,
	Has = Has,
	Set = Set,
	ToTable = ToTable,
	HasNoStore = HasNoStore,
	HasNoStoreResponse = HasNoStoreResponse,
	CacheKey = CacheKey,
	GetResponse = GetResponse,
	MergeResponse = MergeResponse,
})
