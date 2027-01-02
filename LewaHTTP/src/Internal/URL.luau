--!strict
--!optimize 2
-- URL validation, base joining, query/form encoding, and host/path parsing.

local Types = require(script.Parent.Parent.Types)

export type JoinResult = {
	OK: boolean,
	URL: string,
	Error: string?,
}

export type BaseResult = {
	OK: boolean,
	Base: string,
	Error: string?,
}

export type ParsedURL = {
	Host: string,
	Path: string,
}

local stringByte = string.byte
local stringFind = string.find
local stringFormat = string.format
local stringGsub = string.gsub
local stringLower = string.lower
local stringMatch = string.match
local stringSub = string.sub
local tableConcat = table.concat
local tableCreate = table.create
local tableSort = table.sort

local SAFE = {
	["-"] = true,
	["_"] = true,
	["."] = true,
	["~"] = true,
}
local queryMap = tableCreate(256)
local formMap = tableCreate(256)
for b = 0, 255 do
	local char = string.char(b)
	local isAlnum = (b >= 48 and b <= 57) or (b >= 65 and b <= 90) or (b >= 97 and b <= 122)
	if isAlnum or SAFE[char] then
		queryMap[b + 1] = char
		formMap[b + 1] = char
	elseif b == 32 then
		queryMap[b + 1] = "%20"
		formMap[b + 1] = "+"
	else
		local encoded = stringFormat("%%%02X", b)
		queryMap[b + 1] = encoded
		formMap[b + 1] = encoded
	end
end
table.freeze(queryMap)
table.freeze(formMap)

local function hasBadChar(text: string): boolean
	return stringFind(text, "[%z\1-\32\127]") ~= nil
end

local function authorityOf(url: string): string?
	local rest = stringSub(url, 9)
	local cut = stringFind(rest, "[/?#]")
	if cut ~= nil then
		rest = stringSub(rest, 1, cut - 1)
	end
	return rest
end

local function IsHttps(url: string): boolean
	if type(url) ~= "string" or stringSub(url, 1, 8) ~= "https://" then
		return false
	end
	if hasBadChar(url) then
		return false
	end
	if stringFind(url, "#", 1, true) ~= nil then
		return false
	end
	local authority = authorityOf(url)
	if authority == nil or authority == "" then
		return false
	end
	if stringFind(authority, "@", 1, true) ~= nil then
		return false
	end
	return true
end

local function ValidateBase(base: string): BaseResult
	if type(base) ~= "string" or base == "" then
		return { OK = false, Base = "", Error = "base must be a non-empty https URL." }
	end
	if stringFind(base, "?", 1, true) ~= nil or stringFind(base, "#", 1, true) ~= nil then
		return { OK = false, Base = "", Error = "base cannot have a query or fragment." }
	end
	if not IsHttps(base) then
		return { OK = false, Base = "", Error = "base must be an https URL with a host." }
	end
	local cleaned = stringGsub(base, "/+$", "")
	return { OK = true, Base = cleaned }
end

local function Join(base: string?, url: string): JoinResult
	if type(url) ~= "string" then
		return { OK = false, URL = "", Error = "url must be a string." }
	end
	local hash = stringFind(url, "#", 1, true)
	if hash ~= nil then
		url = stringSub(url, 1, hash - 1)
	end
	if stringSub(url, 1, 8) == "https://" then
		if IsHttps(url) then
			return { OK = true, URL = url }
		end
		return { OK = false, URL = "", Error = "url must be a valid https URL." }
	end
	local scheme = stringMatch(url, "^([%a][%w+.-]*):")
	if scheme ~= nil then
		return { OK = false, URL = "", Error = "url must use https, not " .. scheme .. "." }
	end
	if base == nil then
		return { OK = false, URL = "", Error = "url must be a full https URL when base is not set." }
	end
	local baseClean = stringGsub(base, "/+$", "")
	if url == "" then
		if IsHttps(baseClean) then
			return { OK = true, URL = baseClean }
		end
		return { OK = false, URL = "", Error = "base must be a valid https URL." }
	end
	local finalURL: string
	if stringSub(url, 1, 1) == "?" then
		finalURL = baseClean .. url
	else
		local trimmed = stringGsub(url, "^/+", "")
		if trimmed == "" then
			finalURL = baseClean
		else
			finalURL = baseClean .. "/" .. trimmed
		end
	end
	if not IsHttps(finalURL) then
		return { OK = false, URL = "", Error = "url must be a valid https URL." }
	end
	return { OK = true, URL = finalURL }
end

local function percentEncode(text: string, map: { string }): string
	local length = #text
	if length == 0 then
		return ""
	end
	local parts = tableCreate(length)
	for i = 1, length do
		local byte = stringByte(text, i) :: number
		parts[i] = map[byte + 1]
	end
	return tableConcat(parts)
end

local function encodeScalar(value: Types.QueryScalar, map: { string }): (boolean, string)
	local valueType = type(value)
	if valueType == "string" then
		return true, percentEncode(value :: string, map)
	elseif valueType == "number" then
		local numberValue = value :: number
		if numberValue ~= numberValue or numberValue == math.huge or numberValue == -math.huge then
			return false, "query numbers must be finite."
		end
		return true, percentEncode(tostring(numberValue), map)
	elseif valueType == "boolean" then
		return true, if value :: boolean then "true" else "false"
	end
	return false, "query values must be strings, numbers, or booleans."
end

local function encodeFields(fields: Types.Query | Types.Form, map: { string }, arrayAllowed: boolean): (boolean, string)
	if type(fields) ~= "table" then
		return false, "value must be a table."
	end
	local keys = {}
	local keyCount = 0
	for key in pairs(fields) do
		if type(key) ~= "string" then
			return false, "field names must be strings."
		end
		keyCount += 1
		keys[keyCount] = key
	end
	tableSort(keys)
	local parts = {}
	local partCount = 0
	for i = 1, keyCount do
		local key = keys[i] :: string
		local rawValue = fields[key]
		if rawValue ~= nil then
			local encodedKeyOk, encodedKey = encodeScalar(key, map)
			if not encodedKeyOk then
				return false, encodedKey
			end
			if arrayAllowed and type(rawValue) == "table" then
				local list = rawValue :: { Types.QueryScalar }
				for j = 1, #list do
					local ok, encodedValue = encodeScalar(list[j], map)
					if not ok then
						return false, encodedValue
					end
					partCount += 1
					parts[partCount] = encodedKey .. "=" .. encodedValue
				end
			else
				local ok, encodedValue = encodeScalar(rawValue :: Types.QueryScalar, map)
				if not ok then
					return false, encodedValue
				end
				partCount += 1
				parts[partCount] = encodedKey .. "=" .. encodedValue
			end
		end
	end
	return true, tableConcat(parts, "&")
end

local function BuildQuery(query: Types.Query): (boolean, string)
	return encodeFields(query, queryMap, true)
end

local function BuildForm(form: Types.Form): (boolean, string)
	return encodeFields(form, formMap, false)
end

local function AppendQuery(url: string, encoded: string): string
	if encoded == "" then
		return url
	end
	if stringFind(url, "?", 1, true) == nil then
		return url .. "?" .. encoded
	end
	local last = stringSub(url, -1)
	if last == "?" or last == "&" then
		return url .. encoded
	end
	return url .. "&" .. encoded
end

local function Parse(url: string): ParsedURL
	if type(url) ~= "string" then
		return { Host = "", Path = "/" }
	end
	local hash = stringFind(url, "#", 1, true)
	if hash ~= nil then
		url = stringSub(url, 1, hash - 1)
	end
	local rest = url
	if stringSub(url, 1, 8) == "https://" then
		rest = stringSub(url, 9)
	end
	local cut = stringFind(rest, "[/?#]")
	local authority = if cut ~= nil then stringSub(rest, 1, cut - 1) else rest
	local at = stringFind(authority, "@", 1, true)
	if at ~= nil then
		authority = stringSub(authority, at + 1)
	end
	local host = authority
	if stringSub(host, 1, 1) == "[" then
		local close = stringFind(host, "]", 1, true)
		if close ~= nil then
			host = stringSub(host, 1, close)
		end
	else
		local colon = stringFind(host, ":", 1, true)
		if colon ~= nil then
			host = stringSub(host, 1, colon - 1)
		end
	end
	local path = "/"
	local queryStart = stringFind(rest, "?", 1, true)
	local beforeQuery = if queryStart ~= nil then stringSub(rest, 1, queryStart - 1) else rest
	local pathStart = stringFind(beforeQuery, "/", 1, true)
	if pathStart ~= nil then
		local pathRest = stringSub(beforeQuery, pathStart)
		if pathRest ~= "" then
			path = pathRest
		end
	end
	return { Host = stringLower(host), Path = path }
end

return table.freeze({
	IsHttps = IsHttps,
	ValidateBase = ValidateBase,
	Join = Join,
	BuildQuery = BuildQuery,
	BuildForm = BuildForm,
	AppendQuery = AppendQuery,
	Parse = Parse,
})
