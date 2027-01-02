--!strict
--!optimize 2
-- The only JSON encode/decode point. Roblox JSONEncode encodes an empty table
-- as [], leaves out nil fields, and JSONDecode decodes null to nil. Send a raw
-- body of "{}" when an empty JSON object is needed.

local Clock = require(script.Parent.Parent.Support.Clock)
local Types = require(script.Parent.Parent.Types)

local httpService = game:GetService("HttpService")
local jsonEncode = httpService.JSONEncode
local jsonDecode = httpService.JSONDecode
local generateGuid = httpService.GenerateGUID

local function Encode(value: Types.JSONValue): (boolean, string)
	local ok, result = pcall(jsonEncode, httpService, value)
	if not ok then
		return false, tostring(result)
	end
	if type(result) ~= "string" then
		return false, "HttpService:JSONEncode did not return a string."
	end
	return true, result
end

local function Decode(text: string): (boolean, Types.JSONValue?)
	if text == "" then
		return false, nil
	end
	local ok, result = pcall(jsonDecode, httpService, text)
	if not ok then
		return false, nil
	end
	return true, result :: Types.JSONValue
end

local function GuidCompact(): string
	local ok, guid = pcall(generateGuid, httpService, false)
	if ok and type(guid) == "string" then
		return (string.gsub(guid, "-", ""))
	end
	return tostring(math.floor(Clock.Now() * 1000000))
end

return table.freeze({
	Encode = Encode,
	Decode = Decode,
	GuidCompact = GuidCompact,
})
