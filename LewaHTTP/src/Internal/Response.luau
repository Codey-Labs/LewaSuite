--!strict
--!optimize 2
-- Response builders, copies, and the JSON and Header methods.

local Enums = require(script.Parent.Parent.Enums)
local Types = require(script.Parent.Parent.Types)
local JSON = require(script.Parent.JSON)

local Methods = {}

function Methods.JSON(self: Types.Response): Types.JSONValue?
	if self.Data ~= nil then
		return self.Data
	end
	if self.Body == "" then
		return nil
	end
	local ok, value = JSON.Decode(self.Body)
	if not ok then
		return nil
	end
	self.Data = value
	return value
end

function Methods.Header(self: Types.Response, name: string): string?
	if type(name) ~= "string" then
		return nil
	end
	local lower = string.lower(name)
	for key, value in pairs(self.Headers) do
		if type(key) == "string" and string.lower(key) == lower then
			return value
		end
	end
	return nil
end

local function copyHeaders(headers: Types.ResponseHeaders): Types.ResponseHeaders
	local copy: Types.ResponseHeaders = {}
	for key, value in pairs(headers) do
		if type(key) == "string" and type(value) == "string" then
			copy[key] = value
		end
	end
	return copy
end

local function FromReply(
	url: string,
	status: number,
	statusText: string,
	headers: Types.ResponseHeaders,
	body: string,
	attempts: number,
	elapsed: number,
	fromCache: boolean
): Types.Response
	local ok = status >= 200 and status < 400
	return {
		OK = ok,
		Status = status,
		StatusText = statusText,
		Headers = copyHeaders(headers),
		Body = body,
		Data = nil,
		Error = nil,
		ErrorText = nil,
		URL = url,
		Elapsed = elapsed,
		Attempts = attempts,
		Size = #body,
		FromCache = fromCache,
		JSON = Methods.JSON,
		Header = Methods.Header,
	}
end

local function Failure(
	url: string,
	code: Types.ErrorCode,
	text: string,
	attempts: number,
	elapsed: number
): Types.Response
	return {
		OK = false,
		Status = nil,
		StatusText = nil,
		Headers = {},
		Body = "",
		Data = nil,
		Error = code,
		ErrorText = text,
		URL = url,
		Elapsed = elapsed,
		Attempts = attempts,
		Size = 0,
		FromCache = false,
		JSON = Methods.JSON,
		Header = Methods.Header,
	}
end

local function TooLarge(
	url: string,
	status: number,
	statusText: string,
	headers: Types.ResponseHeaders,
	size: number,
	limit: number,
	attempts: number,
	elapsed: number
): Types.Response
	return {
		OK = false,
		Status = status,
		StatusText = statusText,
		Headers = copyHeaders(headers),
		Body = "",
		Data = nil,
		Error = Enums.Errors.TooLarge,
		ErrorText = "Body is " .. tostring(size) .. " bytes; limit is " .. tostring(limit) .. " bytes",
		URL = url,
		Elapsed = elapsed,
		Attempts = attempts,
		Size = size,
		FromCache = false,
		JSON = Methods.JSON,
		Header = Methods.Header,
	}
end

local function Copy(res: Types.Response, elapsed: number, fromCache: boolean, attempts: number): Types.Response
	return {
		OK = res.OK,
		Status = res.Status,
		StatusText = res.StatusText,
		Headers = copyHeaders(res.Headers),
		Body = res.Body,
		Data = nil,
		Error = res.Error,
		ErrorText = res.ErrorText,
		URL = res.URL,
		Elapsed = elapsed,
		Attempts = attempts,
		Size = res.Size,
		FromCache = fromCache,
		JSON = Methods.JSON,
		Header = Methods.Header,
	}
end

return table.freeze({
	Methods = table.freeze(Methods),
	FromReply = FromReply,
	Failure = Failure,
	TooLarge = TooLarge,
	Copy = Copy,
})
