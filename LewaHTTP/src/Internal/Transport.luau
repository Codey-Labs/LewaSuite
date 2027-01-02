--!strict
--!optimize 2
-- The only HttpService:RequestAsync caller.

local Enums = require(script.Parent.Parent.Enums)
local Types = require(script.Parent.Parent.Types)

export type TransportReply =
	| {
		OK: true,
		Status: number,
		StatusText: string,
		Headers: Types.ResponseHeaders,
		Body: string,
	}
	| {
		OK: false,
		Error: Types.ErrorCode,
		ErrorText: string,
	}

type RobloxResponse = {
	StatusCode: number?,
	StatusMessage: string?,
	Headers: { [string]: string }?,
	Body: string?,
}

type RobloxRequest = {
	Url: string,
	Method: string,
	Headers: Types.Headers,
	Body: string?,
	Compress: EnumItem?,
	Timeout: number?,
}

local httpService = game:GetService("HttpService")

local METHOD_STRING: { [Types.Method]: string } = table.freeze({
	[Enums.Methods.Get] = "GET",
	[Enums.Methods.Post] = "POST",
	[Enums.Methods.Put] = "PUT",
	[Enums.Methods.Patch] = "PATCH",
	[Enums.Methods.Delete] = "DELETE",
	[Enums.Methods.Head] = "HEAD",
	[Enums.Methods.Options] = "OPTIONS",
})

local function ClassifyErrorText(text: string): Types.ErrorCode
	local lower = string.lower(text)
	if
		string.find(lower, "http requests are not enabled", 1, true) ~= nil
		or string.find(lower, "not enabled", 1, true) ~= nil
	then
		return Enums.Errors.HttpDisabled
	end
	if string.find(lower, "timed out", 1, true) ~= nil or string.find(lower, "timeout", 1, true) ~= nil then
		return Enums.Errors.Timeout
	end
	if
		string.find(lower, "number of requests exceeded limit", 1, true) ~= nil
		or string.find(lower, "too many requests", 1, true) ~= nil
		or string.find(lower, "429", 1, true) ~= nil
	then
		return Enums.Errors.RateLimited
	end
	return Enums.Errors.Network
end

local function failure(code: Types.ErrorCode, text: string): TransportReply
	return {
		OK = false,
		Error = code,
		ErrorText = string.sub(text, 1, 512),
	}
end

local function Send(request: Types.MockRequest): TransportReply
	local compression = Enum.HttpCompression
	local requestTable: RobloxRequest = {
		Url = request.URL,
		Method = METHOD_STRING[request.Method],
		Headers = request.Headers,
		Body = if request.Body ~= "" then request.Body else nil,
		Compress = if request.Compress == Enums.Compression.Gzip then compression.Gzip else compression.None,
		Timeout = request.Timeout,
	}
	local ok, response = pcall(httpService.RequestAsync, httpService, requestTable)
	if not ok then
		local text = tostring(response)
		return failure(ClassifyErrorText(text), text)
	end
	if type(response) ~= "table" then
		return failure(Enums.Errors.Network, "HttpService:RequestAsync returned a non-table value.")
	end
	local typed = response :: RobloxResponse
	local status = typed.StatusCode
	local body = typed.Body
	if type(status) ~= "number" or type(body) ~= "string" then
		return failure(Enums.Errors.Network, "HttpService:RequestAsync returned an invalid response.")
	end
	local statusText = if type(typed.StatusMessage) == "string" then typed.StatusMessage :: string else ""
	local headers: Types.ResponseHeaders = {}
	local rawHeaders = typed.Headers
	if type(rawHeaders) == "table" then
		for key, value in pairs(rawHeaders) do
			if type(key) == "string" and type(value) == "string" then
				headers[key] = value
			end
		end
	end
	return {
		OK = true,
		Status = status,
		StatusText = statusText,
		Headers = headers,
		Body = body,
	}
end

return table.freeze({
	Send = Send,
	ClassifyErrorText = ClassifyErrorText,
})
