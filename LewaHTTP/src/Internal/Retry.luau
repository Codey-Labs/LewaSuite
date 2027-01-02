--!strict
--!optimize 2
-- Pure retry decisions, Retry-After parsing, and backoff math.

local Enums = require(script.Parent.Parent.Enums)
local Types = require(script.Parent.Parent.Types)
local Cookies = require(script.Parent.Cookies)

local MAX_BACKOFF = 30

local function IsRetryableMethod(method: Types.Method, retryUnsafe: boolean): boolean
	if method == Enums.Methods.Get or method == Enums.Methods.Head or method == Enums.Methods.Options then
		return true
	end
	if method == Enums.Methods.Put or method == Enums.Methods.Delete then
		return true
	end
	if method == Enums.Methods.Post or method == Enums.Methods.Patch then
		return retryUnsafe
	end
	return false
end

local function ClassifyStatus(status: number): Types.RetryReason?
	if status == 408 then
		return Enums.RetryReasons.RequestTimeout
	elseif status == 429 then
		return Enums.RetryReasons.RateLimited
	elseif status == 500 or status == 502 or status == 503 or status == 504 then
		return Enums.RetryReasons.ServerError
	end
	return nil
end

local function ClassifyError(errorCode: Types.ErrorCode?): Types.RetryReason?
	if errorCode == Enums.Errors.Timeout then
		return Enums.RetryReasons.Timeout
	elseif errorCode == Enums.Errors.Network then
		return Enums.RetryReasons.Network
	elseif errorCode == Enums.Errors.RateLimited then
		return Enums.RetryReasons.RateLimited
	end
	return nil
end

local function RetryAfterSeconds(headerValue: string?, nowEpoch: number): number?
	if headerValue == nil or type(headerValue) ~= "string" then
		return nil
	end
	local trimmed = string.match(headerValue, "^%s*(.-)%s*$") or headerValue
	if trimmed == "" then
		return nil
	end
	if string.match(trimmed, "^%d+$") ~= nil then
		return tonumber(trimmed)
	end
	local epoch = Cookies.ParseHttpDate(trimmed)
	if epoch == nil then
		return nil
	end
	return math.max(0, epoch - nowEpoch)
end

local function Backoff(retryNumber: number, retryWait: number, randomValue: number): number
	local base = math.min(retryWait * 2 ^ (retryNumber - 1), MAX_BACKOFF)
	local clampedRandom = math.clamp(randomValue, 0, 1)
	local jittered = base * (1 + 0.25 * clampedRandom)
	return math.min(jittered, MAX_BACKOFF)
end

local function Delay(retryNumber: number, retryWait: number, retryAfter: number?, randomValue: number): number?
	if retryAfter ~= nil and retryAfter > MAX_BACKOFF then
		return nil
	end
	local backoff = Backoff(retryNumber, retryWait, randomValue)
	return math.max(backoff, retryAfter or 0)
end

return table.freeze({
	IsRetryableMethod = IsRetryableMethod,
	ClassifyStatus = ClassifyStatus,
	ClassifyError = ClassifyError,
	RetryAfterSeconds = RetryAfterSeconds,
	Backoff = Backoff,
	Delay = Delay,
})
