local Harness = require("./harness")
local Retry = Harness.loadFile("Internal/Retry")
local Enums = Harness.loadFile("Enums")
local suite = Harness.suite("retry")

for _, method in ipairs({ "Get", "Head", "Options", "Put", "Delete" }) do
	suite:eq(Retry.IsRetryableMethod(Enums.Methods[method], false), true, method .. " retryable by default")
end
suite:eq(Retry.IsRetryableMethod(Enums.Methods.Post, false), false, "POST not retryable by default")
suite:eq(Retry.IsRetryableMethod(Enums.Methods.Patch, false), false, "PATCH not retryable by default")
suite:eq(Retry.IsRetryableMethod(Enums.Methods.Post, true), true, "POST retryable with retryUnsafe")
suite:eq(Retry.IsRetryableMethod(Enums.Methods.Patch, true), true, "PATCH retryable with retryUnsafe")

suite:eq(Retry.ClassifyStatus(408), Enums.RetryReasons.RequestTimeout, "408 reason")
suite:eq(Retry.ClassifyStatus(429), Enums.RetryReasons.RateLimited, "429 reason")
suite:eq(Retry.ClassifyStatus(500), Enums.RetryReasons.ServerError, "500 reason")
suite:eq(Retry.ClassifyStatus(502), Enums.RetryReasons.ServerError, "502 reason")
suite:eq(Retry.ClassifyStatus(503), Enums.RetryReasons.ServerError, "503 reason")
suite:eq(Retry.ClassifyStatus(504), Enums.RetryReasons.ServerError, "504 reason")
suite:eq(Retry.ClassifyStatus(404), nil, "404 not retryable")
suite:eq(Retry.ClassifyStatus(400), nil, "400 not retryable")
suite:eq(Retry.ClassifyStatus(501), nil, "501 not retryable")

suite:eq(Retry.ClassifyError(Enums.Errors.Timeout), Enums.RetryReasons.Timeout, "timeout error reason")
suite:eq(Retry.ClassifyError(Enums.Errors.Network), Enums.RetryReasons.Network, "network error reason")
suite:eq(Retry.ClassifyError(Enums.Errors.RateLimited), Enums.RetryReasons.RateLimited, "rate error reason")
suite:eq(Retry.ClassifyError(Enums.Errors.HttpDisabled), nil, "disabled not retryable")
suite:eq(Retry.ClassifyError(Enums.Errors.TooLarge), nil, "too large not retryable")
suite:eq(Retry.ClassifyError(nil), nil, "nil error not retryable")

local fixedNow = 1445412480
suite:eq(Retry.RetryAfterSeconds("120", fixedNow), 120, "Retry-After seconds")
suite:eq(Retry.RetryAfterSeconds(" 0 ", fixedNow), 0, "Retry-After zero")
suite:eq(Retry.RetryAfterSeconds("Wed, 21 Oct 2015 07:28:00 GMT", fixedNow - 45), 45, "Retry-After date")
suite:eq(Retry.RetryAfterSeconds("Wed, 21 Oct 2015 07:28:00 GMT", fixedNow + 100), 0, "Retry-After past date clamps 0")
suite:eq(Retry.RetryAfterSeconds("not a date", fixedNow), nil, "bad Retry-After nil")
suite:eq(Retry.RetryAfterSeconds(nil, fixedNow), nil, "nil Retry-After nil")

suite:eq(Retry.Backoff(1, 1, 0), 1, "backoff first try")
suite:eq(Retry.Backoff(2, 1, 0), 2, "backoff doubles")
suite:eq(Retry.Backoff(3, 1, 0), 4, "backoff third")
suite:eq(Retry.Backoff(3, 1, 1), 5, "jitter adds 25%")
suite:eq(Retry.Backoff(10, 100, 0), 30, "backoff capped 30")
suite:eq(Retry.Backoff(10, 25, 1), 30, "jitter result capped 30")
suite:eq(Retry.Backoff(1, 0, 1), 0, "zero retryWait")

suite:eq(Retry.Delay(1, 1, nil, 0), 1, "delay backoff only")
suite:eq(Retry.Delay(1, 1, 3, 0), 3, "delay uses larger Retry-After")
suite:eq(Retry.Delay(1, 1, 0.5, 0), 1, "delay uses larger backoff")
suite:eq(Retry.Delay(1, 1, 30, 0), 30, "delay 30 allowed")
suite:eq(Retry.Delay(1, 1, 31, 0), nil, "delay over 30 stops retrying")

assert(suite:report())
