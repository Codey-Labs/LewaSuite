--!strict
--!optimize 2
-- O(1) lookup sets for runtime validation of untyped callers.

local Enums = require(script.Parent.Parent.Enums)
local Types = require(script.Parent.Parent.Types)

local methodSet: { [Types.EnumSymbol<string>]: boolean } = {
	[Enums.Methods.Get] = true,
	[Enums.Methods.Post] = true,
	[Enums.Methods.Put] = true,
	[Enums.Methods.Patch] = true,
	[Enums.Methods.Delete] = true,
	[Enums.Methods.Head] = true,
	[Enums.Methods.Options] = true,
}
local errorSet: { [Types.EnumSymbol<string>]: boolean } = {
	[Enums.Errors.HttpStatus] = true,
	[Enums.Errors.Timeout] = true,
	[Enums.Errors.Network] = true,
	[Enums.Errors.HttpDisabled] = true,
	[Enums.Errors.RateLimited] = true,
	[Enums.Errors.TooLarge] = true,
	[Enums.Errors.BadURL] = true,
	[Enums.Errors.BadHeader] = true,
	[Enums.Errors.BadBody] = true,
	[Enums.Errors.BadOptions] = true,
}
local reasonSet: { [Types.EnumSymbol<string>]: boolean } = {
	[Enums.RetryReasons.Timeout] = true,
	[Enums.RetryReasons.Network] = true,
	[Enums.RetryReasons.RateLimited] = true,
	[Enums.RetryReasons.RequestTimeout] = true,
	[Enums.RetryReasons.ServerError] = true,
}
local authKindSet: { [Types.EnumSymbol<string>]: boolean } = {
	[Enums.AuthKinds.Basic] = true,
	[Enums.AuthKinds.Bearer] = true,
}
local compressionSet: { [Types.EnumSymbol<string>]: boolean } = {
	[Enums.Compression.None] = true,
	[Enums.Compression.Gzip] = true,
}
table.freeze(methodSet)
table.freeze(errorSet)
table.freeze(reasonSet)
table.freeze(authKindSet)
table.freeze(compressionSet)

local function IsMethod(value: Types.EnumSymbol<string>?): boolean
	return value ~= nil and methodSet[value] == true
end

local function IsError(value: Types.EnumSymbol<string>?): boolean
	return value ~= nil and errorSet[value] == true
end

local function IsRetryReason(value: Types.EnumSymbol<string>?): boolean
	return value ~= nil and reasonSet[value] == true
end

local function IsAuthKind(value: Types.EnumSymbol<string>?): boolean
	return value ~= nil and authKindSet[value] == true
end

local function IsCompression(value: Types.EnumSymbol<string>?): boolean
	return value ~= nil and compressionSet[value] == true
end

return table.freeze({
	IsMethod = IsMethod,
	IsError = IsError,
	IsRetryReason = IsRetryReason,
	IsAuthKind = IsAuthKind,
	IsCompression = IsCompression,
})
