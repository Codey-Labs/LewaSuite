--!strict
--!optimize 2
-- Public symbol enums. Each member is unique userdata, not a string.

local function Symbol(label: string)
	local symbol = newproxy(true)
	getmetatable(symbol).__tostring = function()
		return "LewaSchema." .. label
	end
	return symbol
end

local Codes = {
	InvalidType = Symbol("Codes.InvalidType"),
	MissingField = Symbol("Codes.MissingField"),
	UnknownKey = Symbol("Codes.UnknownKey"),
	TooSmall = Symbol("Codes.TooSmall"),
	TooLarge = Symbol("Codes.TooLarge"),
	WrongLength = Symbol("Codes.WrongLength"),
	NotFinite = Symbol("Codes.NotFinite"),
	PatternMismatch = Symbol("Codes.PatternMismatch"),
	InvalidFormat = Symbol("Codes.InvalidFormat"),
	NotInteger = Symbol("Codes.NotInteger"),
	NotMultiple = Symbol("Codes.NotMultiple"),
	NoMatch = Symbol("Codes.NoMatch"),
	NotUnique = Symbol("Codes.NotUnique"),
	NotDense = Symbol("Codes.NotDense"),
	Custom = Symbol("Codes.Custom"),
	DefaultFailed = Symbol("Codes.DefaultFailed"),
	InvalidVersion = Symbol("Codes.InvalidVersion"),
	VersionTooNew = Symbol("Codes.VersionTooNew"),
	UpgradeFailed = Symbol("Codes.UpgradeFailed"),
}

table.freeze(Codes)

export type Code =
	typeof(Codes.InvalidType)
	| typeof(Codes.MissingField)
	| typeof(Codes.UnknownKey)
	| typeof(Codes.TooSmall)
	| typeof(Codes.TooLarge)
	| typeof(Codes.WrongLength)
	| typeof(Codes.NotFinite)
	| typeof(Codes.PatternMismatch)
	| typeof(Codes.InvalidFormat)
	| typeof(Codes.NotInteger)
	| typeof(Codes.NotMultiple)
	| typeof(Codes.NoMatch)
	| typeof(Codes.NotUnique)
	| typeof(Codes.NotDense)
	| typeof(Codes.Custom)
	| typeof(Codes.DefaultFailed)
	| typeof(Codes.InvalidVersion)
	| typeof(Codes.VersionTooNew)
	| typeof(Codes.UpgradeFailed)

local Enums = {
	Codes = Codes,
}

return table.freeze(Enums)
