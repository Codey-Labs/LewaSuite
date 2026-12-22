-- Operator text and precedence used by the unparser.
local Types = require(script.Parent.Parent.Types)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)

local binary = {
	[E.BinaryOps.Or] = { text = "or", prec = 1},
	[E.BinaryOps.And] = { text = "and", prec = 2},
	[E.BinaryOps.Lt] = { text = "<", prec = 3},
	[E.BinaryOps.Le] = { text = "<=", prec = 3},
	[E.BinaryOps.Gt] = { text = ">", prec = 3},
	[E.BinaryOps.Ge] = { text = ">=", prec = 3},
	[E.BinaryOps.Ne] = { text = "~=", prec = 3},
	[E.BinaryOps.Eq] = { text = "==", prec = 3},
	[E.BinaryOps.Concat] = { text = "..", prec = 4, rightAssoc = true },
	[E.BinaryOps.Add] = { text = "+", prec = 5},
	[E.BinaryOps.Sub] = { text = "-", prec = 5},
	[E.BinaryOps.Mul] = { text = "*", prec = 6},
	[E.BinaryOps.Div] = { text = "/", prec = 6},
	[E.BinaryOps.IntDiv] = { text = "//", prec = 6},
	[E.BinaryOps.Mod] = { text = "%", prec = 6},
	[E.BinaryOps.Pow] = { text = "^", prec = 8, rightAssoc = true },
}

local compound = {
	[E.BinaryOps.Add] = "+=",
	[E.BinaryOps.Sub] = "-=",
	[E.BinaryOps.Mul] = "*=",
	[E.BinaryOps.Div] = "/=",
	[E.BinaryOps.IntDiv] = "//=",
	[E.BinaryOps.Mod] = "%=",
	[E.BinaryOps.Pow] = "^=",
	[E.BinaryOps.Concat] = "..=",
}

local unaryText = {
	[E.UnaryOps.Negate] = "-",
	[E.UnaryOps.Not] = "not ",
	[E.UnaryOps.Length] = "#",
}

return {
	binary = binary,
	compound = compound,
	unaryText = unaryText,
	unaryPrec = 7,
	castPrec = 9,
	primaryPrec = 10,
}
