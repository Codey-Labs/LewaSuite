local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.TokenKinds)

-- Reserved Luau keywords. `type`, `export`, and `continue` are contextual and
-- stay as Name tokens; the parser checks them by text. `const` is also
-- contextual (it stays `Name`) so it works as a variable name and as the
-- optional conditional-binding keyword in `if const x = ...` and
-- `while const x = ...`.
local keywords: { [string]: number } = {
	["and"] = T.And,
	["break"] = T.Break,
	["do"] = T.Do,
	["else"] = T.Else,
	["elseif"] = T.Elseif,
	["end"] = T.End,
	["false"] = T.False,
	["for"] = T.For,
	["function"] = T.Function,
	["if"] = T.If,
	["in"] = T.In,
	["local"] = T.Local,
	["nil"] = T.Nil,
	["not"] = T.Not,
	["or"] = T.Or,
	["repeat"] = T.Repeat,
	["return"] = T.Return,
	["then"] = T.Then,
	["true"] = T.True,
	["until"] = T.Until,
	["while"] = T.While,
}

return table.freeze(keywords)
