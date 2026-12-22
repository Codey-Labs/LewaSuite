-- Generic type parameter lists: <T, U..., V>.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)

local Generics = {}

-- Parses an optional generic list. Returns nil when there is no '<'.
function Generics.parse(p: Types.ParserState): { Types.Node }?
	if not Cursor.at(p, T.Lt) then
		return nil
	end
	local startTok = Cursor.advance(p)
	local generics = {}
	while not Cursor.at(p, T.Gt) do
		if Cursor.at(p, T.Eof) then
			Factory.fail(p, "expected '>' to close generic parameters", Cursor.cur(p))
		end
		local nameTok = Cursor.expect(p, T.Name, "generic type name")
		local isPack = false
		if Cursor.eat(p, T.DotDotDot) then
			isPack = true
		end
		generics[#generics + 1] = Factory.node(
			p,
			if isPack then E.TypeParams.Pack else E.TypeParams.Type,
			nameTok,
			{ name = nameTok.value }
		)
		if Cursor.eat(p, T.Comma) then
			if Cursor.at(p, T.Gt) then
				break
			end
		else
			break
		end
	end
	Cursor.expect(p, T.Gt, "'>' to close generic parameters")
	return generics
end

return Generics
