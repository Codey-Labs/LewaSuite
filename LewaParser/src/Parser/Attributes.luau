-- Function attributes: @native, @checked, @deprecated, and other @name markers.
-- Parses optional argument lists and checks @deprecated arguments.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Cursor = require(script.Parent.Cursor)
local Factory = require(script.Parent.Factory)

local Attributes = {}

local function isStringLiteral(node: Types.Node?): boolean
	return node ~= nil and node.kind == E.Expressions.String
end

local function validateDeprecated(
	p: Types.ParserState,
	attrTok: Types.Token,
	args: { Types.Node }
): ()
	local function report(message: string): ()
		Factory.recordError(p, message, attrTok, nil, "AttributeError")
	end
	if #args == 0 then
		return
	end
	if #args > 1 then
		report("@deprecated can be parametrized only by 1 argument")
		return
	end
	local arg = args[1]
	if arg.kind ~= E.Expressions.Table then
		report("Unknown argument type for @deprecated")
		return
	end
	local items = arg.items or {}
	for i = 1, #items do
		local item = items[i]
		local keyString: string? = nil
		if item.kind == E.TableItems.NameKey then
			keyString = item.name
		elseif item.kind == E.TableItems.Key and isStringLiteral(item.key) then
			keyString = item.key.value :: string
		end
		if keyString == nil then
			report("Only constants keys 'use' and 'reason' are allowed for @deprecated attribute")
		elseif keyString ~= "use" and keyString ~= "reason" then
			report(
				`Unknown argument '{keyString}' for @deprecated. Only string constants for 'use' and 'reason' are allowed`
			)
		elseif not isStringLiteral(item.value) then
			report(`Only constant string allowed as value for '{keyString}'`)
		end
	end
end

-- Returns attribute names and their structured details.
function Attributes.parse(p: Types.ParserState): ({ string }, { Types.AttributeDetail })
	local names = {}
	local details: { Types.AttributeDetail } = {}
	while Cursor.at(p, T.At) do
		Cursor.advance(p)
		local nameTok = Cursor.expect(p, T.Name, "attribute name after '@'")
		local name = nameTok.value :: string
		local args: { Types.Node } = {}
		if Cursor.eat(p, T.LParen) then
			if not Cursor.at(p, T.RParen) then
				args = p.ops.parseExprList(p)
			end
			Cursor.expect(p, T.RParen, "')' to close attribute arguments")
		end
		if name == "deprecated" then
			validateDeprecated(p, nameTok, args)
		end
		names[#names + 1] = name
		details[#details + 1] = {
			name = name,
			args = args,
			raw = nameTok.raw,
		}
	end
	return names, details
end

return Attributes
