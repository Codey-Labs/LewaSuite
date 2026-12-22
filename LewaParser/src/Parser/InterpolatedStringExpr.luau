-- Interpolated string expression: `text {expr} text`.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)

local InterpolatedStringExpr = {}

function InterpolatedStringExpr.parse(p: Types.ParserState): Types.Node
	local startTok = Cursor.cur(p) -- InterpBegin
	local segments = {}
	local firstToken = Cursor.advance(p) -- InterpBegin
	segments[#segments + 1] = {
		kind = E.StringParts.Text,
		value = firstToken.value,
		raw = firstToken.raw,
		location = Factory.tokenLocation(firstToken),
		startIndex = firstToken.startIndex,
		endIndex = firstToken.endIndex,
	}
	while true do
		local expr = p.ops.parseExpr(p, 0)
		segments[#segments + 1] = {
			kind = E.StringParts.Expression,
			expression = expr,
			location = expr.location,
			startIndex = expr.startIndex,
			endIndex = expr.endIndex,
		}
		local tok = Cursor.cur(p)
		if tok.kind == T.InterpMid then
			Cursor.advance(p)
			segments[#segments + 1] = {
				kind = E.StringParts.Text,
				value = tok.value,
				raw = tok.raw,
				location = Factory.tokenLocation(tok),
				startIndex = tok.startIndex,
				endIndex = tok.endIndex,
			}
		elseif tok.kind == T.InterpEnd then
			Cursor.advance(p)
			segments[#segments + 1] = {
				kind = E.StringParts.Text,
				value = tok.value,
				raw = tok.raw,
				location = Factory.tokenLocation(tok),
				startIndex = tok.startIndex,
				endIndex = tok.endIndex,
			}
			break
		else
			Factory.fail(p, "expected '}' or '`' to continue interpolated string, got " .. Cursor.describe(tok), tok)
		end
	end
	return Factory.node(p, E.Expressions.InterpolatedString, startTok, { segments = segments })
end

return InterpolatedStringExpr
