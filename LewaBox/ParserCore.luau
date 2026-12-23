--!strict
--!optimize 2
--[[
    LewaBox.ParserCore
    Private Luau lexer and parser for LewaBox. This module is self-contained.
    It returns the small AST shape that LewaBox.Sandbox and LewaBox.Parser use.
    It has no external parser dependency.
--]]

export type Position = { line: number, column: number }
export type Location = { begin: Position, end_: Position }

local KEYWORDS: { [string]: boolean } = {
	["and"] = true,
	["break"] = true,
	["do"] = true,
	["else"] = true,
	["elseif"] = true,
	["end"] = true,
	["false"] = true,
	["for"] = true,
	["function"] = true,
	["if"] = true,
	["in"] = true,
	["local"] = true,
	["nil"] = true,
	["not"] = true,
	["or"] = true,
	["repeat"] = true,
	["return"] = true,
	["then"] = true,
	["true"] = true,
	["until"] = true,
	["while"] = true,
}

local SYMBOLS3: { [string]: boolean } = {
	["..."] = true,
	["..="] = true,
	["//="] = true,
}

local SYMBOLS2: { [string]: boolean } = {
	[".."] = true,
	["::"] = true,
	["->"] = true,
	["=="] = true,
	["~="] = true,
	["<="] = true,
	[">="] = true,
	["//"] = true,
	["+="] = true,
	["-="] = true,
	["*="] = true,
	["/="] = true,
	["%="] = true,
	["^="] = true,
}

local BINARY_PRECEDENCE: { [string]: { any } } = {
	["or"] = { 1 },
	["and"] = { 2 },
	["<"] = { 3 },
	[">"] = { 3 },
	["<="] = { 3 },
	[">="] = { 3 },
	["~="] = { 3 },
	["=="] = { 3 },
	[".."] = { 4, true },
	["+"] = { 5 },
	["-"] = { 5 },
	["*"] = { 6 },
	["/"] = { 6 },
	["//"] = { 6 },
	["%"] = { 6 },
	["^"] = { 8, true },
}

local BINARY_OP: { [string]: number } = {
	["+"] = 0,
	["-"] = 1,
	["*"] = 2,
	["/"] = 3,
	["//"] = 4,
	["%"] = 5,
	["^"] = 6,
	[".."] = 7,
	["~="] = 8,
	["=="] = 9,
	["<"] = 10,
	["<="] = 11,
	[">"] = 12,
	[">="] = 13,
	["and"] = 14,
	["or"] = 15,
}

local COMPOUND_OP: { [string]: number } = {
	["+="] = 0,
	["-="] = 1,
	["*="] = 2,
	["/="] = 3,
	["//="] = 4,
	["%="] = 5,
	["^="] = 6,
	["..="] = 7,
}

local UNARY_OP: { [string]: number } = {
	["not"] = 0,
	["-"] = 1,
	["#"] = 2,
}

local function isNameStart(b: number): boolean
	return (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95
end

local function isNameChar(b: number): boolean
	return isNameStart(b) or (b >= 48 and b <= 57)
end

local function isDigit(b: number): boolean
	return b >= 48 and b <= 57
end

local function isHexDigit(b: number): boolean
	return isDigit(b) or (b >= 65 and b <= 70) or (b >= 97 and b <= 102)
end

local function isSpaceByte(b: number): boolean
	return b == 32 or b == 9 or b == 10 or b == 11 or b == 12 or b == 13
end

local function charAt(src: string, index: number): string
	return string.sub(src, index, index)
end

local function longBracketAt(src: string, pos: number): (number?, number)
	if string.byte(src, pos) ~= 91 then
		return nil, pos
	end
	local j = pos + 1
	while string.byte(src, j) == 61 do
		j += 1
	end
	if string.byte(src, j) == 91 then
		return j - pos - 1, j + 1
	end
	return nil, pos
end

local function throwParseError(message: string, line: number, col: number): never
	error({ __lewaparser = true, message = message, line = line, col = col }, 0)
	return nil :: never
end

local ESCAPE_MAP: { [number]: number } = {
	[97] = 7, -- a
	[98] = 8, -- b
	[102] = 12, -- f
	[110] = 10, -- n
	[114] = 13, -- r
	[116] = 9, -- t
	[118] = 11, -- v
}

local function hexValue(b: number): number
	if b >= 48 and b <= 57 then
		return b - 48
	elseif b >= 65 and b <= 70 then
		return b - 55
	elseif b >= 97 and b <= 102 then
		return b - 87
	end
	return -1
end

local function decodeEscapes(raw: string, errLine: number, errCol: number): string
	if not string.find(raw, "\\", 1, true) then
		return raw
	end

	local out: { string } = {}
	local n = #raw
	local i = 1
	while i <= n do
		local b = string.byte(raw, i)
		if b ~= 92 then
			out[#out + 1] = string.char(b)
			i += 1
			continue
		end

		if i == n then
			throwParseError("String literal contains malformed escape sequence", errLine, errCol)
		end

		local esc = string.byte(raw, i + 1)
		i += 2

		if esc == 10 then
			out[#out + 1] = "\n"
		elseif esc == 13 then
			out[#out + 1] = "\n"
			if i <= n and string.byte(raw, i) == 10 then
				i += 1
			end
		elseif esc == 120 then -- x
			if i + 1 > n then
				throwParseError("String literal contains malformed escape sequence", errLine, errCol)
			end
			local h1 = hexValue(string.byte(raw, i))
			local h2 = hexValue(string.byte(raw, i + 1))
			if h1 < 0 or h2 < 0 then
				throwParseError("String literal contains malformed escape sequence", errLine, errCol)
			end
			out[#out + 1] = string.char(h1 * 16 + h2)
			i += 2
		elseif esc == 122 then -- z
			while i <= n and isSpaceByte(string.byte(raw, i)) do
				i += 1
			end
		elseif esc == 117 then -- u
			if i > n or string.byte(raw, i) ~= 123 then
				throwParseError("String literal contains malformed escape sequence", errLine, errCol)
			end
			i += 1
			local code = 0
			local digits = 0
			while i <= n do
				local cb = string.byte(raw, i)
				if cb == 125 then
					break
				end
				local hv = hexValue(cb)
				if hv < 0 then
					throwParseError("String literal contains malformed escape sequence", errLine, errCol)
				end
				code = code * 16 + hv
				digits += 1
				i += 1
				if digits > 8 then
					throwParseError("String literal contains malformed escape sequence", errLine, errCol)
				end
			end
			if digits == 0 or i > n or string.byte(raw, i) ~= 125 then
				throwParseError("String literal contains malformed escape sequence", errLine, errCol)
			end
			i += 1
			if code > 0x10FFFF then
				throwParseError("String literal contains malformed escape sequence", errLine, errCol)
			end
			out[#out + 1] = utf8.char(code)
		elseif isDigit(esc) then
			local code = esc - 48
			local count = 0
			while count < 2 and i <= n do
				local db = string.byte(raw, i)
				if not isDigit(db) then
					break
				end
				code = code * 10 + (db - 48)
				i += 1
				count += 1
			end
			if code > 255 then
				throwParseError("String literal contains malformed escape sequence", errLine, errCol)
			end
			out[#out + 1] = string.char(code)
		else
			local mapped = ESCAPE_MAP[esc]
			if mapped then
				out[#out + 1] = string.char(mapped)
			else
				out[#out + 1] = string.char(esc)
			end
		end
	end

	return table.concat(out)
end

local function normalizeLongString(raw: string): string
	raw = string.gsub(raw, "^\r?\n", "")
	raw = string.gsub(raw, "\r\n", "\n")
	return raw
end

local function numberValue(text: string): number
	local clean = string.gsub(text, "_", "")
	local lower = string.lower(string.sub(clean, 1, 2))
	if lower == "0b" then
		return tonumber(string.sub(clean, 3), 2) or 0
	end
	return tonumber(clean) or 0
end

type Token = {
	kind: string,
	text: string,
	value: any,
	line: number,
	col: number,
	endLine: number,
	endCol: number,
}

local function tokenize(src: string, baseLine: number?, baseCol: number?): ({ Token }, number, number)
	local n = #src
	local pos = 1
	local line = baseLine or 0
	local col = baseCol or 0
	local tokens: { Token } = {}

	local function advance(count: number?): ()
		local steps = count or 1
		for _ = 1, steps do
			if pos > n then
				return
			end
			local b = string.byte(src, pos)
			if b == 13 then
				if pos < n and string.byte(src, pos + 1) == 10 then
					pos += 2
				else
					pos += 1
				end
				line += 1
				col = 0
			elseif b == 10 then
				pos += 1
				line += 1
				col = 0
			else
				pos += 1
				col += 1
			end
		end
	end

	local function add(kind: string, text: string, value: any, startLine: number, startCol: number): ()
		tokens[#tokens + 1] = {
			kind = kind,
			text = text,
			value = value,
			line = startLine,
			col = startCol,
			endLine = line,
			endCol = col,
		}
	end

	local function skipLongAt(level: number, contentStart: number): ()
		local close = "]" .. string.rep("=", level) .. "]"
		local _, closeEnd = string.find(src, close, contentStart, true)
		if not closeEnd then
			throwParseError("Unfinished long string or comment", line, col)
		end
		advance((closeEnd :: number) - pos + 1)
	end

	local skipExprInBraces: () -> ()
	local function skipInterpRaw(): ()
		advance() -- opening backtick
		while pos <= n do
			local c = charAt(src, pos)
			if c == "\\" then
				advance()
				if pos <= n then
					advance()
				end
			elseif c == "`" then
				advance()
				return
			elseif c == "{" then
				advance()
				skipExprInBraces()
				if pos <= n then
					advance()
				end
			else
				advance()
			end
		end
		throwParseError("Unfinished interpolated string", line, col)
	end

	local function skipQuotedEscape(): ()
		if pos > n then
			return
		end
		if charAt(src, pos) == "z" then
			advance()
			while pos <= n and isSpaceByte(string.byte(src, pos)) do
				advance()
			end
		else
			advance()
		end
	end

	local function skipQuotedRaw(): ()
		local quote = charAt(src, pos)
		local sl, sc = line, col
		advance()
		while pos <= n do
			local c = charAt(src, pos)
			if c == "\\" then
				advance()
				skipQuotedEscape()
			elseif c == quote then
				advance()
				return
			elseif c == "\n" or c == "\r" then
				throwParseError("Unfinished string", sl, sc)
			else
				advance()
			end
		end
		throwParseError("Unfinished string", sl, sc)
	end

	local function skipComment(): ()
		advance(2)
		local level, contentStart = longBracketAt(src, pos)
		if level then
			skipLongAt(level, contentStart)
		else
			while pos <= n do
				local b = string.byte(src, pos)
				if b == 10 or b == 13 then
					break
				end
				advance()
			end
		end
	end

	skipExprInBraces = function(): ()
		local depth = 1
		while pos <= n and depth > 0 do
			local c = charAt(src, pos)
			if c == '"' or c == "'" then
				skipQuotedRaw()
			elseif c == "`" then
				skipInterpRaw()
			elseif c == "-" and charAt(src, pos + 1) == "-" then
				skipComment()
			elseif c == "[" then
				local level, contentStart = longBracketAt(src, pos)
				if level then
					skipLongAt(level, contentStart)
				else
					advance()
				end
			elseif c == "{" then
				depth += 1
				advance()
			elseif c == "}" then
				depth -= 1
				if depth > 0 then
					advance()
				end
			else
				advance()
			end
		end
		if depth > 0 then
			throwParseError("Unfinished interpolated string", line, col)
		end
	end

	local function scanNumber(): ()
		local sl, sc, sp = line, col, pos
		local firstTwo = string.lower(string.sub(src, pos, pos + 1))
		if firstTwo == "0x" then
			advance(2)
			while pos <= n and (isHexDigit(string.byte(src, pos)) or string.byte(src, pos) == 95) do
				advance()
			end
		elseif firstTwo == "0b" then
			advance(2)
			while pos <= n do
				local b = string.byte(src, pos)
				if b == 48 or b == 49 or b == 95 then
					advance()
				else
					break
				end
			end
		else
			while pos <= n and (isDigit(string.byte(src, pos)) or string.byte(src, pos) == 95) do
				advance()
			end
			if charAt(src, pos) == "." and charAt(src, pos + 1) ~= "." then
				advance()
				while pos <= n and (isDigit(string.byte(src, pos)) or string.byte(src, pos) == 95) do
					advance()
				end
			end
			local e = charAt(src, pos)
			if e == "e" or e == "E" then
				local j = pos + 1
				if charAt(src, j) == "+" or charAt(src, j) == "-" then
					j += 1
				end
				if isDigit(string.byte(src, j)) then
					advance(j - pos)
					while pos <= n and (isDigit(string.byte(src, pos)) or string.byte(src, pos) == 95) do
						advance()
					end
				end
			end
		end
		local text = string.sub(src, sp, pos - 1)
		add("number", text, numberValue(text), sl, sc)
	end

	local function scanQuotedString(): ()
		local sl, sc, sp = line, col, pos
		local quote = charAt(src, pos)
		advance()
		local contentStart = pos
		while pos <= n do
			local c = charAt(src, pos)
			if c == "\\" then
				advance()
				skipQuotedEscape()
			elseif c == quote then
				break
			elseif c == "\n" or c == "\r" then
				throwParseError("Unfinished string", sl, sc)
			else
				advance()
			end
		end
		if pos > n then
			throwParseError("Unfinished string", sl, sc)
		end
		local raw = string.sub(src, contentStart, pos - 1)
		advance()
		local value = decodeEscapes(raw, sl, sc)
		add("string", string.sub(src, sp, pos - 1), value, sl, sc)
	end

	local function scanLongString(level: number, contentStart: number): ()
		local sl, sc, sp = line, col, pos
		local close = "]" .. string.rep("=", level) .. "]"
		local closeStart, closeEnd = string.find(src, close, contentStart, true)
		if not closeStart or not closeEnd then
			throwParseError("Unfinished long string", sl, sc)
		end
		local raw = string.sub(src, contentStart, (closeStart :: number) - 1)
		local value = normalizeLongString(raw)
		advance((closeEnd :: number) - pos + 1)
		add("string", string.sub(src, sp, pos - 1), value, sl, sc)
	end

	local function scanInterp(): ()
		local sl, sc, sp = line, col, pos
		advance() -- opening backtick
		local parts: { any } = {}
		local chunkStart = pos

		local function pushStringChunk(endPos: number): ()
			local raw = string.sub(src, chunkStart, endPos)
			parts[#parts + 1] = { kind = "str", value = decodeEscapes(raw, sl, sc) }
		end

		while true do
			if pos > n then
				throwParseError("Unfinished interpolated string", sl, sc)
			end
			local c = charAt(src, pos)
			if c == "`" then
				pushStringChunk(pos - 1)
				advance()
				break
			elseif c == "\\" then
				advance()
				if pos <= n then
					advance()
				end
			elseif c == "{" then
				pushStringChunk(pos - 1)
				advance()
				local exprLine, exprCol = line, col
				local exprStart = pos
				skipExprInBraces()
				if pos > n then
					throwParseError("Unfinished interpolated string", sl, sc)
				end
				local code = string.sub(src, exprStart, pos - 1)
				parts[#parts + 1] = { kind = "expr", code = code, line = exprLine, col = exprCol }
				advance() -- closing brace
				chunkStart = pos
			elseif c == "\r" or c == "\n" then
				advance()
				chunkStart = chunkStart -- keep raw chunk; advance handles line tracking
			else
				advance()
			end
		end

		add("interp", string.sub(src, sp, pos - 1), parts, sl, sc)
	end

			local function scanSymbol(): ()
			local sl, sc = line, col
		local three = string.sub(src, pos, pos + 2)
		if SYMBOLS3[three] then
			advance(3)
			add("symbol", three, nil, sl, sc)
			return
		end
		local two = string.sub(src, pos, pos + 1)
		if SYMBOLS2[two] then
			advance(2)
			add("symbol", two, nil, sl, sc)
			return
		end
		local one = charAt(src, pos)
		if string.find("+-*/%^#=<>(){}[];:,.?|&@", one, 1, true) then
			advance()
			add("symbol", one, nil, sl, sc)
			return
		end
		throwParseError("Unexpected character '" .. one .. "'", sl, sc)
	end

	while pos <= n do
		local b = string.byte(src, pos)
		if isSpaceByte(b) then
			advance()
		elseif b == 45 and charAt(src, pos + 1) == "-" then
			skipComment()
		elseif pos == 1 and b == 35 and charAt(src, pos + 1) == "!" then
			while pos <= n do
				local nb = string.byte(src, pos)
				if nb == 10 or nb == 13 then
					break
				end
				advance()
			end
		elseif isNameStart(b) then
			local sl, sc, sp = line, col, pos
			while pos <= n and isNameChar(string.byte(src, pos)) do
				advance()
			end
			local text = string.sub(src, sp, pos - 1)
			add(if KEYWORDS[text] then "keyword" else "name", text, nil, sl, sc)
		elseif isDigit(b) or (b == 46 and isDigit(string.byte(src, pos + 1))) then
			scanNumber()
		elseif b == 34 or b == 39 then
			scanQuotedString()
		elseif b == 91 then
			local level, contentStart = longBracketAt(src, pos)
			if level then
				scanLongString(level, contentStart)
			else
				scanSymbol()
			end
		elseif b == 96 then
			scanInterp()
		else
			scanSymbol()
		end
	end

	return tokens, line, col
end

local P: any = {}

local function peek(p: any, offset: number?): Token
	local idx = p.i + (offset or 0)
	local t = p.tokens[idx]
	if t then
		return t
	end
	return p.tokens[#p.tokens]
end

local function advance(p: any): Token
	local t = p.tokens[p.i]
	if t and t.kind ~= "eof" then
		p.i += 1
		p.last = t
	end
	return t or p.tokens[#p.tokens]
end

local function isSym(p: any, text: string, offset: number?): boolean
	local t = peek(p, offset)
	return t.kind == "symbol" and t.text == text
end

local function isKw(p: any, text: string, offset: number?): boolean
	local t = peek(p, offset)
	return t.kind == "keyword" and t.text == text
end

local function acceptSym(p: any, text: string): Token?
	if isSym(p, text) then
		return advance(p)
	end
	return nil
end

local function fail(p: any, message: string): never
	local t = peek(p)
	return throwParseError(message, t.line, t.col)
end

local function expectSym(p: any, text: string): Token
	if not isSym(p, text) then
		local t = peek(p)
		fail(p, "Expected '" .. text .. "', got '" .. t.text .. "'")
	end
	return advance(p)
end

local function expectKw(p: any, text: string): Token
	if not isKw(p, text) then
		local t = peek(p)
		fail(p, "Expected '" .. text .. "', got '" .. t.text .. "'")
	end
	return advance(p)
end

local function expectName(p: any, what: string?): Token
	local t = peek(p)
	if t.kind ~= "name" then
		fail(p, "Expected " .. (what or "name") .. ", got '" .. t.text .. "'")
	end
	return advance(p)
end

local function posOf(t: Token, useEnd: boolean?): Position
	if useEnd then
		return { line = t.endLine, column = t.endCol }
	end
	return { line = t.line, column = t.col }
end

local function locOf(t: Token): Location
	return {
		begin = { line = t.line, column = t.col },
		end_ = { line = t.endLine, column = t.endCol },
	}
end

local function endPosOf(p: any): Position
	local t = p.last or peek(p)
	return { line = t.endLine, column = t.endCol }
end

function P.resolve(p: any, name: string): any
	local scopes = p.scopes
	for i = #scopes, 1, -1 do
		local v = scopes[i][name]
		if v then
			return v
		end
	end
	return nil
end

function P.declare(p: any, binding: any, isConst: boolean?): any
	local variable: any = {
		name = binding.name,
		location = binding.location,
		annotation = binding.annotation,
		isConst = isConst or false,
		shadow = P.resolve(p, binding.name),
		functionDepth = p.functionDepth,
		loopDepth = p.loopDepth,
	}
	p.scopes[#p.scopes][binding.name] = variable
	return variable
end

function P.pushScope(p: any): ()
	table.insert(p.scopes, {})
end

function P.popScope(p: any): ()
	table.remove(p.scopes)
end

-- Types ----------------------------------------------------------------------

function P.parseTypeOrPack(p: any): any
	if isSym(p, "...") then
		local startTok = advance(p)
		local inner = P.parseType(p)
		return {
			kind = "TypePackVariadic",
			location = { begin = posOf(startTok), end_ = inner.location.end_ },
		}
	end
	return P.parseType(p)
end

function P.parseType(p: any): any
	local left = P.parseTypeIntersection(p)
	while isSym(p, "|") do
		advance(p)
		local right = P.parseTypeIntersection(p)
		left = {
			kind = "TypeUnion",
			types = { left, right },
			location = { begin = left.location.begin, end_ = right.location.end_ },
		}
	end
	return left
end

function P.parseTypeIntersection(p: any): any
	local left = P.parseTypeSuffix(p)
	while isSym(p, "&") do
		advance(p)
		local right = P.parseTypeSuffix(p)
		left = {
			kind = "TypeIntersection",
			types = { left, right },
			location = { begin = left.location.begin, end_ = right.location.end_ },
		}
	end
	return left
end

function P.parseTypeSuffix(p: any): any
	local node = P.parseTypePrimary(p)
	while isSym(p, "?") do
		local q = advance(p)
		node = {
			kind = "TypeOptional",
			location = { begin = node.location.begin, end_ = posOf(q, true) },
		}
	end
	return node
end

function P.parseGenericList(p: any): { any }
	if not isSym(p, "<") then
		return {}
	end
	advance(p)
	local list: { any } = {}
	if acceptSym(p, ">") then
		return list
	end
	while true do
		local nameTok = expectName(p, "generic name")
		local isPack = false
		if acceptSym(p, "...") then
			isPack = true
		end
		if acceptSym(p, "=") then
			P.parseTypeOrPack(p)
		end
		list[#list + 1] = {
			kind = if isPack then "GenericTypePack" else "GenericType",
			name = nameTok.text,
			location = locOf(nameTok),
		}
		if acceptSym(p, ",") then
			if isSym(p, ">") then
				break
			end
		else
			break
		end
	end
	expectSym(p, ">")
	return list
end

function P.parseTableType(p: any): any
	local openTok = expectSym(p, "{")
	while not isSym(p, "}") do
		local t = peek(p)
		if t.kind == "eof" then
			fail(p, "Unfinished table type")
		end
		if t.kind == "name" and (t.text == "read" or t.text == "write") then
			local nt = peek(p, 1)
			if nt.kind == "name" or (nt.kind == "symbol" and nt.text == "[") then
				advance(p)
			end
		end
		if acceptSym(p, "[") then
			P.parseType(p)
			expectSym(p, "]")
			expectSym(p, ":")
			P.parseType(p)
		elseif peek(p).kind == "name" and isSym(p, ":", 1) then
			advance(p)
			advance(p)
			P.parseType(p)
		else
			P.parseType(p)
		end
		if acceptSym(p, ",") or acceptSym(p, ";") then
			if isSym(p, "}") then
				break
			end
		else
			break
		end
	end
	local closeTok = expectSym(p, "}")
	return {
		kind = "TypeTable",
		props = {},
		location = { begin = posOf(openTok), end_ = posOf(closeTok, true) },
	}
end

function P.parseTypeParenOrFunction(p: any, beginPos: Position?): any
	local openTok = expectSym(p, "(")
	local startPos = beginPos or posOf(openTok)
	local nodes: { any } = {}
	local named = false
	local sawPack = false

	if not isSym(p, ")") then
		while true do
			if isSym(p, "...") then
				sawPack = true
				P.parseTypeOrPack(p)
			elseif peek(p).kind == "name" and isSym(p, ":", 1) then
				named = true
				advance(p)
				advance(p)
				P.parseTypeOrPack(p)
			elseif peek(p).kind == "name" and isSym(p, "...", 1) then
				sawPack = true
				advance(p)
				advance(p)
			else
				nodes[#nodes + 1] = P.parseType(p)
			end
			if acceptSym(p, ",") then
				if isSym(p, ")") then
					break
				end
			else
				break
			end
		end
	end

	local closeTok = expectSym(p, ")")

	if isSym(p, "->") then
		advance(p)
		local returnType = P.parseTypeOrPack(p)
		return {
			kind = "TypeFunction",
			attributes = {},
			generics = {},
			genericPacks = {},
			argTypes = { types = nodes },
			argNames = {},
			returnTypes = returnType,
			location = { begin = startPos, end_ = returnType.location.end_ },
		}
	end

	if #nodes == 1 and not named and not sawPack then
		return nodes[1]
	end

	return {
		kind = "TypePackExplicit",
		location = { begin = startPos, end_ = posOf(closeTok, true) },
	}
end

function P.parseTypeArgs(p: any): ()
	expectSym(p, "<")
	if acceptSym(p, ">") then
		return
	end
	while true do
		P.parseTypeOrPack(p)
		if acceptSym(p, ",") then
			if isSym(p, ">") then
				break
			end
		else
			break
		end
	end
	expectSym(p, ">")
end

function P.parseTypePrimary(p: any): any
	local t = peek(p)
	if t.kind == "keyword" and (t.text == "nil" or t.text == "true" or t.text == "false") then
		advance(p)
		return { kind = "TypeReference", name = t.text, location = locOf(t) }
	elseif t.kind == "string" then
		advance(p)
		return { kind = "TypeSingletonString", value = t.value, location = locOf(t) }
	elseif t.kind == "symbol" and t.text == "..." then
		return P.parseTypeOrPack(p)
	elseif t.kind == "symbol" and t.text == "(" then
		return P.parseTypeParenOrFunction(p)
	elseif t.kind == "symbol" and t.text == "<" then
		local startPos = posOf(t)
		P.parseGenericList(p)
		return P.parseTypeParenOrFunction(p, startPos)
	elseif t.kind == "symbol" and t.text == "{" then
		return P.parseTableType(p)
	elseif t.kind == "name" then
		if t.text == "typeof" and isSym(p, "(", 1) then
			local startTok = advance(p)
			advance(p)
			local expr = P.parseExpr(p)
			local closeTok = expectSym(p, ")")
			return {
				kind = "TypeTypeof",
				expr = expr,
				location = { begin = posOf(startTok), end_ = posOf(closeTok, true) },
			}
		end
		local nameTok = advance(p)
		if acceptSym(p, "...") then
			return {
				kind = "TypePackGeneric",
				name = nameTok.text,
				location = { begin = posOf(nameTok), end_ = endPosOf(p) },
			}
		end
		if acceptSym(p, ".") then
			expectName(p, "type name")
		end
		if isSym(p, "<") then
			P.parseTypeArgs(p)
		end
		return {
			kind = "TypeReference",
			name = nameTok.text,
			location = { begin = posOf(nameTok), end_ = endPosOf(p) },
		}
	end
			return fail(p, "Expected type, got '" .. t.text .. "'")
end

-- Expressions ----------------------------------------------------------------

function P.parseExpr(p: any): any
	return P.parseSubExpr(p, 1)
end

function P.parseExprList(p: any): { any }
	local list: { any } = { P.parseExpr(p) }
	while acceptSym(p, ",") do
		list[#list + 1] = P.parseExpr(p)
	end
	return list
end

function P.parseSubExpr(p: any, minPrec: number): any
	local left = P.parseUnary(p)
	while true do
		local t = peek(p)
		if t.kind ~= "symbol" and t.kind ~= "keyword" then
			break
		end
		local info = BINARY_PRECEDENCE[t.text]
		if not info or info[1] < minPrec then
			break
		end
		advance(p)
		local nextMin = if info[2] then info[1] else info[1] + 1
		local right = P.parseSubExpr(p, nextMin)
		left = {
			kind = "ExprBinary",
			op = BINARY_OP[t.text],
			left = left,
			right = right,
			location = { begin = left.location.begin, end_ = right.location.end_ },
		}
	end
	return left
end

function P.parseUnary(p: any): any
	local t = peek(p)
	if (t.kind == "keyword" and t.text == "not") or (t.kind == "symbol" and (t.text == "-" or t.text == "#")) then
		advance(p)
		local operand = P.parseSubExpr(p, 7)
		return {
			kind = "ExprUnary",
			op = UNARY_OP[t.text],
			expr = operand,
			location = { begin = posOf(t), end_ = operand.location.end_ },
		}
	end
	return P.parseAssertion(p)
end

function P.parseAssertion(p: any): any
	local expr = P.parseSimpleExpr(p)
	while isSym(p, "::") do
		advance(p)
		local annotation = P.parseType(p)
		expr = {
			kind = "ExprTypeAssertion",
			expr = expr,
			annotation = annotation,
			location = { begin = expr.location.begin, end_ = annotation.location.end_ },
		}
	end
	return expr
end

function P.parseSimpleExpr(p: any): any
	local t = peek(p)
	if t.kind == "keyword" then
		if t.text == "nil" then
			advance(p)
			return { kind = "ExprConstantNil", location = locOf(t) }
		elseif t.text == "true" or t.text == "false" then
			advance(p)
			return { kind = "ExprConstantBool", value = t.text == "true", location = locOf(t) }
		elseif t.text == "function" then
			local funcTok = advance(p)
			return P.parseFunctionBody(p, nil, false, funcTok)
		elseif t.text == "if" then
			return P.parseIfElseExpr(p)
		end
	elseif t.kind == "number" then
		advance(p)
		return { kind = "ExprConstantNumber", value = t.value, parseResult = "Ok", location = locOf(t) }
	elseif t.kind == "string" then
		advance(p)
		return { kind = "ExprConstantString", value = t.value, quoteStyle = 1, location = locOf(t) }
	elseif t.kind == "interp" then
		advance(p)
		return P.parseInterpToken(p, t)
	elseif t.kind == "symbol" then
		if t.text == "..." then
			advance(p)
			return { kind = "ExprVarargs", location = locOf(t) }
		elseif t.text == "{" then
			return P.parseTable(p)
		elseif t.text == "(" then
			return P.parsePostfixExpr(p)
		elseif t.text == "@" then
			P.parseAttributes(p)
			local funcTok = expectKw(p, "function")
			return P.parseFunctionBody(p, nil, false, funcTok)
		end
	elseif t.kind == "name" then
		return P.parsePostfixExpr(p)
	end
			return fail(p, "Expected expression, got '" .. t.text .. "'")
end

function P.parseIfElseExpr(p: any): any
	local startTok = expectKw(p, "if")
	local condition = P.parseExpr(p)
	expectKw(p, "then")
	local trueExpr = P.parseExpr(p)
	local root: any = {
		kind = "ExprIfElse",
		condition = condition,
		hasThen = true,
		trueExpr = trueExpr,
		hasElse = false,
		falseExpr = trueExpr,
		location = { begin = posOf(startTok), end_ = trueExpr.location.end_ },
	}
	local tail = root
	while isKw(p, "elseif") do
		advance(p)
		local cond = P.parseExpr(p)
		expectKw(p, "then")
		local value = P.parseExpr(p)
		local node: any = {
			kind = "ExprIfElse",
			condition = cond,
			hasThen = true,
			trueExpr = value,
			hasElse = false,
			falseExpr = value,
			location = { begin = cond.location.begin, end_ = value.location.end_ },
		}
		tail.hasElse = true
		tail.falseExpr = node
		tail = node
	end
	if isKw(p, "else") then
		advance(p)
		local elseExpr = P.parseExpr(p)
		tail.hasElse = true
		tail.falseExpr = elseExpr
		tail.location.end_ = elseExpr.location.end_
	end
	local finalPos = tail.location.end_
	local n: any = root
	while n do
		n.location.end_ = finalPos
		local nxt = n.falseExpr
		if type(nxt) == "table" and nxt.kind == "ExprIfElse" then
			n = nxt
		else
			break
		end
	end
	return root
end

function P.parseInterpToken(p: any, t: Token): any
	local strings: { string } = {}
	local expressions: { any } = {}
	local parts: { any } = t.value or {}
	for _, part in ipairs(parts) do
		if part.kind == "str" then
			strings[#strings + 1] = part.value
		else
			local subTokens, subEndLine, subEndCol = tokenize(part.code, part.line, part.col)
			subTokens[#subTokens + 1] = {
				kind = "eof",
				text = "<eof>",
				value = nil,
				line = subEndLine,
				col = subEndCol,
				endLine = subEndLine,
				endCol = subEndCol,
			}
			local sp: any = {
				tokens = subTokens,
				i = 1,
				last = nil,
				scopes = p.scopes,
				functionDepth = p.functionDepth,
				loopDepth = p.loopDepth,
			}
			local expr = P.parseExpr(sp)
			if peek(sp).kind ~= "eof" then
				fail(sp, "Unexpected token in interpolated expression")
			end
			expressions[#expressions + 1] = expr
		end
	end
	return {
		kind = "ExprInterpString",
		strings = strings,
		expressions = expressions,
		location = locOf(t),
	}
end

function P.parsePostfixExpr(p: any): any
	local startTok = peek(p)
	local expr: any
	if startTok.kind == "name" then
		advance(p)
		local localVar = P.resolve(p, startTok.text)
		if localVar then
			expr = {
				kind = "ExprLocal",
				location = locOf(startTok),
				["local"] = localVar,
				upvalue = localVar.functionDepth < p.functionDepth,
			}
		else
			expr = { kind = "ExprGlobal", location = locOf(startTok), name = startTok.text }
		end
	elseif isSym(p, "(") then
		advance(p)
		local inner = P.parseExpr(p)
		local closeTok = expectSym(p, ")")
		expr = {
			kind = "ExprGroup",
			expr = inner,
			location = { begin = posOf(startTok), end_ = posOf(closeTok, true) },
		}
	else
		fail(p, "Expected identifier or '(', got '" .. startTok.text .. "'")
	end
	return P.parsePostfixChain(p, expr, posOf(startTok))
end

function P.parsePostfixChain(p: any, expr: any, startPos: Position): any
	while true do
		local t = peek(p)
		if t.kind == "symbol" and t.text == "." then
			advance(p)
			local nameTok = expectName(p, "field name")
			expr = {
				kind = "ExprIndexName",
				expr = expr,
				index = nameTok.text,
				indexLocation = locOf(nameTok),
				opPosition = { line = t.line, column = t.col },
				op = 46,
				location = { begin = startPos, end_ = posOf(nameTok, true) },
			}
		elseif t.kind == "symbol" and t.text == "[" then
			advance(p)
			local index = P.parseExpr(p)
			local closeTok = expectSym(p, "]")
			expr = {
				kind = "ExprIndexExpr",
				expr = expr,
				index = index,
				location = { begin = startPos, end_ = posOf(closeTok, true) },
			}
		elseif t.kind == "symbol" and t.text == ":" then
			advance(p)
			local nameTok = expectName(p, "method name")
			local func: any = {
				kind = "ExprIndexName",
				expr = expr,
				index = nameTok.text,
				indexLocation = locOf(nameTok),
				opPosition = { line = t.line, column = t.col },
				op = 58,
				location = { begin = startPos, end_ = posOf(nameTok, true) },
			}
			local typeArgs = nil
			if isSym(p, "<") and isSym(p, "<", 1) then
				typeArgs = P.parseTypeInstantiation(p)
			end
			expr = P.parseFunctionArgs(p, func, true, typeArgs)
		elseif (t.kind == "symbol" and (t.text == "(" or t.text == "{")) or t.kind == "string" then
			expr = P.parseFunctionArgs(p, expr, false, nil)
		elseif t.kind == "symbol" and t.text == "<" and isSym(p, "<", 1) then
			local typeArgs = P.parseTypeInstantiation(p)
			local nt = peek(p)
			if (nt.kind == "symbol" and (nt.text == "(" or nt.text == "{")) or nt.kind == "string" then
				expr = P.parseFunctionArgs(p, expr, false, typeArgs)
			else
				local endPos = endPosOf(p)
				expr = {
					kind = "ExprInstantiate",
					expr = expr,
					typeArguments = typeArgs,
					location = { begin = startPos, end_ = endPos },
				}
			end
		else
			break
		end
	end
	return expr
end

function P.parseTypeInstantiation(p: any): { any }
	expectSym(p, "<")
	expectSym(p, "<")
	local args: { any } = {}
	if not (isSym(p, ">") and isSym(p, ">", 1)) then
		while true do
			args[#args + 1] = P.parseTypeOrPack(p)
			if acceptSym(p, ",") then
				if isSym(p, ">") then
					break
				end
			else
				break
			end
		end
	end
	expectSym(p, ">")
	expectSym(p, ">")
	return args
end

function P.parseFunctionArgs(p: any, func: any, selfCall: boolean, typeArgs: any): any
	local first = peek(p)
	local args: { any } = {}
	if first.kind == "symbol" and first.text == "(" then
		advance(p)
		if not isSym(p, ")") then
			args = P.parseExprList(p)
		end
		expectSym(p, ")")
	elseif first.kind == "symbol" and first.text == "{" then
		args[1] = P.parseTable(p)
	elseif first.kind == "string" then
		advance(p)
		args[1] = { kind = "ExprConstantString", value = first.value, quoteStyle = 1, location = locOf(first) }
	else
		fail(p, "Expected function call arguments, got '" .. first.text .. "'")
	end
	local endPos = endPosOf(p)
	return {
		kind = "ExprCall",
		func = func,
		args = args,
		self = selfCall,
		typeArguments = typeArgs or {},
		argLocation = { begin = posOf(first), end_ = endPos },
		location = { begin = func.location.begin, end_ = endPos },
	}
end

function P.parseTable(p: any): any
	local openTok = expectSym(p, "{")
	local items: { any } = {}
	while not isSym(p, "}") do
		local t = peek(p)
		if t.kind == "eof" then
			fail(p, "Unfinished table constructor")
		end
		if isSym(p, "[") then
			advance(p)
			local key = P.parseExpr(p)
			expectSym(p, "]")
			expectSym(p, "=")
			local value = P.parseExpr(p)
			items[#items + 1] = { kind = "General", key = key, value = value }
		elseif t.kind == "name" and isSym(p, "=", 1) then
			advance(p)
			advance(p)
			local value = P.parseExpr(p)
			local key: any = {
				kind = "ExprConstantString",
				value = t.text,
				quoteStyle = 3,
				location = locOf(t),
			}
			if value.kind == "ExprFunction" then
				value.debugname = t.text
			end
			items[#items + 1] = { kind = "Record", key = key, value = value }
		else
			local value = P.parseExpr(p)
			items[#items + 1] = { kind = "List", value = value }
		end
		if acceptSym(p, ",") or acceptSym(p, ";") then
			if isSym(p, "}") then
				break
			end
		else
			break
		end
	end
	local closeTok = expectSym(p, "}")
	return {
		kind = "ExprTable",
		items = items,
		location = { begin = posOf(openTok), end_ = posOf(closeTok, true) },
	}
end

function P.parseAttributes(p: any): { any }
	local attrs: { any } = {}
	while isSym(p, "@") do
		advance(p)
		if acceptSym(p, "[") then
			local depth = 1
			while depth > 0 do
				local t = peek(p)
				if t.kind == "eof" then
					fail(p, "Unfinished attribute list")
				end
				if t.kind == "symbol" and t.text == "[" then
					depth += 1
				elseif t.kind == "symbol" and t.text == "]" then
					depth -= 1
				end
				advance(p)
			end
		else
			expectName(p, "attribute name")
			P.skipAttributeArgs(p)
		end
	end
	return attrs
end

function P.skipAttributeArgs(p: any): ()
	local t = peek(p)
	if t.kind == "string" then
		advance(p)
	elseif t.kind == "symbol" and (t.text == "(" or t.text == "{") then
		local openText = t.text
		local closeText = if openText == "(" then ")" else "}"
		local depth = 1
		advance(p)
		while depth > 0 do
			local nt = peek(p)
			if nt.kind == "eof" then
				fail(p, "Unfinished attribute arguments")
			end
			if nt.kind == "symbol" then
				if nt.text == openText then
					depth += 1
				elseif nt.text == closeText then
					depth -= 1
				end
			end
			advance(p)
		end
	end
end

-- Function bodies ------------------------------------------------------------

function P.parseFunctionBody(p: any, debugname: string?, hasSelf: boolean, funcStartTok: Token): any
	local startPos = posOf(funcStartTok)
	local generics = P.parseGenericList(p)
	expectSym(p, "(")
	p.functionDepth += 1
	P.pushScope(p)

	local selfLocal = nil
	if hasSelf then
		selfLocal = P.declare(p, {
			name = "self",
			location = { begin = startPos, end_ = startPos },
			annotation = nil,
		}, false)
	end

	local args: { any } = {}
	local vararg = false
	local varargLocation = nil
	local varargAnnotation = nil

	if not isSym(p, ")") then
		while true do
			if isSym(p, "...") then
				local dots = advance(p)
				vararg = true
				varargLocation = locOf(dots)
				if acceptSym(p, ":") then
					varargAnnotation = P.parseTypeOrPack(p)
				end
				break
			end
			local nameTok = expectName(p, "parameter name")
			local annotation = nil
			local endPos = posOf(nameTok, true)
			if acceptSym(p, ":") then
				local typeNode = P.parseType(p)
				annotation = typeNode
				endPos = typeNode.location.end_
			end
			local var = P.declare(p, {
				name = nameTok.text,
				location = { begin = posOf(nameTok), end_ = endPos },
				annotation = annotation,
			}, false)
			args[#args + 1] = var
			if not acceptSym(p, ",") then
				break
			end
			if isSym(p, ")") then
				fail(p, "Expected parameter after ','")
			end
		end
	end

	expectSym(p, ")")
	local returnAnnotation = nil
	if acceptSym(p, ":") then
		returnAnnotation = P.parseTypeOrPack(p)
	end

	local body = P.parseBlockUntil(p, { ["end"] = true })
	local endTok = expectKw(p, "end")
	local fnDepth = p.functionDepth
	P.popScope(p)
	p.functionDepth -= 1

	body.hasEnd = true
	local node: any = {
		kind = "ExprFunction",
		location = { begin = startPos, end_ = posOf(endTok, true) },
		attributes = {},
		generics = generics,
		genericPacks = {},
		self = selfLocal,
		args = args,
		returnAnnotation = returnAnnotation,
		vararg = vararg,
		varargLocation = varargLocation,
		varargAnnotation = varargAnnotation,
		body = body,
		functionDepth = fnDepth,
		debugname = debugname,
		argLocation = nil,
	}
	return node
end

-- Statements -----------------------------------------------------------------

function P.parseBlockUntil(p: any, stops: { [string]: boolean }): any
	local first = peek(p)
	local beginPos = { line = first.line, column = first.col }
	local body: { any } = {}
	while true do
		local t = peek(p)
		if t.kind == "eof" then
			break
		end
		if t.kind == "keyword" and stops[t.text] then
			break
		end
		if t.kind == "symbol" and t.text == ";" then
			advance(p)
			continue
		end
		body[#body + 1] = P.parseStat(p)
	end
	local endTok = p.last
	local endPos = if endTok then { line = endTok.endLine, column = endTok.endCol } else beginPos
	return {
		kind = "StatBlock",
		body = body,
		location = { begin = beginPos, end_ = endPos },
		hasEnd = false,
	}
end

function P.parseBinding(p: any, allowAttributes: boolean, isConstDefault: boolean?): (any, Position)
	local nameTok = expectName(p, "variable name")
	local annotation = nil
	local isConst = isConstDefault == true
	local lastEnd = posOf(nameTok, true)

	while true do
		if allowAttributes and isSym(p, "<") and not isSym(p, "<", 1) then
			advance(p)
			local attrTok = expectName(p, "attribute")
			local closeTok = expectSym(p, ">")
			if attrTok.text == "const" then
				isConst = true
			end
			lastEnd = posOf(closeTok, true)
		elseif isSym(p, ":") then
			advance(p)
			local typeNode = P.parseType(p)
			annotation = typeNode
			lastEnd = typeNode.location.end_
		else
			break
		end
	end

	return {
		name = nameTok.text,
		location = { begin = posOf(nameTok), end_ = lastEnd },
		annotation = annotation,
		isConst = isConst,
	}, lastEnd
end

function P.parseLocalDeclaration(p: any, startPos: Position, forceConst: boolean?): any
	local bindings: { any } = {}
	local lastEnd = startPos
	while true do
		local binding, endPos = P.parseBinding(p, true, forceConst)
		bindings[#bindings + 1] = binding
		lastEnd = endPos
		if not acceptSym(p, ",") then
			break
		end
	end
	local values: { any } = {}
	if acceptSym(p, "=") then
		values = P.parseExprList(p)
		lastEnd = values[#values].location.end_
	end
	local vars: { any } = {}
	for _, binding in ipairs(bindings) do
		vars[#vars + 1] = P.declare(p, binding, binding.isConst)
	end
	return {
		kind = "StatLocal",
		vars = vars,
		values = values,
		location = { begin = startPos, end_ = lastEnd },
	}
end

function P.parseLocalStat(p: any): any
	local localTok = expectKw(p, "local")
	local startPos = posOf(localTok)
	if isKw(p, "function") then
		local funcTok = advance(p)
		local nameTok = expectName(p, "function name")
		local var = P.declare(p, {
			name = nameTok.text,
			location = locOf(nameTok),
			annotation = nil,
		}, false)
		local func = P.parseFunctionBody(p, nameTok.text, false, funcTok)
		return {
			kind = "StatLocalFunction",
			name = var,
			func = func,
			location = { begin = startPos, end_ = func.location.end_ },
		}
	end
	return P.parseLocalDeclaration(p, startPos, false)
end

function P.parseFunctionStat(p: any, startTok: Token): any
	local funcTok = expectKw(p, "function")
	local nameTok = expectName(p, "function name")
	local existing = P.resolve(p, nameTok.text)
	local expr: any
	if existing then
		expr = {
			kind = "ExprLocal",
			location = locOf(nameTok),
			["local"] = existing,
			upvalue = existing.functionDepth < p.functionDepth,
		}
	else
		expr = { kind = "ExprGlobal", name = nameTok.text, location = locOf(nameTok) }
	end
	local debugname = nameTok.text

	while isSym(p, ".") do
		local dotTok = advance(p)
		local fieldTok = expectName(p, "field name")
		debugname = fieldTok.text
		expr = {
			kind = "ExprIndexName",
			expr = expr,
			index = fieldTok.text,
			indexLocation = locOf(fieldTok),
			opPosition = posOf(dotTok),
			op = 46,
			location = { begin = expr.location.begin, end_ = posOf(fieldTok, true) },
		}
	end

	local hasSelf = false
	if isSym(p, ":") then
		local colonTok = advance(p)
		local methodTok = expectName(p, "method name")
		debugname = methodTok.text
		hasSelf = true
		expr = {
			kind = "ExprIndexName",
			expr = expr,
			index = methodTok.text,
			indexLocation = locOf(methodTok),
			opPosition = posOf(colonTok),
			op = 58,
			location = { begin = expr.location.begin, end_ = posOf(methodTok, true) },
		}
	end

	local func = P.parseFunctionBody(p, debugname, hasSelf, funcTok)
	return {
		kind = "StatFunction",
		name = expr,
		func = func,
		location = { begin = posOf(startTok), end_ = func.location.end_ },
	}
end

function P.parseIfStat(p: any): any
	local startTok = expectKw(p, "if")
	local condition = P.parseExpr(p)
	expectKw(p, "then")
	P.pushScope(p)
	local thenbody = P.parseBlockUntil(p, { ["elseif"] = true, ["else"] = true, ["end"] = true })
	P.popScope(p)

	local root: any = {
		kind = "StatIf",
		condition = condition,
		thenbody = thenbody,
		elsebody = nil,
		location = { begin = posOf(startTok), end_ = thenbody.location.end_ },
	}
	local tail = root

	while isKw(p, "elseif") do
		local elseifTok = advance(p)
		local cond = P.parseExpr(p)
		expectKw(p, "then")
		P.pushScope(p)
		local block = P.parseBlockUntil(p, { ["elseif"] = true, ["else"] = true, ["end"] = true })
		P.popScope(p)
		local node: any = {
			kind = "StatIf",
			condition = cond,
			thenbody = block,
			elsebody = nil,
			location = { begin = posOf(elseifTok), end_ = block.location.end_ },
		}
		tail.elsebody = node
		tail = node
	end

	if isKw(p, "else") then
		advance(p)
		P.pushScope(p)
		local block = P.parseBlockUntil(p, { ["end"] = true })
		P.popScope(p)
		tail.elsebody = block
	end

	local endTok = expectKw(p, "end")
	local endPos = posOf(endTok, true)
	local n: any = root
	while n do
		n.location.end_ = endPos
		local nxt = n.elsebody
		if type(nxt) == "table" and nxt.kind == "StatIf" then
			n = nxt
		else
			break
		end
	end
	return root
end

function P.parseWhileStat(p: any): any
	local startTok = expectKw(p, "while")
	local condition = P.parseExpr(p)
	local doTok = expectKw(p, "do")
	p.loopDepth += 1
	P.pushScope(p)
	local body = P.parseBlockUntil(p, { ["end"] = true })
	P.popScope(p)
	p.loopDepth -= 1
	local endTok = expectKw(p, "end")
	return {
		kind = "StatWhile",
		condition = condition,
		body = body,
		hasDo = true,
		doLocation = locOf(doTok),
		location = { begin = posOf(startTok), end_ = posOf(endTok, true) },
	}
end

function P.parseRepeatStat(p: any): any
	local startTok = expectKw(p, "repeat")
	p.loopDepth += 1
	P.pushScope(p)
	local body = P.parseBlockUntil(p, { ["until"] = true })
	expectKw(p, "until")
	local condition = P.parseExpr(p)
	P.popScope(p)
	p.loopDepth -= 1
	return {
		kind = "StatRepeat",
		condition = condition,
		body = body,
		hasUntil = true,
		location = { begin = posOf(startTok), end_ = condition.location.end_ },
	}
end

function P.parseForStat(p: any): any
	local startTok = expectKw(p, "for")
	local firstBinding = P.parseBinding(p, false, false)
	if isSym(p, "=") then
		advance(p)
		local from = P.parseExpr(p)
		expectSym(p, ",")
		local to = P.parseExpr(p)
		local step = nil
		if acceptSym(p, ",") then
			step = P.parseExpr(p)
		end
		local doTok = expectKw(p, "do")
		p.loopDepth += 1
		P.pushScope(p)
		local var = P.declare(p, firstBinding, false)
		local body = P.parseBlockUntil(p, { ["end"] = true })
		P.popScope(p)
		p.loopDepth -= 1
		local endTok = expectKw(p, "end")
		return {
			kind = "StatFor",
			var = var,
			from = from,
			to = to,
			step = step,
			body = body,
			hasDo = true,
			doLocation = locOf(doTok),
			location = { begin = posOf(startTok), end_ = posOf(endTok, true) },
		}
	end

	local bindings: { any } = { firstBinding }
	while acceptSym(p, ",") do
		local binding = P.parseBinding(p, false, false)
		bindings[#bindings + 1] = binding
	end
	expectKw(p, "in")
	local values = P.parseExprList(p)
	local doTok = expectKw(p, "do")
	p.loopDepth += 1
	P.pushScope(p)
	local vars: { any } = {}
	for _, binding in ipairs(bindings) do
		vars[#vars + 1] = P.declare(p, binding, false)
	end
	local body = P.parseBlockUntil(p, { ["end"] = true })
	P.popScope(p)
	p.loopDepth -= 1
	local endTok = expectKw(p, "end")
	return {
		kind = "StatForIn",
		vars = vars,
		values = values,
		body = body,
		hasIn = true,
		inLocation = locOf(doTok),
		hasDo = true,
		doLocation = locOf(doTok),
		location = { begin = posOf(startTok), end_ = posOf(endTok, true) },
	}
end

function P.parseTypeAlias(p: any, startPos: Position, exported: boolean): any
	if isKw(p, "function") then
		local funcTok = advance(p)
		local nameTok = expectName(p, "type function name")
		local func = P.parseFunctionBody(p, nameTok.text, false, funcTok)
		return {
			kind = "StatTypeFunction",
			name = nameTok.text,
			nameLocation = locOf(nameTok),
			body = func,
			exported = exported,
			hasErrors = false,
			location = { begin = startPos, end_ = func.location.end_ },
		}
	end

	local nameTok = expectName(p, "type name")
	P.parseGenericList(p)
	expectSym(p, "=")
	local typeNode = P.parseType(p)
	return {
		kind = "StatTypeAlias",
		name = nameTok.text,
		nameLocation = locOf(nameTok),
		generics = {},
		genericPacks = {},
		type = typeNode,
		exported = exported,
		location = { begin = startPos, end_ = typeNode.location.end_ },
	}
end

function P.parseStat(p: any): any
	if isSym(p, "@") then
		P.parseAttributes(p)
	end

	local t = peek(p)
	if t.kind == "keyword" then
		if t.text == "local" then
			return P.parseLocalStat(p)
		elseif t.text == "function" then
			return P.parseFunctionStat(p, t)
		elseif t.text == "if" then
			return P.parseIfStat(p)
		elseif t.text == "while" then
			return P.parseWhileStat(p)
		elseif t.text == "repeat" then
			return P.parseRepeatStat(p)
		elseif t.text == "for" then
			return P.parseForStat(p)
		elseif t.text == "do" then
			local doTok = advance(p)
			P.pushScope(p)
			local body = P.parseBlockUntil(p, { ["end"] = true })
			P.popScope(p)
			local endTok = expectKw(p, "end")
			return {
				kind = "StatBlock",
				body = body.body,
				hasEnd = true,
				location = { begin = posOf(doTok), end_ = posOf(endTok, true) },
			}
		elseif t.text == "return" then
			local returnTok = advance(p)
			local list: { any } = {}
			local nt = peek(p)
			if not (nt.kind == "eof" or (nt.kind == "keyword" and (nt.text == "end" or nt.text == "else" or nt.text == "elseif" or nt.text == "until")) or (nt.kind == "symbol" and nt.text == ";")) then
				list = P.parseExprList(p)
			end
			return {
				kind = "StatReturn",
				list = list,
				location = { begin = posOf(returnTok), end_ = endPosOf(p) },
			}
		elseif t.text == "break" then
			local breakTok = advance(p)
			return { kind = "StatBreak", location = locOf(breakTok) }
		end
	end

	local startTok = peek(p)
	local startPos = posOf(startTok)
	local expr = P.parsePostfixExpr(p)
	local nt = peek(p)

	if nt.kind == "symbol" and (nt.text == "," or nt.text == "=") then
		local vars: { any } = { expr }
		while acceptSym(p, ",") do
			vars[#vars + 1] = P.parsePostfixExpr(p)
		end
		expectSym(p, "=")
		local values = P.parseExprList(p)
		return {
			kind = "StatAssign",
			vars = vars,
			values = values,
			location = { begin = startPos, end_ = values[#values].location.end_ },
		}
	end

	if nt.kind == "symbol" and COMPOUND_OP[nt.text] then
		advance(p)
		local value = P.parseExpr(p)
		return {
			kind = "StatCompoundAssign",
			op = COMPOUND_OP[nt.text],
			var = expr,
			value = value,
			location = { begin = startPos, end_ = value.location.end_ },
		}
	end

	if expr.kind == "ExprGlobal" and expr.name == "type" then
		return P.parseTypeAlias(p, startPos, false)
	end

	if expr.kind == "ExprGlobal" and expr.name == "export" and peek(p).kind == "name" and peek(p).text == "type" then
		advance(p)
		return P.parseTypeAlias(p, startPos, true)
	end

	if expr.kind == "ExprGlobal" and expr.name == "continue" then
		return { kind = "StatContinue", location = expr.location }
	end

	if expr.kind == "ExprGlobal" and expr.name == "const" and peek(p).kind == "name" then
		return P.parseLocalDeclaration(p, startPos, true)
	end

	if expr.kind == "ExprCall" then
		return { kind = "StatExpr", expr = expr, location = expr.location }
	end

	return fail(p, "Incomplete statement: expected assignment or a function call")
end

-- Parent links ---------------------------------------------------------------

local function linkParents(node: any, parent: any): ()
	if type(node) ~= "table" or type(node.kind) ~= "string" then
		return
	end
	node._parent = parent
	for key, value in pairs(node) do
		local k: any = key
		local v: any = value
		if
			k ~= "_parent"
			and k ~= "location"
			and k ~= "indexLocation"
			and k ~= "opPosition"
			and k ~= "argLocation"
			and k ~= "doLocation"
			and k ~= "_"
			and k ~= "local"
			and k ~= "self"
		then
			if type(v) == "table" then
				if type(v.kind) == "string" then
					linkParents(v, node)
				elseif v[1] ~= nil then
					for i = 1, #v do
						local child: any = v[i]
						if type(child) == "table" and type(child.kind) == "string" then
							linkParents(child, node)
						end
					end
				end
			end
		end
	end
end

-- Entry points ---------------------------------------------------------------

local function parseSource(source: string): any
	local tokens, endLine, endCol = tokenize(source, 0, 0)
	tokens[#tokens + 1] = {
		kind = "eof",
		text = "<eof>",
		value = nil,
		line = endLine,
		col = endCol,
		endLine = endLine,
		endCol = endCol,
	}
	local p: any = {
		tokens = tokens,
		i = 1,
		last = nil,
		scopes = { {} },
		functionDepth = 1,
		loopDepth = 0,
	}
	local root = P.parseBlockUntil(p, {})
	if peek(p).kind ~= "eof" then
		fail(p, "Unexpected token '" .. peek(p).text .. "'")
	end
	linkParents(root, nil)
	return {
		root = root,
		errors = {},
		commentLocations = {},
		hotcomments = {},
	}
end

local function parse(source: string): (boolean, any)
	local ok, result = pcall(parseSource, source)
	if ok then
		return true, result
	end
	if type(result) == "table" and (result :: any).__lewaparser then
		local err: any = result
		local position: Position = { line = err.line, column = err.col }
		return false, {
			root = nil,
			commentLocations = {},
			hotcomments = {},
			errors = {
				{
					location = { begin = position, end_ = position },
					message = err.message,
				},
			},
		}
	end
	local message = tostring(result)
	return false, {
		root = nil,
		commentLocations = {},
		hotcomments = {},
		errors = {
			{
				location = { begin = { line = 0, column = 0 }, end_ = { line = 0, column = 0 } },
				message = message,
			},
		},
	}
end

return {
	parse = parse,
	UnaryOp = {
		Not = 0,
		Minus = 1,
		Len = 2,
	},
	BinaryOp = {
		Add = 0,
		Sub = 1,
		Mul = 2,
		Div = 3,
		FloorDiv = 4,
		Mod = 5,
		Pow = 6,
		Concat = 7,
		CompareNe = 8,
		CompareEq = 9,
		CompareLt = 10,
		CompareLe = 11,
		CompareGt = 12,
		CompareGe = 13,
		And = 14,
		Or = 15,
	},
}
